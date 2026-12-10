"""Shared subprocess runner for all adapters.

Guarantees: argv execution only (no shell), allowlisted environment,
process-group kill on timeout/cancel, bounded line lengths, and a
result even when the CLI produces garbage.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import signal
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from orkestra.schemas.agent import (
    AgentEvent,
    AgentResult,
    ErrorKind,
    EventKind,
    ResultStatus,
)
from orkestra.verify.runner import gate_env, subprocess_env
from orkestra.kernel.parallel_isolation import protected_runtime_cwd, protected_runtime_executable

if TYPE_CHECKING:
    from orkestra.adapters.base import InvocationSpec, StreamParser

_MAX_LINE_BYTES = 1_000_000
_KILL_GRACE_S = 5.0

EventCallback = Callable[[AgentEvent], None]


async def _pump(
    stream: asyncio.StreamReader,
    parser: StreamParser,
    on_event: EventCallback,
    *,
    is_stderr: bool,
    transcript_fd: int | None = None,
    transcript_errors: list[str] | None = None,
) -> None:
    while True:
        try:
            line_bytes = await stream.readline()
        except (ValueError, asyncio.LimitOverrunError):
            # Line exceeded the buffer limit: drain defensively and note it.
            on_event(
                AgentEvent(
                    kind=EventKind.WARNING,
                    text="output line exceeded limit and was truncated",
                )
            )
            continue
        if not line_bytes:
            return
        if transcript_fd is not None:
            record = json.dumps({"stream": "stderr" if is_stderr else "stdout", "raw_b64": base64.b64encode(line_bytes).decode("ascii")}, separators=(",", ":")).encode() + b"\n"
            try:
                view = memoryview(record)
                while view:
                    written = os.write(transcript_fd, view)
                    if written <= 0:
                        raise OSError("transcript write made no progress")
                    view = view[written:]
            except OSError as exc:
                if transcript_errors is not None:
                    transcript_errors.append(str(exc))
        line = line_bytes.decode("utf-8", errors="replace").rstrip("\n")
        for event in parser.feed_line(line, is_stderr=is_stderr):
            on_event(event)


async def _terminate(proc: asyncio.subprocess.Process) -> None:
    """SIGTERM the whole process group, then SIGKILL after a grace period."""
    if proc.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    try:
        await asyncio.wait_for(proc.wait(), timeout=_KILL_GRACE_S)
    except TimeoutError:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        await proc.wait()


async def run_invocation(
    spec: InvocationSpec,
    parser: StreamParser,
    on_event: EventCallback,
    cancel_event: asyncio.Event | None = None,
) -> AgentResult:
    """Run one adapter invocation to completion, timeout, or cancellation."""
    start = time.monotonic()
    child_env = gate_env(Path(spec.cwd), spec.env_extra)
    blocked = protected_runtime_cwd(spec.cwd)
    blocked = blocked or protected_runtime_executable(spec.argv[0] if spec.argv else None, cwd=spec.cwd, path=child_env.get("PATH"))
    if blocked:
        return AgentResult(status=ResultStatus.ERROR, error_kind=ErrorKind.POLICY, error_detail=blocked)
    transcript_fd: int | None = None
    if spec.transcript_path:
        transcript = Path(spec.transcript_path)
        try:
            transcript.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if transcript.is_symlink() or any(parent.is_symlink() for parent in transcript.parents):
                raise OSError("transcript path contains a symbolic link")
            os.chmod(transcript.parent, 0o700)
            transcript_fd = os.open(transcript, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        except OSError as exc:
            return AgentResult(status=ResultStatus.ERROR, error_kind=ErrorKind.INVALID_OUTPUT, error_detail=f"secure transcript capture unavailable: {exc}", transcript_path=str(transcript), transcript_status="failed")
    try:
        proc = await asyncio.create_subprocess_exec(
            *spec.argv,
            cwd=spec.cwd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=child_env,
            start_new_session=True,
            limit=_MAX_LINE_BYTES,
        )
    except FileNotFoundError:
        if transcript_fd is not None:
            os.close(transcript_fd)
        return AgentResult(
            status=ResultStatus.ERROR,
            error_kind=ErrorKind.UNAVAILABLE,
            error_detail=f"executable not found: {spec.argv[0]!r}",
        )
    except OSError as exc:
        if transcript_fd is not None:
            os.close(transcript_fd)
        return AgentResult(
            status=ResultStatus.ERROR,
            error_kind=ErrorKind.CRASH,
            error_detail=f"failed to spawn {spec.argv[0]!r}: {exc}",
        )

    on_event(AgentEvent(kind=EventKind.STARTED, text=" ".join(spec.argv[:3]) + " ..."))

    if proc.stdin is None or proc.stdout is None or proc.stderr is None:
        msg = "subprocess pipes missing despite PIPE configuration"
        raise RuntimeError(msg)  # pragma: no cover - asyncio guarantees pipes
    if spec.stdin_data:
        proc.stdin.write(spec.stdin_data)
        with contextlib.suppress(ConnectionResetError, BrokenPipeError):
            await proc.stdin.drain()
    proc.stdin.close()

    transcript_errors: list[str] = []
    pumps = asyncio.gather(
        _pump(proc.stdout, parser, on_event, is_stderr=False, transcript_fd=transcript_fd, transcript_errors=transcript_errors),
        _pump(proc.stderr, parser, on_event, is_stderr=True, transcript_fd=transcript_fd, transcript_errors=transcript_errors),
    )

    timed_out = False
    cancelled = False
    wait_proc: asyncio.Task[int] = asyncio.ensure_future(proc.wait())
    waiters: list[asyncio.Task[int] | asyncio.Task[bool]] = [wait_proc]
    cancel_waiter: asyncio.Task[bool] | None = None
    if cancel_event is not None:
        cancel_waiter = asyncio.ensure_future(cancel_event.wait())
        waiters.append(cancel_waiter)
    try:
        done, _ = await asyncio.wait(
            waiters, timeout=spec.timeout_s, return_when=asyncio.FIRST_COMPLETED
        )
        if not done:
            timed_out = True
        elif cancel_waiter is not None and cancel_waiter in done and wait_proc not in done:
            cancelled = True
    except asyncio.CancelledError:
        # The kernel coroutine itself was cancelled: never leave an orphan
        # agent process running.
        if cancel_waiter is not None:
            cancel_waiter.cancel()
        await _terminate(proc)
        wait_proc.cancel()
        pumps.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await pumps
        if transcript_fd is not None:
            with contextlib.suppress(OSError):
                os.fsync(transcript_fd)
            with contextlib.suppress(OSError):
                os.close(transcript_fd)
            transcript_fd = None
        raise
    finally:
        if cancel_waiter is not None:
            cancel_waiter.cancel()
        if timed_out or cancelled:
            await _terminate(proc)
        if not wait_proc.cancelled():
            await wait_proc
        with contextlib.suppress(Exception):
            await asyncio.wait_for(pumps, timeout=10)

    duration = time.monotonic() - start
    try:
        result = parser.result(proc.returncode, duration, spec.cwd)
    except Exception as exc:
        result = AgentResult(status=ResultStatus.ERROR, error_kind=ErrorKind.INVALID_OUTPUT, error_detail=f"provider response parsing failed: {type(exc).__name__}", exit_code=proc.returncode, duration_s=duration)
    if transcript_fd is not None:
        try:
            os.fsync(transcript_fd)
        except OSError as exc:
            transcript_errors.append(str(exc))
        os.close(transcript_fd)
    if transcript_errors:
        result = result.model_copy(update={"status": ResultStatus.ERROR, "error_kind": ErrorKind.INVALID_OUTPUT, "error_detail": "secure transcript persistence failed", "transcript_path": spec.transcript_path, "transcript_status": "failed"})
    if spec.transcript_path and not transcript_errors:
        result = result.model_copy(update={"transcript_path": spec.transcript_path, "transcript_status": "captured"})
    if timed_out:
        result = result.model_copy(
            update={
                "status": ResultStatus.ERROR,
                "error_kind": ErrorKind.TIMEOUT,
                "error_detail": f"timed out after {spec.timeout_s}s",
            }
        )
    elif cancelled:
        result = result.model_copy(
            update={
                "status": ResultStatus.ERROR,
                "error_kind": ErrorKind.CANCELLED,
                "error_detail": "cancelled by kernel",
            }
        )
    on_event(
        AgentEvent(
            kind=EventKind.COMPLETED,
            text=f"exit={proc.returncode} status={result.status.value}",
            data={"error_kind": result.error_kind.value},
        )
    )
    return result


async def run_capture(
    argv: list[str], timeout_s: float = 15.0, cwd: str | None = None
) -> tuple[int | None, str, str]:
    """Small helper for detection/version probes: run and capture output."""
    child_env = subprocess_env()
    blocked = protected_runtime_cwd(cwd)
    blocked = blocked or protected_runtime_executable(argv[0] if argv else None, cwd=cwd, path=child_env.get("PATH"))
    if blocked:
        raise PermissionError(blocked)
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=cwd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=child_env,
            start_new_session=True,
        )
    except FileNotFoundError:
        return None, "", "not found"
    except OSError as exc:
        return None, "", str(exc)
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except TimeoutError:
        await _terminate(proc)
        return None, "", f"timed out after {timeout_s}s"
    return (
        proc.returncode,
        stdout.decode("utf-8", errors="replace"),
        stderr.decode("utf-8", errors="replace"),
    )
