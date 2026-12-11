"""AGY-Lite execution bridge using native isolation, gates and independent review.

Invoke with a trusted --root and a JSON handoff on stdin. Never resume a run
implicitly, never merge into the user's branch, and never accept shell commands
from the handoff. Receipts survive worker interruption under .orkestra/pipeline.
"""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import re
import sys
from pathlib import Path, PurePosixPath
from typing import Any

from orkestra.app import build_app
from orkestra.schemas.common import RunState, TaskKind
from orkestra.schemas.agent import AgentResult, ErrorKind, ResultStatus
from orkestra.schemas.task import Assignment, TaskSpec


def targets(raw: str) -> list[str]:
    match = re.search(r"(?im)^## Target Files\s*\n(.*?)(?=^## |\Z)", raw, re.S)
    if not match:
        raise ValueError("Execution requires explicit Target Files in the original request")
    result = []
    for line in match[1].splitlines():
        value = line.strip().removeprefix("- ").strip().strip("`")
        if not value:
            continue
        path = PurePosixPath(value)
        if (path.is_absolute() or ".." in path.parts or "\\" in value
                or re.search(r"[\s*?\[\]:]", value) or path.parts[0] in (".git", ".orkestra")
                or value in (".", "Not specified")):
            raise ValueError("Target Files must be exact relative file paths")
        result.append(value)
    if not result:
        raise ValueError("Execution requires at least one target file")
    return result


def write_receipt(path: Path, data: dict[str, Any]) -> None:
    pending = path.with_suffix(".new")
    with pending.open("w") as handle:
        json.dump(data, handle)
        handle.flush()
        os.fsync(handle.fileno())
    pending.replace(path)


async def execute(root: Path, handoff: dict[str, Any], receipt: Path) -> dict[str, Any]:
    original = handoff["request"]["payload"]
    allowed = targets(original)
    if "## Done When" not in original or not original.split("## Done When", 1)[1].strip():
        raise ValueError("Execution requires original acceptance criteria")
    app = build_app(root)
    try:
        config = app.config
        if not config.verify.commands or not config.verify.binding_check or not config.policy.require_review:
            raise ValueError("Execution requires configured verification, binding proof and independent review")
        if config.policy.allow_push:
            raise ValueError("Pipeline projects must disable allow_push")
        families = {"codex-cli": "codex", "claude-code": "claude", "antigravity-cli": "agy", "gemini-cli": "gemini"}
        eligible = handoff["routing"]["eligible"]
        enabled = {name: agent for name, agent in config.enabled_agents.items()
                   if families.get(agent.adapter) in eligible}
        selected = next((name for name, agent in enabled.items()
                         if families.get(agent.adapter) == handoff["routing"]["provider"]), None)
        reviewers = [name for name in enabled if name != selected
                     and families[enabled[name].adapter] != families[enabled[selected].adapter]] if selected else []
        if not selected or not reviewers:
            raise ValueError("Fresh quota and configured adapters are required for primary and independent reviewer")
        if any(a.token_budget is None or a.autonomy != "safe" for a in enabled.values()):
            raise ValueError("Every participating adapter requires a finite token budget and safe autonomy")
        # One task, one primary attempt, bounded native review; no planning/probing spend or
        # fallback dispatch. Native token budgets account for the review too.
        config.policy.max_attempts_per_task = 1
        config.policy.max_review_cycles = 0
        config.policy.max_concurrency = 1
        config.policy.session_reuse = False
        app.orchestrator.director_service = None
        app.orchestrator.adapters = {name: app.adapters[name] for name in (selected, reviewers[0])}
        for name, agent in config.agents.items():
            if name not in app.orchestrator.adapters:
                agent.enabled = False
        # Native review retries are bounded, but reviewers historically bypassed
        # the primary quota selection. Apply the same budget check here, and
        # permit at most one invocation per participant for this handoff.
        invoke = app.orchestrator._invoke
        calls: dict[str, int] = {}

        async def guarded_invoke(*args: Any, **kwargs: Any) -> AgentResult:
            name = kwargs.get("agent_name", "")
            quota = getattr(app.orchestrator, "_quota", None)
            if (name not in app.orchestrator.adapters or calls.get(name, 0)
                    or quota is None or not quota.eligible(name)):
                return AgentResult(status=ResultStatus.ERROR, error_kind=ErrorKind.POLICY,
                                   error_detail="Pipeline invocation or token budget exhausted")
            calls[name] = calls.get(name, 0) + 1
            return await invoke(*args, **kwargs)

        app.orchestrator._invoke = guarded_invoke  # type: ignore[method-assign]
        await app.workspaces.validate_repository()
        run_id = app.store.create_run(config.project.name, payload={
            "pipeline_run_id": handoff["run_id"], "origin_id": handoff["origin_id"],
            "input_sha256": handoff["input_sha256"], "target_files": allowed,
            "primary_enforced": True,
        })
        result: dict[str, Any] = {"ok": False, "native_run_id": run_id,
                                  "output": "Native run created; execution not yet verified"}
        write_receipt(receipt, result)
        base, branch = await app.workspaces.start_run(run_id)
        app.store.set_run_git(run_id, base, branch)
        result["checkpoint"] = {"base_commit": base, "integration_branch": branch,
                                "effects": "isolated_native_branches", "step": "validated"}
        write_receipt(receipt, result)
        inventory = await app.orchestrator.inventory_agents()
        app.store.update_run_payload(run_id, agents=inventory)
        task = TaskSpec(key="pipeline-task", title="Primary agent handoff", kind=TaskKind.IMPLEMENT,
                        description=handoff["master_prompt"], acceptance=[], mutates_repo=True)
        # Acceptance prose stays in the description. Only commands from the
        # trusted project config may enter the executable verification list.
        app.store.add_task(run_id, task, Assignment(primary=selected, reviewers=reviewers[:1], fallbacks=[]))
        app.store.set_run_state(run_id, RunState.PLANNING)
        state = await app.orchestrator.execute(run_id)
        changed = await app.workspaces.repo.changed_paths(base, branch)
        outside = sorted(set(changed) - set(allowed))
        rows = app.store.verifications_for_run(run_id)
        # Earlier failed gates remain evidence; completion requires the native
        # state plus successful bound verification on the resulting tree.
        proved = [row for row in rows if row.binding == "proved" and row.exit_code == 0]
        passed = state == RunState.COMPLETE and bool(proved) and not outside and bool(changed)
        result.update(ok=passed, verification={"passed": passed, "scope": "native_gates_and_review",
                      "gate_records": len(rows), "proved_gate_records": len(proved),
                      "outside_target_files": outside, "changed_files": changed},
                      output=f"Orkestra {run_id}: {state.value}. Results retained on {branch}."
                      + (f" Out-of-scope changes: {', '.join(outside)}" if outside else ""))
        write_receipt(receipt, result)
        return result
    finally:
        app.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--receipt", help="Read a saved pipeline receipt without dispatching")
    args = parser.parse_args()
    try:
        if args.receipt:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", args.receipt):
                raise ValueError("Invalid receipt ID")
            print((args.root / ".orkestra/pipeline" / (args.receipt + ".json")).read_text())
            return 0
        raw = sys.stdin.buffer.read(131073)
        if len(raw) > 131072:
            raise ValueError("Handoff too large")
        handoff = json.loads(raw)
        run_id = handoff["run_id"]
        if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", run_id):
            raise ValueError("Invalid pipeline run ID")
        directory = args.root / ".orkestra" / "pipeline"
        directory.mkdir(parents=True, exist_ok=True)
        receipt = directory / (run_id + ".json")
        fingerprint = hashlib.sha256(raw).hexdigest()
        with (directory / (run_id + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            claim = directory / (run_id + ".claim")
            if claim.exists():
                if claim.read_text() != fingerprint:
                    raise ValueError("Run ID conflict")
                result = json.loads(receipt.read_text()) if receipt.exists() else {
                    "ok": False, "output": "Interrupted native run; inspect its state before retry"}
            else:
                with claim.open("w") as handle:
                    handle.write(fingerprint)
                    handle.flush()
                    os.fsync(handle.fileno())
                async def bounded_execute() -> dict[str, Any]:
                    return await asyncio.wait_for(execute(args.root, handoff, receipt), timeout=120)
                result = asyncio.run(bounded_execute())
        print(json.dumps(result))
        return 0 if result["ok"] else 2
    except Exception as exc:
        print(json.dumps({"ok": False, "output": f"Native bridge paused: {type(exc).__name__}: {exc}"}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
