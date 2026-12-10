"""Small policy primitives for isolated environments and parallel project work.

This module is intentionally standalone: callers decide how to persist and
act on its verdicts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import os
import shutil
from typing import Any, Iterable


ENVIRONMENT_NAMES = frozenset({"stable", "experimental", "isolated_test", "setflow"})
PROJECTS = frozenset({"setflow", "orkestra"})
PROTECTED_RUNTIME_PATHS = (
    Path("/home/orkestra/orkestra"),
    Path("/home/orkestra/venv"),
    Path("/home/orkestra/review-preview"),
)


def is_stable_runtime() -> bool:
    """Whether this process imported Orkestra from a designated stable tree."""
    package = Path(__file__).resolve(strict=False)
    return any(
        package == root or root in package.parents
        for root in (Path("/home/orkestra/venv"), Path("/home/orkestra/orkestra"))
    )


def protected_runtime_target(*paths: str | Path | None) -> str | None:
    """Return a reason when a run target resolves into a sealed stable path."""
    if is_stable_runtime():
        return None
    for value in paths:
        if value is None or not str(value).strip():
            continue
        try:
            raw_target = Path(os.path.normpath(str(Path(value).expanduser())))
            if not raw_target.is_absolute():
                raw_target = Path.cwd() / raw_target
            target = _canonical(value)
        except (OSError, TypeError, ValueError):
            return f"invalid runtime target: {value}"
        for protected in PROTECTED_RUNTIME_PATHS:
            raw_root = protected.expanduser().absolute()
            root = _canonical(protected)
            if target == root or root in target.parents or raw_target == raw_root or raw_root in raw_target.parents:
                return f"runtime target is protected: {target} (under {root})"
    return None


def protected_runtime_cwd(value: str | Path | None) -> str | None:
    """Reject protected roots and their ancestors when used as a child cwd."""
    if is_stable_runtime():
        return None
    try:
        target = Path(os.getcwd() if value is None else value).expanduser().resolve(strict=False)
    except (OSError, TypeError, ValueError):
        return f"invalid runtime cwd: {value}"
    for protected in PROTECTED_RUNTIME_PATHS:
        root = _canonical(protected)
        if target == root or root in target.parents or target in root.parents:
            return f"runtime cwd is protected: {target} (overlaps {root})"
    return None


def protected_runtime_executable(value: str | Path | None, *, cwd: str | Path | None = None, path: str | None = None) -> str | None:
    """Reject subprocess executables in sealed trees during non-stable runs.

    Compare the supplied path before resolving symlinks, so a venv interpreter
    cannot hide its protected location behind a link to a shared binary.
    """
    if is_stable_runtime() or value is None or not str(value).strip():
        return None
    try:
        command = str(value)
        child_cwd = Path(os.getcwd() if cwd is None else cwd).expanduser().resolve(strict=False)
        child_path = os.pathsep.join(
            str((child_cwd / entry).resolve(strict=False)) if entry and not Path(entry).is_absolute()
            else (entry or str(child_cwd))
            for entry in (path if path is not None else os.defpath).split(os.pathsep)
        )
        supplied = Path(command).expanduser()
        if "/" in command or os.sep in command:
            if not supplied.is_absolute():
                supplied = child_cwd / supplied
        else:
            resolved_name = shutil.which(command, path=child_path)
            if resolved_name:
                supplied = Path(resolved_name)
            elif not supplied.is_absolute():
                supplied = child_cwd / supplied
        raw_supplied = str(supplied)
        if raw_supplied == "/proc/self/cwd" or raw_supplied.startswith("/proc/self/cwd/"):
            rel = raw_supplied[len("/proc/self/cwd"):].lstrip("/")
            supplied = child_cwd / rel if rel else child_cwd
        realpath_candidate = Path(os.path.realpath(str(supplied)))
        realpath_parent = Path(os.path.realpath(str(supplied.parent))) / supplied.name
        target = Path(os.path.normpath(str(supplied)))
        unresolved = target
        resolved_parent = target.parent.resolve(strict=False) / target.name
    except (OSError, TypeError, ValueError):
        return None
    for protected in PROTECTED_RUNTIME_PATHS:
        root = _canonical(protected)
        for candidate in (realpath_candidate, realpath_parent, unresolved, resolved_parent):
            canonical_root = protected.expanduser().absolute()
            if candidate == root or root in candidate.parents or candidate == canonical_root or canonical_root in candidate.parents:
                return f"runtime executable is protected: {candidate} (under {root})"
    return None


@dataclass(frozen=True)
class EnvironmentSpec:
    name: str
    root: str | Path
    venv_path: str | Path
    db_path: str | Path
    worktree_root: str | Path


@dataclass(frozen=True)
class EnvironmentBoundaryResult:
    valid: bool
    errors: tuple[str, ...] = ()

    @property
    def allowed(self) -> bool:
        return self.valid

    def __bool__(self) -> bool:
        return self.valid


def _canonical(path: str | Path) -> Path:
    return Path(path).expanduser().resolve(strict=False)


def validate_environment_boundaries(environments: Iterable[EnvironmentSpec]) -> EnvironmentBoundaryResult:
    """Check that all four named environments have disjoint runtime paths."""
    errors: list[str] = []
    specs = list(environments)
    seen_names: set[str] = set()
    normalized: list[tuple[EnvironmentSpec, dict[str, Path]]] = []
    required = ("root", "venv_path", "db_path", "worktree_root")
    for index, spec in enumerate(specs):
        if not isinstance(spec, EnvironmentSpec):
            errors.append(f"environment[{index}] is not an EnvironmentSpec")
            continue
        if spec.name not in ENVIRONMENT_NAMES:
            errors.append(f"invalid environment name: {spec.name!r}")
        if spec.name in seen_names:
            errors.append(f"duplicate environment name: {spec.name}")
        seen_names.add(spec.name)
        paths: dict[str, Path] = {}
        for attr in required:
            value = getattr(spec, attr, None)
            if value is None or not str(value).strip():
                errors.append(f"{spec.name}.{attr} is missing")
            else:
                try:
                    paths[attr] = _canonical(value)
                except (OSError, TypeError, ValueError):
                    errors.append(f"{spec.name}.{attr} is invalid")
        if len(paths) == len(required):
            normalized.append((spec, paths))
    if seen_names != ENVIRONMENT_NAMES:
        missing = sorted(ENVIRONMENT_NAMES - seen_names)
        errors.append("missing environments: " + ", ".join(missing))

    # Exact collisions across any path classes, then containment of any path
    # beneath another environment's root/worktree runtime boundary.
    entries = [(s.name, key, value) for s, paths in normalized for key, value in paths.items()]
    for i, (name_a, field_a, path_a) in enumerate(entries):
        for name_b, field_b, path_b in entries[i + 1:]:
            if name_a == name_b:
                continue
            if path_a == path_b:
                errors.append(f"{name_a}.{field_a} shares path with {name_b}.{field_b}: {path_a}")
    runtime_roots = [(s.name, field, paths[field]) for s, paths in normalized for field in ("root", "worktree_root")]
    for name, field, path in entries:
        for root_name, root_field, runtime_root in runtime_roots:
            if path != runtime_root and runtime_root in path.parents and name != root_name:
                errors.append(f"{name}.{field} is nested inside {root_name}.{root_field}: {path}")
    return EnvironmentBoundaryResult(not errors, tuple(dict.fromkeys(errors)))


@dataclass(frozen=True)
class PromotionVerdict:
    allowed: bool
    reasons: list[str] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return not self.allowed


def check_promotion_gate(
    *, tests_passed: bool = False,
    independent_review_approved: bool = False,
    owner_approved: bool = False,
    schema_compatible: bool = False,
    db_backup: Any = None,
) -> PromotionVerdict:
    reasons: list[str] = []
    for key, value in (("tests_passed", tests_passed), ("independent_review_approved", independent_review_approved),
                       ("owner_approved", owner_approved), ("schema_compatible", schema_compatible)):
        if value is not True:
            reasons.append(f"{key} must be true")
    backup = db_backup if isinstance(db_backup, dict) else vars(db_backup) if db_backup is not None and hasattr(db_backup, "__dict__") else {}
    for label, digest_key, state_key in (("DB", "db_sha256", None), ("-wal", "wal_sha256", "wal_state"), ("-shm", "shm_sha256", "shm_state")):
        digest = backup.get(digest_key)
        state = backup.get(state_key) if state_key else None
        if not _valid_sha256(digest) and not (state_key and state == "absent"):
            reasons.append(f"db_backup must contain a valid {digest_key} or explicit {state_key}='absent'")
    return PromotionVerdict(not reasons, reasons)


def _valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def verify_rollback_backup(expected: Any, actual: Any) -> bool:
    """Return whether a rollback copy matches its recorded DB and sidecar hashes."""
    def fields(value: Any) -> dict[str, Any]:
        return value if isinstance(value, dict) else vars(value) if value is not None and hasattr(value, "__dict__") else {}

    expected_fields, actual_fields = fields(expected), fields(actual)
    for digest_key, state_key in (("db_sha256", None), ("wal_sha256", "wal_state"), ("shm_sha256", "shm_state")):
        expected_digest, actual_digest = expected_fields.get(digest_key), actual_fields.get(digest_key)
        if state_key and expected_fields.get(state_key) == "absent":
            if actual_fields.get(state_key) != "absent":
                return False
            continue
        if not _valid_sha256(expected_digest) or not _valid_sha256(actual_digest) or expected_digest.lower() != actual_digest.lower():
            return False
    return True


@dataclass(frozen=True)
class QueuedTask:
    task_id: str
    project: str
    dependencies: tuple[str, ...] = ()
    allowed_paths: tuple[str, ...] = ()
    worktree: str = ""
    cost_units: float = 1.0

    def __post_init__(self) -> None:
        if self.project not in PROJECTS:
            raise ValueError(f"project must be one of {sorted(PROJECTS)}")
        if not self.task_id:
            raise ValueError("task_id is required")
        if self.cost_units <= 0:
            raise ValueError("cost_units must be positive")


class ProjectQueueCoordinator:
    """Deterministic in-memory dispatcher for independent project queues."""
    def __init__(self, *, capacity: int = 10, setflow_target_share: float = 0.70,
                 orkestra_max_share: float = 0.30) -> None:
        if capacity < 1 or not 0 <= setflow_target_share <= 1 or not 0 <= orkestra_max_share <= 1:
            raise ValueError("invalid capacity or share")
        self.capacity = capacity
        self.setflow_target_share = setflow_target_share
        self.orkestra_max_share = orkestra_max_share
        self.queues: dict[str, list[QueuedTask]] = {"setflow": [], "orkestra": []}
        self.active: dict[str, QueuedTask] = {}
        self.completed_ids: set[str] = set()
        self.paused: set[str] = set()
        self.unavailable: set[str] = set()

    def enqueue(self, task: QueuedTask) -> None:
        if task.task_id in self.completed_ids or task.task_id in self.active or any(
            task.task_id == queued.task_id for queue in self.queues.values() for queued in queue
        ):
            raise ValueError(f"duplicate task_id: {task.task_id}")
        self.queues[task.project].append(task)

    add_task = enqueue

    def set_paused(self, project: str, paused: bool = True) -> None:
        self._check_project(project)
        (self.paused.add if paused else self.paused.discard)(project)

    def set_available(self, project: str, available: bool = True) -> None:
        self._check_project(project)
        (self.unavailable.discard if available else self.unavailable.add)(project)

    @staticmethod
    def _check_project(project: str) -> None:
        if project not in PROJECTS:
            raise ValueError(f"unknown project: {project}")

    @staticmethod
    def _overlap(a: QueuedTask, b: QueuedTask) -> bool:
        if a.worktree and b.worktree and _canonical(a.worktree) == _canonical(b.worktree):
            return True
        pa, pb = {_canonical(p) for p in a.allowed_paths}, {_canonical(p) for p in b.allowed_paths}
        return any(x == y or x in y.parents or y in x.parents for x in pa for y in pb)

    def dispatch(self, *, limit: int | None = None, paused: bool = False,
                 unavailable: bool = False) -> list[QueuedTask]:
        if paused:
            return []
        unavailable_projects = set(self.unavailable)
        if unavailable:
            unavailable_projects.add("orkestra")
        used_capacity = sum(task.cost_units for task in self.active.values())
        slots = max(0.0, self.capacity - used_capacity)
        task_limit = len(self.active) + limit if limit is not None else None
        started: list[QueuedTask] = []
        # A hard cap for Orkestra; when it cannot use its share, Setflow can use
        # all remaining capacity. Fractional slots round down to stay bounded.
        orkestra_cap = self.capacity * self.orkestra_max_share
        while slots > 0 and (task_limit is None or len(self.active) < task_limit):
            candidates: list[QueuedTask] = []
            for project in ("setflow", "orkestra"):
                if project in self.paused or project in unavailable_projects:
                    continue
                orkestra_used = sum(t.cost_units for t in self.active.values() if t.project == "orkestra")
                if project == "orkestra" and orkestra_used >= orkestra_cap:
                    continue
                for task in self.queues[project]:
                    if project == "orkestra" and orkestra_used + task.cost_units > orkestra_cap:
                        continue
                    if not set(task.dependencies).issubset(self.completed_ids):
                        continue
                    if any(self._overlap(task, active) for active in self.active.values()):
                        continue
                    if task.cost_units > slots:
                        continue
                    if any(self._overlap(task, chosen) for chosen in started):
                        continue
                    candidates.append(task)
                    break
            if not candidates:
                break
            active_counts = {p: sum(t.cost_units for t in self.active.values() if t.project == p) for p in PROJECTS}
            # Keep the target share as a preference; this never strands spare
            # capacity when the preferred project's queue is empty or blocked.
            if len(candidates) == 2:
                sf_share = active_counts["setflow"] / max(1, sum(active_counts.values()))
                project = "setflow" if sf_share < self.setflow_target_share else "orkestra"
                task = next((t for t in candidates if t.project == project), candidates[0])
            else:
                task = candidates[0]
            self.queues[task.project].remove(task)
            self.active[task.task_id] = task
            started.append(task)
            slots -= task.cost_units
        return started

    def complete(self, task_id: str) -> QueuedTask:
        task = self.active.pop(task_id)
        self.completed_ids.add(task_id)
        return task

    def release(self, task_id: str) -> QueuedTask:
        task = self.active.pop(task_id)
        self.queues[task.project].insert(0, task)
        return task
