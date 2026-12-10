from __future__ import annotations

import unittest
import asyncio
import os
import sys
from pathlib import Path
import pytest

from orkestra.kernel.parallel_isolation import (
    EnvironmentSpec,
    ProjectQueueCoordinator,
    QueuedTask,
    check_promotion_gate,
    validate_environment_boundaries,
    verify_rollback_backup,
    protected_runtime_target,
    protected_runtime_cwd,
    protected_runtime_executable,
)


class TestEnvironmentBoundaries(unittest.TestCase):
    def _specs(self):
        return [EnvironmentSpec(name, f"/srv/{name}", f"/venvs/{name}", f"/db/{name}.sqlite", f"/trees/{name}")
                for name in ("stable", "experimental", "isolated_test", "setflow")]

    def test_disjoint_environment_paths_pass(self):
        self.assertTrue(validate_environment_boundaries(self._specs()))

    def test_own_root_venv_is_allowed(self):
        specs = self._specs()
        specs[-1] = EnvironmentSpec(
            "setflow", "/srv/setflow", "/srv/setflow/.venv", "/db/setflow.sqlite", "/trees/setflow"
        )
        self.assertTrue(validate_environment_boundaries(specs))

    def test_cross_environment_venv_nesting_is_rejected(self):
        specs = self._specs()
        specs[1] = EnvironmentSpec(
            "experimental", "/srv/experimental", "/srv/stable/.venv/experimental",
            "/db/experimental.sqlite", "/trees/experimental"
        )
        result = validate_environment_boundaries(specs)
        self.assertFalse(result.valid)
        self.assertTrue(any("experimental.venv_path" in error for error in result.errors))

    def test_shared_or_nested_paths_fail_closed(self):
        specs = self._specs()
        specs[1] = EnvironmentSpec("experimental", "/srv/stable/child", "/venvs/experimental", "/db/experimental.sqlite", "/trees/experimental")
        result = validate_environment_boundaries(specs)
        self.assertFalse(result.valid)
        self.assertTrue(result.errors)

    def test_stable_checkout_venv_database_and_sealed_runner_are_refused(self):
        import orkestra.kernel.parallel_isolation as isolation
        original = isolation.is_stable_runtime
        self.addCleanup(setattr, isolation, "is_stable_runtime", original)
        isolation.is_stable_runtime = lambda: False
        for target in (
            "/home/orkestra/orkestra/.orkestra/orkestra.db",
            "/home/orkestra/venv/bin/python",
            "/home/orkestra/review-preview/runner",
        ):
            self.assertIsNotNone(protected_runtime_target(target), target)
        self.assertIsNone(protected_runtime_target("/tmp/orc-test"))

    def test_stable_package_location_allows_targets_but_experimental_refuses(self):
        import orkestra.kernel.parallel_isolation as isolation

        original = isolation.__file__
        try:
            isolation.__file__ = "/home/orkestra/venv/lib/python/site-packages/orkestra/kernel/parallel_isolation.py"
            self.assertIsNone(protected_runtime_target("/home/orkestra/orkestra"))
            isolation.__file__ = "/tmp/experimental/src/orkestra/kernel/parallel_isolation.py"
            self.assertIsNotNone(protected_runtime_target("/home/orkestra/orkestra"))
        finally:
            isolation.__file__ = original

    def test_verification_refuses_stable_checkout_venv_and_sealed_runner(self):
        from orkestra.errors import VerificationError
        from orkestra.verify.runner import run_verification
        import orkestra.kernel.parallel_isolation as isolation
        original = isolation.is_stable_runtime
        self.addCleanup(setattr, isolation, "is_stable_runtime", original)
        isolation.is_stable_runtime = lambda: False

        for cwd, command in (
            ("/home/orkestra/orkestra", "true"),
            ("/tmp/orc-test", "/home/orkestra/venv/bin/python -V"),
            ("/home/orkestra/review-preview", "true"),
        ):
            with self.subTest(cwd=cwd, command=command):
                with self.assertRaises(VerificationError):
                    asyncio.run(run_verification([command], Path(cwd)))


class TestPromotionGate(unittest.TestCase):
    def test_all_prerequisites_and_sidecars_required(self):
        digest = "a" * 64
        kwargs = dict(tests_passed=True, independent_review_approved=True, owner_approved=True,
                      schema_compatible=True, db_backup={"db_sha256": digest,
                                                         "wal_sha256": digest, "shm_sha256": digest})
        self.assertTrue(check_promotion_gate(**kwargs).allowed)
        kwargs["db_backup"] = {"db_sha256": digest, "wal_state": "absent", "shm_state": "absent"}
        self.assertTrue(check_promotion_gate(**kwargs).allowed)
        kwargs["db_backup"] = {"db_sha256": digest, "wal_handled": True, "shm_handled": True}
        self.assertFalse(check_promotion_gate(**kwargs).allowed)
        self.assertTrue(check_promotion_gate().reasons)

    def test_sidecars_require_sha256_or_explicit_absence(self):
        digest = "b" * 64
        base = {"db_sha256": digest, "wal_sha256": digest, "shm_sha256": digest}
        for key in ("wal_sha256", "shm_sha256"):
            for value in (None, "", "not-a-hash"):
                backup = dict(base)
                backup[key] = value
                self.assertFalse(check_promotion_gate(db_backup=backup).allowed)
        for key in ("wal_state", "shm_state"):
            backup = dict(base)
            backup.pop("wal_sha256" if key == "wal_state" else "shm_sha256")
            backup[key] = "missing"
            self.assertFalse(check_promotion_gate(db_backup=backup).allowed)
        self.assertFalse(check_promotion_gate(db_backup={**base, "sidecar_handling": "copied"}).allowed)

    def test_rollback_backup_requires_matching_db_and_sidecar_hashes(self):
        digest, other = "c" * 64, "d" * 64
        expected = {"db_sha256": digest, "wal_sha256": digest, "shm_sha256": digest}
        self.assertTrue(verify_rollback_backup(expected, dict(expected)))
        for key in expected:
            missing = dict(expected)
            missing.pop(key)
            self.assertFalse(verify_rollback_backup(expected, missing))
            mismatch = dict(expected)
            mismatch[key] = other
            self.assertFalse(verify_rollback_backup(expected, mismatch))
        absent = {"db_sha256": digest, "wal_state": "absent", "shm_state": "absent"}
        self.assertTrue(verify_rollback_backup(absent, dict(absent)))
        self.assertFalse(verify_rollback_backup(absent, {"db_sha256": digest, "shm_state": "absent"}))


class TestProjectQueues(unittest.TestCase):
    def test_dependencies_and_path_conflicts(self):
        coordinator = ProjectQueueCoordinator(capacity=3)
        coordinator.enqueue(QueuedTask("first", "setflow", allowed_paths=("/repo/src",), worktree="wt1"))
        coordinator.enqueue(QueuedTask("blocked", "setflow", dependencies=("first",), allowed_paths=("/repo/src/a",), worktree="wt2"))
        coordinator.enqueue(QueuedTask("conflict", "setflow", allowed_paths=("/repo/src/b",), worktree="wt3"))
        dispatched = coordinator.dispatch()
        self.assertEqual([task.task_id for task in dispatched], ["first"])
        coordinator.complete("first")
        self.assertEqual([task.task_id for task in coordinator.dispatch()], ["blocked", "conflict"])

    def test_orkestra_pause_does_not_block_setflow(self):
        coordinator = ProjectQueueCoordinator(capacity=2)
        coordinator.set_paused("orkestra")
        coordinator.enqueue(QueuedTask("o", "orkestra"))
        coordinator.enqueue(QueuedTask("s", "setflow"))
        self.assertEqual([task.task_id for task in coordinator.dispatch()], ["s"])

    def test_orkestra_capacity_cap(self):
        coordinator = ProjectQueueCoordinator(capacity=10)
        for i in range(8):
            coordinator.enqueue(QueuedTask(f"s{i}", "setflow"))
        for i in range(8):
            coordinator.enqueue(QueuedTask(f"o{i}", "orkestra"))
        dispatch = coordinator.dispatch()
        self.assertEqual(len(dispatch), 10)
        self.assertLessEqual(sum(task.project == "orkestra" for task in dispatch), 3)

    def test_setflow_dispatches_at_capacity_share_and_after_orkestra_failure(self):
        coordinator = ProjectQueueCoordinator(capacity=10)
        coordinator.enqueue(QueuedTask("o1", "orkestra", cost_units=3))
        coordinator.enqueue(QueuedTask("s1", "setflow"))
        coordinator.active["o1"] = coordinator.queues["orkestra"].pop(0)
        self.assertEqual([task.task_id for task in coordinator.dispatch(limit=1)], ["s1"])
        coordinator.release("o1")
        coordinator.enqueue(QueuedTask("s2", "setflow"))
        after_failure = coordinator.dispatch(limit=3)
        self.assertIn("s2", [task.task_id for task in after_failure])


if __name__ == "__main__":
    unittest.main()


def test_run_invocation_refuses_protected_executable_before_spawn(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock
    from orkestra.adapters.base import InvocationSpec
    from orkestra.adapters import runner
    import orkestra.kernel.parallel_isolation as isolation

    monkeypatch.setattr(isolation, "is_stable_runtime", lambda: False)

    protected = "/home/orkestra/venv/bin/python-protected"
    spawn = AsyncMock()
    monkeypatch.setattr(runner.asyncio, "create_subprocess_exec", spawn)
    result = asyncio.run(runner.run_invocation(
        InvocationSpec(argv=[protected, "-V"], cwd=str(tmp_path)), object(), lambda event: None
    ))
    assert protected in result.error_detail
    spawn.assert_not_awaited()
    _exercise_executable_resolution(tmp_path, monkeypatch)
    _exercise_cwd_guard(tmp_path, monkeypatch)
    _exercise_run_capture_cwd(tmp_path, monkeypatch)
    _exercise_promotion_backup_refusal(tmp_path)


def test_verification_refuses_protected_executable_before_spawn(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock
    from orkestra.verify import runner
    from orkestra.errors import VerificationError
    import orkestra.kernel.parallel_isolation as isolation

    monkeypatch.setattr(isolation, "is_stable_runtime", lambda: False)

    protected = "/home/orkestra/venv/bin/python-protected"
    spawn = AsyncMock()
    monkeypatch.setattr(runner.asyncio, "create_subprocess_exec", spawn)
    with pytest.raises(VerificationError) as caught:
        asyncio.run(runner.run_verification([f"{protected} -V"], tmp_path))
    assert protected in str(caught.value)
    spawn.assert_not_awaited()


def test_executable_resolution_uses_child_cwd_for_relative_argv_and_path(tmp_path, monkeypatch):
    import orkestra.kernel.parallel_isolation as isolation

    monkeypatch.setattr(isolation, "is_stable_runtime", lambda: False)
    root = tmp_path / "protected"
    (root / "bin").mkdir(parents=True)
    (root / "bin" / "runner").write_text("")
    (root / "bin" / "runner").chmod(0o755)
    monkeypatch.setattr(isolation, "PROTECTED_RUNTIME_PATHS", (root,))
    monkeypatch.chdir(tmp_path)

    assert isolation.protected_runtime_executable("./bin/runner", cwd=root, path="")
    assert isolation.protected_runtime_executable("runner", cwd=root, path="bin")


def test_build_app_refusal_does_not_open_store(tmp_path, monkeypatch):
    from unittest.mock import Mock
    import orkestra.app as app_module
    from orkestra.errors import ConfigError

    (tmp_path / ".orkestra").mkdir()
    (tmp_path / ".orkestra" / "config.toml").write_text("invalid but never loaded")
    import orkestra.kernel.parallel_isolation as isolation
    monkeypatch.setattr(isolation, "is_stable_runtime", lambda: False)
    monkeypatch.setattr(isolation, "PROTECTED_RUNTIME_PATHS", (tmp_path,))
    store = Mock()
    monkeypatch.setattr(app_module, "Store", store)
    with pytest.raises(ConfigError, match="runtime target is protected"):
        app_module.build_app(tmp_path)
    store.assert_not_called()


def _exercise_executable_resolution(tmp_path, monkeypatch):
    import orkestra.kernel.parallel_isolation as isolation
    monkeypatch.setattr(isolation, "is_stable_runtime", lambda: False)
    monkeypatch.setattr(isolation, "PROTECTED_RUNTIME_PATHS", (Path("/safe/venv"),))
    # Use a temporary protected root for symlink and resolution checks.
    root = tmp_path / "venv"
    root.mkdir()
    (root / "bin").mkdir()
    (root / "bin" / "pip").write_text("")
    (root / "bin" / "python").write_text("")
    (root / "bin" / "pip").chmod(0o755)
    (root / "bin" / "python").chmod(0o755)
    (tmp_path / "project").mkdir()
    alias = tmp_path / "alias2"
    alias.symlink_to(root, target_is_directory=True)
    monkeypatch.setattr(isolation, "PROTECTED_RUNTIME_PATHS", (root,))
    cases = [
        ("pip", str(root / "bin"), "/tmp", root / "bin" / "pip"),
        ("pip", "venv/bin", str(tmp_path), root / "bin" / "pip"),
        (str(root / "bin" / ".." / "bin" / "python"), "", "/tmp", root / "bin" / "python"),
        ("../venv/bin/python", "", str(tmp_path / "project"), root / "bin" / "python"),
        (str(alias / "bin" / "pip"), "", "/tmp", root / "bin" / "pip"),
        (str(root / "bin" / "python"), "", "/tmp", root / "bin" / "python"),
    ]
    for command, child_path, cwd, named in cases:
        env_path = child_path or os.environ.get("PATH", "")
        reason = isolation.protected_runtime_executable(command, cwd=cwd, path=env_path)
        assert reason and str(named) in reason


def _exercise_cwd_guard(tmp_path, monkeypatch):
    import orkestra.kernel.parallel_isolation as isolation
    monkeypatch.setattr(isolation, "is_stable_runtime", lambda: False)
    root = tmp_path / "protected"
    root.mkdir()
    monkeypatch.setattr(isolation, "PROTECTED_RUNTIME_PATHS", (root,))
    assert isolation.protected_runtime_cwd(root.parent)
    assert isolation.protected_runtime_cwd(root)
    monkeypatch.chdir(root.parent)
    assert isolation.protected_runtime_cwd(None)


def _exercise_run_capture_cwd(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock
    from orkestra.adapters import runner
    import orkestra.kernel.parallel_isolation as isolation
    monkeypatch.setattr(isolation, "is_stable_runtime", lambda: False)
    monkeypatch.setattr(isolation, "PROTECTED_RUNTIME_PATHS", (tmp_path,))
    spawn = AsyncMock()
    monkeypatch.setattr(runner.asyncio, "create_subprocess_exec", spawn)
    with pytest.raises(PermissionError, match="runtime cwd is protected"):
        asyncio.run(runner.run_capture(["true"], cwd=str(tmp_path)))
    spawn.assert_not_awaited()


def _exercise_promotion_backup_refusal(tmp_path):
    import datetime
    import hashlib
    import subprocess
    import os

    target = tmp_path / "target"
    target.mkdir()
    subprocess.run(["git", "init", "-q", str(target)], check=True)
    subprocess.run(["git", "-C", str(target), "-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "--allow-empty", "-qm", "initial"], check=True)
    commit = subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"], text=True).strip()
    archive = tmp_path / "reviewed.tar"
    with archive.open("wb") as output:
        subprocess.run(["git", "-C", str(target), "archive", "--format=tar", commit], stdout=output, check=True)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    import sqlite3
    database = tmp_path / "db.sqlite"
    with sqlite3.connect(database):
        pass
    backups = tmp_path / "backups"
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (backups / f"bundle.{timestamp}").mkdir(parents=True)
    env = os.environ | {
        "TARGET_DIR": str(target), "DATABASE_PATH": str(database),
        "BACKUP_ROOT": str(backups), "ARCHIVE_PATH": str(archive),
        "ARCHIVE_SHA256": digest, "REVIEWED_COMMIT": commit,
        "SERVICE_NAME": "disposable", "SYSTEMCTL_CMD": "/bin/true",
        "HEALTH_PROBE_CMD": "/bin/true", "PYTHON_BIN": sys.executable,
    }
    script = Path(__file__).resolve().parents[2] / "scripts" / "promote_orkestra.sh"
    result = subprocess.run(["bash", str(script)], env=env, text=True, capture_output=True)
    assert result.returncode != 0
    assert "backup path already exists" in result.stderr

    # A successful promotion and rollback run only against this disposable tree.
    safe = tmp_path / "dryrun"
    safe.mkdir()
    target = safe / "target"
    target.mkdir()
    subprocess.run(["git", "init", "-q", str(target)], check=True)
    (target / ".gitignore").write_text("stale.tmp\n")
    with (target / ".gitignore").open("a") as ignore:
        ignore.write(".orkestra/\n")
    (target / "current.txt").write_text("reviewed\n")
    subprocess.run(["git", "-C", str(target), "add", ".gitignore", "current.txt"], check=True)
    subprocess.run(["git", "-C", str(target), "-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-qm", "reviewed"], check=True)
    (target / "stale.tmp").write_text("must be removed by extraction")
    (target / ".orkestra").mkdir()
    (target / ".orkestra" / "runtime-state").write_text("keep me\n")
    commit = subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"], text=True).strip()
    archive = safe / "bundle.tar"
    with archive.open("wb") as output:
        subprocess.run(["git", "-C", str(target), "archive", "--format=tar", commit], stdout=output, check=True)
    # The reviewed archive remains authoritative even when the clean live checkout
    # has advanced since it was produced.
    subprocess.run(["git", "-C", str(target), "-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "--allow-empty", "-qm", "later live commit"], check=True)
    assert subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"], text=True).strip() != commit
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    database = safe / "runtime.sqlite"
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE sample (value TEXT)")
        db.execute("INSERT INTO sample VALUES ('before')")
    backups = safe / "backups"
    env = os.environ | {
        "TARGET_DIR": str(target), "DATABASE_PATH": str(database), "BACKUP_ROOT": str(backups),
        "ARCHIVE_PATH": str(archive), "ARCHIVE_SHA256": digest, "REVIEWED_COMMIT": commit,
        "SERVICE_NAME": "disposable", "SYSTEMCTL_CMD": "/bin/true", "HEALTH_PROBE_CMD": "/bin/true",
        "PYTHON_BIN": sys.executable,
    }
    promoted = subprocess.run(["bash", str(script)], env=env, text=True, capture_output=True)
    assert promoted.returncode == 0, promoted.stderr
    assert not (target / "stale.tmp").exists()
    assert (target / ".orkestra" / "runtime-state").read_text() == "keep me\n"
    assert (target / ".git").exists()
    bundle_backup = promoted.stdout.split("bundle backup=", 1)[1].split(" ", 1)[0]
    db_backup = promoted.stdout.split("database backup=", 1)[1].strip()
    with sqlite3.connect(database) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("INSERT INTO sample VALUES ('after')")
    cp_bin = safe / "bin"
    cp_bin.mkdir()
    cp_wrapper = cp_bin / "cp"
    cp_wrapper.write_text("#!/usr/bin/env bash\nfor arg in \"$@\"; do dest=\"$arg\"; done\ncase \"$dest\" in *.db-restore.*) printf '%s\\n' \"$dest\" >> \"$RESTORE_STAGE_LOG\";; esac\nexec /bin/cp \"$@\"\n")
    cp_wrapper.chmod(0o755)
    stage_log = safe / "restore-stage.log"
    rollback_env = env | {
        "BUNDLE_BACKUP": bundle_backup, "DB_BACKUP": db_backup,
        "PATH": f"{cp_bin}:{os.environ.get('PATH', '')}", "RESTORE_STAGE_LOG": str(stage_log),
    }
    rollback = subprocess.run(["bash", str(Path(__file__).resolve().parents[2] / "scripts" / "rollback_orkestra.sh")], env=rollback_env, text=True, capture_output=True)
    assert rollback.returncode == 0, rollback.stderr
    db_stage = Path(stage_log.read_text().strip())
    assert db_stage.parent == target.parent
    assert target not in db_stage.parents
    assert (target / "stale.tmp").exists()
    with sqlite3.connect(database) as db:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert db.execute("SELECT value FROM sample").fetchall() == [("before",)]


def test_phase1_block_regressions(tmp_path: Path, monkeypatch) -> None:
    from unittest.mock import patch
    import orkestra.kernel.parallel_isolation as isolation
    with patch.object(isolation, "is_stable_runtime", return_value=False):
        # 1) relative path with '/' must not resolve against parent cwd
        assert isolation.protected_runtime_executable("../bin/python3", cwd="/home/orkestra/orkestra/sub") is not None
        # 2) symlink + '..' must be caught by realpath before normpath
        alias = tmp_path / "alias"
        alias.symlink_to("/home/orkestra/orkestra/sub")
        assert isolation.protected_runtime_executable(str(alias / "../../venv/bin/pip"), cwd="/tmp") is not None

        # 3) end-to-end run_invocation blocks protected cwd without spawning
        from unittest.mock import AsyncMock
        from orkestra.adapters.base import InvocationSpec
        from orkestra.adapters import runner as adapter_runner
        spawn = AsyncMock()
        monkeypatch.setattr(adapter_runner.asyncio, "create_subprocess_exec", spawn)
        result = asyncio.run(adapter_runner.run_invocation(
            InvocationSpec(argv=["/bin/true"], cwd="/home/orkestra/orkestra"), object(), lambda event: None
        ))
        assert "protected" in result.error_detail
        spawn.assert_not_awaited()
