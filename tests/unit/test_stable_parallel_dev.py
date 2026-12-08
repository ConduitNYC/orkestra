from __future__ import annotations

import unittest
import asyncio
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

    protected = "/home/orkestra/venv/bin/python-protected"
    spawn = AsyncMock()
    monkeypatch.setattr(runner.asyncio, "create_subprocess_exec", spawn)
    result = asyncio.run(runner.run_invocation(
        InvocationSpec(argv=[protected, "-V"], cwd=str(tmp_path)), object(), lambda event: None
    ))
    assert protected in result.error_detail
    spawn.assert_not_awaited()


def test_verification_refuses_protected_executable_before_spawn(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock
    from orkestra.verify import runner
    from orkestra.errors import VerificationError

    protected = "/home/orkestra/venv/bin/python-protected"
    spawn = AsyncMock()
    monkeypatch.setattr(runner.asyncio, "create_subprocess_exec", spawn)
    with pytest.raises(VerificationError) as caught:
        asyncio.run(runner.run_verification([f"{protected} -V"], tmp_path))
    assert protected in str(caught.value)
    spawn.assert_not_awaited()


def test_build_app_refusal_does_not_open_store(tmp_path, monkeypatch):
    from unittest.mock import Mock
    import orkestra.app as app_module
    from orkestra.errors import ConfigError

    (tmp_path / ".orkestra").mkdir()
    (tmp_path / ".orkestra" / "config.toml").write_text("invalid but never loaded")
    monkeypatch.setattr(app_module, "protected_runtime_target", lambda *paths: "test protected path")
    store = Mock()
    monkeypatch.setattr(app_module, "Store", store)
    with pytest.raises(ConfigError, match="test protected path"):
        app_module.build_app(tmp_path)
    store.assert_not_called()
