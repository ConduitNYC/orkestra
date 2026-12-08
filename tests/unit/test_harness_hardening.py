from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from orkestra.adapters.antigravity_cli import AntigravityParser
from orkestra.adapters.fake import FakeAdapter
from orkestra.kernel.scheduler import Orchestrator
from orkestra.policy import PolicyEngine
from orkestra.schemas.agent import ErrorKind, EventKind, ResultStatus
from orkestra.schemas.common import RunState, TaskKind, TaskState
from orkestra.schemas.config import AgentConfig, PolicyConfig, ProjectConfig, ProjectSection, VerifyConfig
from orkestra.schemas.config import DirectorConfig
from orkestra.schemas.task import Assignment, TaskSpec
from orkestra.store import Database, Store
from orkestra.workspace.worktrees import WorkspaceManager


def _parser_result(parser: AntigravityParser, *, code: int = 0):
    return parser.result(code, 0.1, "/tmp")


def _feed(parser: AntigravityParser, line: str, *, is_stderr: bool) -> None:
    list(parser.feed_line(line, is_stderr=is_stderr))


class TestAntigravityHardening(unittest.TestCase):
    def test_antigravity_failed_exit_stderr_permission_denied(self):
        p = AntigravityParser(False)
        _feed(p, "permission denied by headless policy", is_stderr=True)
        _feed(p, json.dumps({"event": "result", "result": {"status": "FAILED"}}), is_stderr=False)
        self.assertEqual(_parser_result(p, code=1).error_kind, ErrorKind.POLICY)

    def test_antigravity_success_ignores_stderr_and_permission_prose(self):
        for text, structured in [("I don't have permission, says the quoted log", False),
                                 ('{"message":"permission denied"}', True)]:
            p = AntigravityParser(structured)
            _feed(p, "permission denied in unrelated stderr noise", is_stderr=True)
            _feed(p, json.dumps({"event":"result","result":{"status":"SUCCESS","response":text}}), is_stderr=False)
            self.assertEqual(_parser_result(p).status, ResultStatus.OK)
        p = AntigravityParser(False)
        _feed(p, "permission denied", is_stderr=True)
        _feed(p, json.dumps({"event":"result","result":{"status":"SUCCESS","response":"all done"}}), is_stderr=False)
        self.assertEqual(_parser_result(p).status, ResultStatus.OK)

    def test_antigravity_streamed_deltas_preserved_and_truly_empty_fails(self):
        p = AntigravityParser(False)
        _feed(p, json.dumps({"event":"step_update","step_update":{"step_type":"agent_response","text_delta":"hello "}}), is_stderr=False)
        _feed(p, json.dumps({"event":"step_update","step_update":{"step_type":"agent_response","text_delta":"world"}}), is_stderr=False)
        _feed(p, json.dumps({"event":"result","result":{"status":"SUCCESS","response":""}}), is_stderr=False)
        self.assertEqual(_parser_result(p).final_text, "hello world")
        for delta in ({}, {"text_delta":""}):
            p = AntigravityParser(False)
            _feed(p, json.dumps({"event":"step_update","step_update":{"step_type":"agent_response",**delta}}), is_stderr=False)
            _feed(p, json.dumps({"event":"result","result":{"status":"SUCCESS","response":""}}), is_stderr=False)
            self.assertEqual(_parser_result(p).error_kind, ErrorKind.INVALID_OUTPUT)
        p = AntigravityParser(False)
        _feed(p, json.dumps({"event":"step_update","step_update":{"step_type":"run_command"}}), is_stderr=False)
        _feed(p, json.dumps({"event":"result","result":{"status":"SUCCESS","response":""}}), is_stderr=False)
        self.assertEqual(_parser_result(p).status, ResultStatus.OK)

    def test_antigravity_plain_text_fallback_permission_paths(self):
        for output, stderr, code, expected in [
            ("finished", "permission denied warning", 0, ResultStatus.OK),
            ("I don't have permission (quoted explanation)", "", 0, ResultStatus.OK),
            ("", "permission denied", 2, ErrorKind.POLICY),
        ]:
            p = AntigravityParser(False)
            if output: _feed(p, output, is_stderr=False)
            if stderr: _feed(p, stderr, is_stderr=True)
            r = _parser_result(p, code=code)
            self.assertEqual(r.status if expected is ResultStatus.OK else r.error_kind, expected)

    def test_antigravity_success_empty_response_fails_without_activity(self):
        p = AntigravityParser(False)
        _feed(p, json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": ""}}), is_stderr=False)
        result = _parser_result(p)
        self.assertEqual(result.error_kind, ErrorKind.INVALID_OUTPUT)


class TestHarnessHelpers(unittest.TestCase):
    def _orchestrator(self, tmp: Path, *, adapter: str = "fake", run_commands=None, autonomy="safe"):
        agents = {
            "alpha": AgentConfig(adapter=adapter, **({} if run_commands is None else {"run_commands": run_commands}), autonomy=autonomy),
            "beta": AgentConfig(adapter="fake"),
        }
        cfg = ProjectConfig(version=1, project=ProjectSection(name="demo"), agents=agents, director=DirectorConfig(agent="alpha"),
                            policy=PolicyConfig(require_review=False), verify=VerifyConfig(binding_check=False))
        policy = PolicyEngine(cfg.policy, ["alpha", "beta"])
        return Orchestrator(tmp, cfg, Store(Database(tmp / "db.sqlite")),
                            {"alpha": FakeAdapter(agent_name="alpha"), "beta": FakeAdapter(agent_name="beta")},
                            policy, WorkspaceManager(tmp, policy))

    def test_bounded_description_truncation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); orch = self._orchestrator(root)
            run = orch.store.create_run("demo")
            tid = orch.store.add_task(run, TaskSpec(key="t", title="t", kind=TaskKind.IMPLEMENT, description="x" * 24000), None)
            row = orch.store.get_task(tid)
            self.assertEqual(orch._bounded_description(run, row), "x" * 24000)
            long_id = orch.store.add_task(run, TaskSpec(key="long", title="t", kind=TaskKind.IMPLEMENT, description="x" * 24001), None)
            out = orch._bounded_description(run, orch.store.get_task(long_id))
            self.assertIn("[TRUNCATED:", out)
            self.assertTrue(any(e["kind"] == EventKind.WARNING.value and "truncated" in e["text"] for e in orch.store.events_for_run(run)))

    def test_codex_run_commands_default_and_opt_out(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertTrue(self._orchestrator(root, adapter="codex-cli")._agent_can_run_commands("alpha"))
            self.assertFalse(self._orchestrator(root, adapter="codex-cli", run_commands=False)._agent_can_run_commands("alpha"))
            self.assertFalse(self._orchestrator(root)._agent_can_run_commands("alpha"))
            self.assertFalse(self._orchestrator(root, adapter="claude-code")._agent_can_run_commands("alpha"))
            self.assertTrue(self._orchestrator(root, run_commands=True)._agent_can_run_commands("alpha"))
            self.assertTrue(self._orchestrator(root, autonomy="unsafe-full")._agent_can_run_commands("alpha"))


class TestEmptyDiffOrchestration(unittest.IsolatedAsyncioTestCase):
    async def _run(self, kind: TaskKind):
        temp = tempfile.TemporaryDirectory()
        root = Path(temp.name)
        subprocess.run(["git", "init", "-b", "main"], cwd=root, check=True, capture_output=True)
        (root / "seed.txt").write_text("seed\n")
        subprocess.run(["git", "add", "seed.txt"], cwd=root, check=True)
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@e.invalid", "commit", "-m", "initial"], cwd=root, check=True, capture_output=True)
        agents = {"alpha": AgentConfig(adapter="fake"), "beta": AgentConfig(adapter="fake")}
        cfg = ProjectConfig(version=1, project=ProjectSection(name="demo"), agents=agents, director=DirectorConfig(agent="alpha"),
            policy=PolicyConfig(max_attempts_per_task=2, require_review=False), verify=VerifyConfig(binding_check=False))
        db = Store(Database(root / "db.sqlite")); policy = PolicyEngine(cfg.policy, list(agents))
        orch = Orchestrator(root, cfg, db, {"alpha": FakeAdapter(agent_name="alpha"), "beta": FakeAdapter(agent_name="beta")}, policy, WorkspaceManager(root, policy))
        run = db.create_run("demo")
        base, branch = await orch.workspaces.start_run(run)
        db.set_run_git(run, base, branch)
        tid = db.add_task(run, TaskSpec(key="t", title="empty", kind=kind, description="FAKE:text:did nothing"), Assignment(primary="alpha"))
        state = await orch.execute(run)
        row = db.get_task(tid)
        result = (temp, db, run, state, row)
        return result

    async def test_mutating_empty_diff_never_done_and_terminates(self):
        temp, store, run, state, task = await self._run(TaskKind.IMPLEMENT)
        self.addCleanup(temp.cleanup)
        self.assertNotEqual(state, RunState.COMPLETE)
        self.assertNotEqual(task.state, TaskState.DONE)
        self.assertEqual(task.attempt_count, 2)
        self.assertTrue(any(e["kind"] == EventKind.WARNING.value and "produced no repository changes" in e["text"] for e in store.events_for_run(run)))

    async def test_non_mutating_empty_diff_still_done(self):
        temp, _, _, _, task = await self._run(TaskKind.RESEARCH)
        self.addCleanup(temp.cleanup)
        self.assertEqual(task.state, TaskState.DONE)
