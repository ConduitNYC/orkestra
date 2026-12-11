"""Native bridge integration: real Git/gates, deterministic offline adapters."""
from __future__ import annotations

import json
import io
import subprocess
import sys
from pathlib import Path

import pytest

from orkestra.adapters.fake import FakeAdapter
from orkestra.app import App
from orkestra.kernel.scheduler import Orchestrator
from orkestra.pipeline_bridge import execute, targets
from orkestra.policy import PolicyEngine
from orkestra.schemas.config import ProjectConfig
from orkestra.schemas.common import TaskKind
from orkestra.schemas.task import TaskBrief
from orkestra.store import Database, Store
from orkestra.workspace import WorkspaceManager


def make_app(root: Path) -> App:
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    (root / "answer.py").write_text("value = 1\n")
    (root / ".gitignore").write_text(".orkestra/\n__pycache__/\n")
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "-c", "user.name=Test", "-c",
                    "user.email=test@example.com", "commit", "-qm", "initial"], check=True)
    config = ProjectConfig.model_validate({
        "version": 1, "project": {"name": "pipeline-test"},
        "agents": {"codex": {"adapter": "codex-cli", "token_budget": 10000},
                   "claude": {"adapter": "claude-code", "token_budget": 10000},
                   "stale": {"adapter": "antigravity-cli", "token_budget": 10000}},
        "director": {"agent": "claude"},
        "verify": {"commands": ["python3 -m py_compile answer.py"], "binding_check": True},
    })
    store = Store(Database(root / ".orkestra/orkestra.db"))
    adapters = {name: FakeAdapter(agent_name=name) for name in config.enabled_agents}
    policy = PolicyEngine(config.policy, list(adapters))
    workspaces = WorkspaceManager(root, policy)
    orch = Orchestrator(root, config, store, adapters, policy, workspaces)
    return App(root, config, store, adapters, policy, workspaces, orch, None)  # type: ignore[arg-type]


def handoff(directive: str = "FAKE:write:answer.py:value = 2") -> dict:
    raw = "## Goal\nChange the answer\n## Target Files\n- answer.py\n## Done When\n- Compiles\n" + directive
    return {"run_id": "pipeline-1", "origin_id": "chat-1", "input_sha256": "abc",
            "request": {"payload": raw}, "master_prompt": raw,
            "routing": {"eligible": ["codex", "claude"], "provider": "codex"}}


@pytest.mark.parametrize("raw", ["", "## Target Files\n- ../escape", "## Target Files\n- .git/config",
                                 "## Target Files\n- *.py", "## Target Files\n- /tmp/file"])
def test_target_scope_fails_closed(raw: str) -> None:
    with pytest.raises(ValueError):
        targets(raw)


def test_claude_review_cannot_edit_or_execute_shell(tmp_path: Path) -> None:
    from orkestra.adapters.claude_code import ClaudeCodeAdapter
    adapter = ClaudeCodeAdapter(autonomy="unsafe-full", run_commands=True)
    brief = TaskBrief(task_id="review-1", run_id="run-1", title="Review", kind=TaskKind.REVIEW,
                      instructions="Review the changes", cwd=str(tmp_path), timeout_s=60)
    argv = adapter.build_invocation(brief).argv
    assert argv[argv.index("--permission-mode") + 1] == "plan"
    assert argv[argv.index("--tools") + 1] == "Read,Glob,Grep"
    assert "bypassPermissions" not in argv


@pytest.mark.parametrize("case", ["pass", "outside", "gate_fail", "review_reject"])
async def test_real_native_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    app = make_app(tmp_path)
    monkeypatch.setattr("orkestra.pipeline_bridge.build_app", lambda root: app)
    receipt = tmp_path / ".orkestra/receipt.json"
    directive = {"pass": "FAKE:write:answer.py:value = 2",
                 "outside": "FAKE:write:answer.py:value = 2\nFAKE:write:outside.txt:unexpected",
                 "gate_fail": "FAKE:write:answer.py:this is invalid python!",
                 "review_reject": "FAKE:write:answer.py:value = 2\nFAKE:reject:needs changes"}[case]
    result = await execute(tmp_path, handoff(directive), receipt)
    assert result["ok"] is (case == "pass"), result
    assert result["native_run_id"]
    assert json.loads(receipt.read_text()) == result
    assert (tmp_path / "answer.py").read_text() == "value = 1\n"
    assert subprocess.check_output(["git", "-C", str(tmp_path), "branch", "--show-current"], text=True).strip() == "main"
    if case == "pass":
        assert result["verification"]["proved_gate_records"] > 0
    if case == "outside":
        assert result["verification"]["outside_target_files"] == ["outside.txt"]


@pytest.mark.parametrize("case", ["no_gates", "no_binding", "no_review", "unlimited", "push", "no_reviewer"])
async def test_preflight_never_spends_on_missing_controls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    app = make_app(tmp_path)
    if case == "no_gates":
        app.config.verify.commands = []
    elif case == "no_binding":
        app.config.verify.binding_check = False
    elif case == "no_review":
        app.config.policy.require_review = False
    elif case == "unlimited":
        app.config.agents["claude"].token_budget = None
    elif case == "push":
        app.config.policy.allow_push = True
    request = handoff()
    if case == "no_reviewer":
        request["routing"]["eligible"] = ["codex"]
    monkeypatch.setattr("orkestra.pipeline_bridge.build_app", lambda root: app)
    called = []
    async def forbidden(*args, **kwargs):
        called.append(True)
        raise AssertionError("preflight dispatched an adapter")
    monkeypatch.setattr(app.orchestrator, "_invoke", forbidden)
    with pytest.raises(ValueError):
        await execute(tmp_path, request, tmp_path / ".orkestra/receipt.json")
    assert called == []


def test_native_claim_replays_receipt_without_a_second_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from orkestra import pipeline_bridge
    calls = []
    async def offline_execute(root, request, receipt):
        calls.append(request['run_id'])
        result = {'ok': True, 'native_run_id': 'native-1', 'output': 'verified'}
        pipeline_bridge.write_receipt(receipt, result)
        return result
    monkeypatch.setattr(pipeline_bridge, 'execute', offline_execute)
    monkeypatch.setattr(sys, 'argv', ['bridge', '--root', str(tmp_path)])
    raw = json.dumps(handoff()).encode()
    for _ in range(2):
        monkeypatch.setattr(sys, 'stdin', io.TextIOWrapper(io.BytesIO(raw)))
        assert pipeline_bridge.main() == 0
        assert json.loads(capsys.readouterr().out)['native_run_id'] == 'native-1'
    assert calls == ['pipeline-1']
    changed = handoff()
    changed['origin_id'] = 'another-origin'
    monkeypatch.setattr(sys, 'stdin', io.TextIOWrapper(io.BytesIO(json.dumps(changed).encode())))
    assert pipeline_bridge.main() == 2
    assert 'conflict' in json.loads(capsys.readouterr().out)['output']
    assert calls == ['pipeline-1']
