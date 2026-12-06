from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from orkestra.capabilities.matrix import build_matrix
from orkestra.cli.main import app
from orkestra.director.heuristic import heuristic_plan
from orkestra.kernel.scheduler import Orchestrator
from orkestra.policy import PolicyEngine
from orkestra.schemas.agent import Usage
from orkestra.schemas.common import RunState, TaskKind, TaskState
from orkestra.schemas.config import ProjectConfig, load_config
from orkestra.schemas.task import Assignment, TaskSpec
from orkestra.store import Database, Store
from orkestra.workspace import WorkspaceManager


def _config() -> ProjectConfig:
    return ProjectConfig.model_validate({
        "version": 1,
        "project": {"name": "demo"},
        "agents": {
            "codex": {"adapter": "codex-cli"},
            "claude": {"adapter": "claude-code"},
            "antigravity": {"adapter": "antigravity-cli"},
        },
        "director": {"agent": "claude"},
    })


def _init_git(root: Path) -> None:
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
    (root / "README.md").write_text("init\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)


def test_default_primary_and_routing() -> None:
    cfg = _config()
    assert cfg.policy.primary_agent == "codex"
    for primary in ("codex", "claude", "antigravity"):
        plan = heuristic_plan("spec", list(cfg.enabled_agents), build_matrix([]), [], preferred_primary=primary)
        assert all(p.assignment.primary == primary and p.assignment.fallbacks == [] for p in plan.tasks)
        assert all(p.assignment.reviewers[0] != primary for p in plan.tasks)


def test_old_configuration_defaults_primary(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        'version=1\n[project]\nname="demo"\n'
        '[agents.alpha]\nadapter="fake"\n[agents.beta]\nadapter="fake"\n'
        '[director]\nagent="alpha"\n',
        encoding="utf-8",
    )
    assert load_config(path).policy.primary_agent == "codex"
    path.write_text(
        'version=1\n[project]\nname="demo"\n'
        '[agents.alpha]\nadapter="fake"\n[agents.beta]\nadapter="fake"\n'
        '[director]\nagent="alpha"\n[policy]\nprimary_agent="chatgpt"\n',
        encoding="utf-8",
    )
    assert load_config(path).policy.primary_agent == "codex"


def test_heuristic_never_selects_primary_as_reviewer() -> None:
    plan = heuristic_plan("x", ["codex", "claude", "antigravity"], build_matrix([]), [], preferred_primary="claude")
    assert all("claude" not in p.assignment.reviewers for p in plan.tasks)


def test_cli_primary_rewrites_config_and_preserves_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path
    (project / ".orkestra").mkdir()
    config = project / ".orkestra/config.toml"
    config.write_text(
        'version=1\n[project]\nname="demo"\n'
        '[agents.codex]\nadapter="codex-cli"\n'
        '[agents.claude]\nadapter="claude-code"\n'
        '[agents.antigravity]\nadapter="antigravity-cli"\n'
        '[director]\nagent="claude"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(project)
    from orkestra.app import build_app

    app_ctx = build_app(offline=True)
    rid = app_ctx.store.create_run("demo", {"sentinel": True})
    with app_ctx.store.db.tx() as conn:
        conn.execute("UPDATE runs SET state='running' WHERE run_id=?", (rid,))
    app_ctx.store.db.close()

    runner = CliRunner()
    assert runner.invoke(app, ["primary", "status"]).exit_code == 0
    for target in ("claude", "antigravity", "codex"):
        assert runner.invoke(app, ["primary", target]).exit_code == 0
        assert load_config(config).policy.primary_agent == target
    assert runner.invoke(app, ["primary", "bogus"]).exit_code != 0
    alias_result = runner.invoke(app, ["primary", "chatgpt"])
    assert alias_result.exit_code == 0
    assert 'primary_agent = "codex"' in config.read_text(encoding="utf-8")
    assert load_config(config).policy.primary_agent == "codex"
    assert "codex" in alias_result.output and "codex-cli" not in alias_result.output
    assert runner.invoke(app, ["primary", "bogus"]).exit_code != 0
    assert runner.invoke(app, ["primary", "claude"]).exit_code == 0

    db = Database(project / ".orkestra/orkestra.db")
    row = db.query_one("SELECT state, payload FROM runs WHERE run_id=?", (rid,))
    assert row["state"] == "running" and json.loads(row["payload"]) == {"sentinel": True}
    db.close()


@pytest.mark.parametrize("reason", ["quota", "unknown_usage", "unknown_inventory", "unavailable_bool", "unavailable_str", "missing_adapter"])
@pytest.mark.asyncio
async def test_execute_fails_closed_primary(tmp_path: Path, reason: str) -> None:
    from orkestra.adapters.fake import FakeAdapter

    _init_git(tmp_path)
    cfg = _config()
    cfg.agents["codex"].token_budget = 1000
    policy = PolicyEngine(cfg.policy, list(cfg.enabled_agents))
    store = Store(Database(tmp_path / ".orkestra/orkestra.db"))
    adapters = {n: FakeAdapter(agent_name=n) for n in cfg.enabled_agents}
    if reason == "missing_adapter":
        adapters.pop("codex")
    wm = WorkspaceManager(tmp_path, policy)
    orch = Orchestrator(tmp_path, cfg, store, adapters, policy, wm)
    run = store.create_run("demo", {"primary_enforced": True, "agents": {"codex": {"available": True}}})
    await wm.start_run(run)
    tid = store.add_task(
        run,
        TaskSpec(key="t", title="T", kind=TaskKind.IMPLEMENT, description="FAKE:write:out.txt:ok"),
        Assignment(primary="codex", reviewers=["claude"], fallbacks=[]),
    )
    if reason == "quota":
        store.add_usage(run, "codex", None, Usage(input_tokens=1000, output_tokens=0))
    elif reason == "unknown_usage":
        store.add_usage(run, "codex", None, Usage())
    elif reason == "unknown_inventory":
        store.update_run_payload(run, agents={})
    elif reason == "unavailable_bool":
        store.update_run_payload(run, agents={"codex": {"available": False}})
    elif reason == "unavailable_str":
        store.update_run_payload(run, agents={"codex": {"available": "False"}})

    state = await orch.execute(run)
    assert state == RunState.WAITING_HUMAN
    trow = store.get_task(tid)
    assert trow.state == TaskState.BLOCKED
    assert trow.attempt_count == 0
    ev = store.get_run(run).payload["task_evidence"]["t"]
    assert ev == {"effective_primary": "codex", "actual_executing_agent": None, "actual_reviewing_agent": None}
    assert any(
        "unavailable" in e["text"] or "quota" in e["text"] or "unknown" in e["text"]
        for e in store.events_for_run(run)
    )
    store.db.close()


@pytest.mark.asyncio
async def test_execute_independent_review_and_evidence(tmp_path: Path) -> None:
    from orkestra.adapters.fake import FakeAdapter

    _init_git(tmp_path)
    cfg = _config()
    cfg.policy.require_review = True
    policy = PolicyEngine(cfg.policy, list(cfg.enabled_agents))
    store = Store(Database(tmp_path / ".orkestra/orkestra.db"))
    adapters = {n: FakeAdapter(agent_name=n) for n in cfg.enabled_agents}
    wm = WorkspaceManager(tmp_path, policy)
    orch = Orchestrator(tmp_path, cfg, store, adapters, policy, wm)
    run = store.create_run(
        "demo",
        {
            "primary_enforced": True,
            "agents": {"codex": {"available": True}, "claude": {"available": True}, "antigravity": {"available": True}},
        },
    )
    await wm.start_run(run)
    store.add_task(
        run,
        TaskSpec(key="build", title="Build", kind=TaskKind.IMPLEMENT, description="FAKE:write:out.txt:ok"),
        Assignment(primary="codex", reviewers=["claude"], fallbacks=[]),
    )
    state = await orch.execute(run)
    assert state == RunState.COMPLETE, [e["text"] for e in store.events_for_run(run)]
    ev = store.get_run(run).payload["task_evidence"]["build"]
    assert ev["effective_primary"] == "codex"
    assert ev["actual_executing_agent"] == "codex"
    assert ev["actual_reviewing_agent"] == "claude"
    assert ev["actual_reviewing_agent"] != ev["effective_primary"]
    assert any("task evidence: build" in e["text"] for e in store.events_for_run(run))
    store.db.close()


@pytest.mark.asyncio
async def test_execute_blocks_when_only_primary_can_review(tmp_path: Path) -> None:
    from orkestra.adapters.fake import FakeAdapter

    _init_git(tmp_path)
    cfg = _config()
    cfg.policy.require_review = True
    policy = PolicyEngine(cfg.policy, list(cfg.enabled_agents))
    store = Store(Database(tmp_path / ".orkestra/orkestra.db"))
    adapters = {"codex": FakeAdapter(agent_name="codex")}
    wm = WorkspaceManager(tmp_path, policy)
    orch = Orchestrator(tmp_path, cfg, store, adapters, policy, wm)
    run = store.create_run("demo", {"primary_enforced": True, "agents": {"codex": {"available": True}}})
    await wm.start_run(run)
    tid = store.add_task(
        run,
        TaskSpec(key="solo", title="Solo", kind=TaskKind.IMPLEMENT, description="FAKE:write:out.txt:ok"),
        Assignment(primary="codex", reviewers=["codex"], fallbacks=[]),
    )
    state = await orch.execute(run)
    assert state == RunState.WAITING_HUMAN
    assert store.get_task(tid).state == TaskState.BLOCKED
    ev = store.get_run(run).payload["task_evidence"]["solo"]
    assert ev["effective_primary"] == "codex" and ev["actual_reviewing_agent"] is None
    store.db.close()
