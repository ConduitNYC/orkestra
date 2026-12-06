"""Unit tests: quota tracker - budgets, cooldowns, selection."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from orkestra.kernel.quota import QuotaTracker
from orkestra.kernel.scheduler import Orchestrator
from orkestra.schemas.agent import Usage
from orkestra.schemas.common import TaskKind, TaskState
from orkestra.schemas.config import ProjectConfig
from orkestra.schemas.decision import DecisionOption, HumanDecision
from orkestra.schemas.task import TaskSpec
from orkestra.store import Database, Store


def make_config(alpha_budget: int | None = None) -> ProjectConfig:
    return ProjectConfig.model_validate(
        {
            "version": 1,
            "project": {"name": "q"},
            "agents": {
                "alpha": {
                    "adapter": "fake",
                    **({"token_budget": alpha_budget} if alpha_budget else {}),
                },
                "beta": {"adapter": "fake"},
            },
            "director": {"agent": "alpha"},
        }
    )


@pytest.fixture
def tracker(tmp_path: Path) -> QuotaTracker:
    store = Store(Database(tmp_path / "q.db"))
    run_id = store.create_run("q")
    return QuotaTracker(
        config=make_config(alpha_budget=1000),
        store=store,
        run_id=run_id,
        cooldown_base_s=10.0,
    )


class TestBudgets:
    def test_unlimited_by_default(self, tracker: QuotaTracker) -> None:
        tracker.store.add_usage(tracker.run_id, "beta", None, Usage(input_tokens=10_000_000))
        assert not tracker.budget_exhausted("beta")

    def test_exhaustion_counts_input_plus_output(self, tracker: QuotaTracker) -> None:
        tracker.store.add_usage(
            tracker.run_id, "alpha", None, Usage(input_tokens=600, output_tokens=300)
        )
        assert not tracker.budget_exhausted("alpha")
        tracker.store.add_usage(
            tracker.run_id, "alpha", None, Usage(input_tokens=50, output_tokens=50)
        )
        assert tracker.budget_exhausted("alpha")

    def test_budget_is_per_run(self, tmp_path: Path) -> None:
        store = Store(Database(tmp_path / "q2.db"))
        run1, run2 = store.create_run("a"), store.create_run("b")
        store.add_usage(run1, "alpha", None, Usage(input_tokens=5000))
        tracker = QuotaTracker(config=make_config(1000), store=store, run_id=run2)
        assert not tracker.budget_exhausted("alpha")


class TestCooldowns:
    def test_escalation_and_reset(self, tracker: QuotaTracker) -> None:
        assert tracker.note_rate_limit("alpha") == 10.0
        assert tracker.note_rate_limit("alpha") == 20.0
        assert tracker.note_rate_limit("alpha") == 40.0
        assert tracker.cooling_down("alpha")
        tracker.note_success("alpha")
        assert not tracker.cooling_down("alpha")
        assert tracker.note_rate_limit("alpha") == 10.0  # strikes reset

    def test_cap(self, tracker: QuotaTracker) -> None:
        tracker.cooldown_max_s = 25.0
        tracker.note_rate_limit("alpha")
        tracker.note_rate_limit("alpha")
        assert tracker.note_rate_limit("alpha") == 25.0


class TestPick:
    def test_prefers_primary_when_eligible(self, tracker: QuotaTracker) -> None:
        assert tracker.pick([], "alpha", ["beta"]) == ("alpha", 0.0)

    def test_skips_cooling_agent_immediately(self, tracker: QuotaTracker) -> None:
        tracker.note_rate_limit("alpha")
        agent, wait = tracker.pick([], "alpha", ["beta"])
        assert agent == "beta"
        assert wait == 0.0

    def test_waits_for_soonest_when_all_cooling(self, tracker: QuotaTracker) -> None:
        tracker.note_rate_limit("alpha")  # 10s
        tracker.note_rate_limit("beta")  # 10s
        tracker.note_rate_limit("alpha")  # 20s -> beta is soonest
        agent, wait = tracker.pick([], "alpha", ["beta"])
        assert agent == "beta"
        assert 0.0 < wait <= 10.0

    def test_budget_exhausted_excluded(self, tracker: QuotaTracker) -> None:
        tracker.store.add_usage(tracker.run_id, "alpha", None, Usage(input_tokens=2000))
        assert tracker.pick([], "alpha", ["beta"]) == ("beta", 0.0)
        assert tracker.pick(["beta"], "alpha", ["beta"]) == (None, 0.0)

    def test_failed_agents_excluded(self, tracker: QuotaTracker) -> None:
        assert tracker.pick(["alpha", "beta"], "alpha", ["beta"]) == (None, 0.0)


def test_usage_merge_keeps_cost_unknown_when_either_measurement_is_missing() -> None:
    known = Usage(input_tokens=2, output_tokens=3, total_cost_usd=0.25)
    unknown = Usage(input_tokens=5, output_tokens=7, total_cost_usd=None)

    merged = known.merged(unknown)

    assert merged.input_tokens == 7
    assert merged.output_tokens == 10
    assert merged.total_cost_usd is None


def test_retry_resets_budget_window_and_preserves_history(tracker: QuotaTracker) -> None:
    tracker.store.add_usage(tracker.run_id, "alpha", None, Usage())
    assert tracker.pick([], "alpha", ["beta"]) == ("beta", 0.0)
    task_id = tracker.store.add_task(
        tracker.run_id, TaskSpec(key="retry", title="retry", kind=TaskKind.IMPLEMENT), None
    )
    tracker.store.set_task_state(task_id, TaskState.READY)
    tracker.store.set_task_state(task_id, TaskState.RUNNING)
    tracker.store.set_task_state(task_id, TaskState.BLOCKED)
    decision = HumanDecision(
        decision_id="decision-retry", run_id=tracker.run_id, task_id=task_id,
        question="retry?", why_blocked="budget", options=[DecisionOption(key="retry", label="Retry")],
    )
    tracker.store.add_decision(decision)
    orch = Orchestrator.__new__(Orchestrator)
    orch.store = tracker.store
    orch.apply_decision(decision.decision_id, "retry")
    assert tracker.pick([], "alpha", ["beta"]) == ("alpha", 0.0)
    summary = tracker.store.usage_summary(tracker.run_id)
    assert summary[0]["unknown_calls"] == 1
    assert tracker.store.usage_summary(
        tracker.run_id, min_entry_id=tracker.store.get_run_budget_floor(tracker.run_id)
    ) == []


def test_post_retry_unknown_usage_still_exhausts_budget(tracker: QuotaTracker) -> None:
    tracker.store.set_run_budget_floor(
        tracker.run_id, tracker.store.max_usage_entry_id(tracker.run_id)
    )
    tracker.store.add_usage(tracker.run_id, "alpha", None, Usage())
    assert tracker.budget_exhausted("alpha") is True


def test_execute_scopes_director_usage_sink(tracker: QuotaTracker) -> None:
    class Director:
        usage_sink = None

    director = Director()
    previous_sink = lambda _name, _usage: None
    director.usage_sink = previous_sink
    orch = Orchestrator.__new__(Orchestrator)
    orch.store = tracker.store
    orch.director_service = director

    async def fake_execute(_run_id: str):
        director.usage_sink("director_service", Usage(input_tokens=12, output_tokens=3))
        return None

    orch._execute_run = fake_execute
    asyncio.run(orch.execute(tracker.run_id))
    assert director.usage_sink is previous_sink
    row = next(r for r in tracker.store.usage_summary(tracker.run_id) if r["agent"] == "director_service")
    assert row["input_tokens"] == 12
    assert row["output_tokens"] == 3
