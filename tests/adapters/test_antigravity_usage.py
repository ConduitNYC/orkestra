import json

import pytest

from orkestra.adapters.antigravity_cli import AntigravityCliAdapter, AntigravityParser
from orkestra.schemas.agent import ErrorKind
from orkestra.schemas.task import TaskBrief, TaskKind


def _result(usage: object = ...):
    parser = AntigravityParser(expect_structured=False)
    result: dict[str, object] = {
        "status": "SUCCESS",
        "response": "done",
    }
    if usage is not ...:
        result["usage"] = usage
    list(parser.feed_line(json.dumps({"event": "result", "result": result}), is_stderr=False))
    return parser.result(0, 1.0, "/work")


def test_missing_usage_block_is_unknown() -> None:
    usage = _result().usage
    assert usage.input_tokens is None
    assert usage.output_tokens is None


@pytest.mark.parametrize("usage_data", [{"input_tokens": 10}, {"input_tokens": 10, "output_tokens": None}])
def test_partial_usage_preserves_unknown_fields(usage_data: dict[str, object]) -> None:
    usage = _result(usage_data).usage
    assert usage.input_tokens == 10
    assert usage.output_tokens is None


def test_explicit_zero_tokens_are_preserved() -> None:
    usage = _result({"input_tokens": 0, "output_tokens": 0}).usage
    assert usage.input_tokens == 0
    assert usage.output_tokens == 0


def test_cached_tokens_and_cost_are_preserved() -> None:
    usage = _result(
        {
            "input_tokens": 120,
            "output_tokens": 35,
            "cached_input_tokens": 80,
            "total_cost_usd": 0.0125,
        }
    ).usage
    assert usage.input_tokens == 120
    assert usage.output_tokens == 35
    assert usage.cached_input_tokens == 80
    assert usage.total_cost_usd == 0.0125


@pytest.mark.parametrize("bad_value", [True, False, float("nan"), float("inf"), float("-inf")])
def test_invalid_numeric_usage_values_are_unknown(bad_value: float | bool) -> None:
    usage = _result(
        {
            "input_tokens": bad_value,
            "output_tokens": bad_value,
            "cached_input_tokens": bad_value,
            "total_cost_usd": bad_value,
        }
    ).usage
    assert usage.input_tokens is None
    assert usage.output_tokens is None
    assert usage.cached_input_tokens is None
    assert usage.total_cost_usd is None


@pytest.mark.parametrize("usage_data", [None, "not-a-dict", 0])
def test_non_dict_usage_is_unknown(usage_data: object) -> None:
    usage = _result(usage_data).usage
    assert usage.input_tokens is None
    assert usage.output_tokens is None
    assert usage.cached_input_tokens is None
    assert usage.total_cost_usd is None


@pytest.mark.parametrize(
    ("stderr", "envelope", "kind"),
    [
        ("429 rate limit: quota exceeded", {}, ErrorKind.RATE_LIMIT),
        ("", {"error": "RESOURCE_EXHAUSTED"}, ErrorKind.RATE_LIMIT),
        ("please sign in", {}, ErrorKind.AUTH),
        ("", {"response": "the author could not finish the quota module"}, ErrorKind.UNKNOWN),
    ],
)
def test_failed_envelope_is_classified(
    stderr: str, envelope: dict[str, object], kind: ErrorKind
) -> None:
    parser = AntigravityParser(expect_structured=False)
    list(parser.feed_line(stderr, is_stderr=True))
    line = json.dumps({"event": "result", "result": {"status": "ERROR", **envelope}})
    list(parser.feed_line(line, is_stderr=False))
    assert parser.result(1, 1.0, "/work").error_kind is kind


def _prompt(monkeypatch: pytest.MonkeyPatch, instructions: str) -> str:
    monkeypatch.delenv("ORKESTRA_AGY_MAX_PROMPT_CHARS", raising=False)
    brief = TaskBrief(
        task_id="t", run_id="r", title="t", kind=TaskKind.REVIEW,
        instructions=instructions, cwd="/work", timeout_s=60,
    )
    return AntigravityCliAdapter().build_invocation(brief).argv[2]


@pytest.mark.parametrize("follow_up", ["FIX-ME-MARKER", "y" * 15000 + "FIX-ME-MARKER"])
def test_prompt_cap_keeps_follow_up_context(
    monkeypatch: pytest.MonkeyPatch, follow_up: str
) -> None:
    prompt = _prompt(
        monkeypatch,
        "# Task\n" + "x" * 20000 + "\n## Rules\nRULE\n## Follow-up context\n" + follow_up,
    )
    assert prompt.startswith("# Task")
    assert prompt.endswith("FIX-ME-MARKER")
    assert "[truncated " in prompt
    assert len(prompt) < 16100


def test_short_prompt_is_not_truncated(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _prompt(monkeypatch, "short task") == "short task"
