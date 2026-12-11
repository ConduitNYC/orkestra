import json
import pytest
from orkestra.adapters.antigravity_cli import AntigravityParser
from orkestra.schemas.agent import ErrorKind

def test_quota_error_in_result_envelope_is_rate_limit():
    p = AntigravityParser(expect_structured=False)
    list(p.feed_line("429 rate limit: quota exceeded", is_stderr=True))
    list(p.feed_line(json.dumps({"event": "result", "result": {"status": "ERROR", "response": ""}}), is_stderr=False))
    assert p.result(1, 1.0, "/w").error_kind is ErrorKind.RATE_LIMIT

def _brief():
    from orkestra.schemas.task import TaskBrief, TaskKind
    return TaskBrief(task_id="t", run_id="r", title="t", kind=list(TaskKind)[0], cwd="/w", timeout_s=60,
        instructions="x" * 20000 + "\n## Follow-up context\nFIX-ME-MARKER")

def test_prompt_cap_keeps_follow_up_context(monkeypatch):
    from orkestra.adapters.antigravity_cli import AntigravityCliAdapter
    monkeypatch.delenv("ORKESTRA_AGY_MAX_PROMPT_CHARS", raising=False)
    assert "FIX-ME-MARKER" in AntigravityCliAdapter().build_invocation(_brief()).argv[2]

def test_non_integer_prompt_cap_falls_back_to_default(monkeypatch):
    from orkestra.adapters.antigravity_cli import AntigravityCliAdapter
    monkeypatch.setenv("ORKESTRA_AGY_MAX_PROMPT_CHARS", "abc")
    assert "FIX-ME-MARKER" in AntigravityCliAdapter().build_invocation(_brief()).argv[2]
