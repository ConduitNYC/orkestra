import json
import pytest
from orkestra.adapters.antigravity_cli import AntigravityParser
from orkestra.schemas.agent import ErrorKind

def test_quota_error_in_result_envelope_is_rate_limit():
    p = AntigravityParser(expect_structured=False)
    list(p.feed_line("429 rate limit: quota exceeded", is_stderr=True))
    list(p.feed_line(json.dumps({"event": "result", "result": {"status": "ERROR", "response": ""}}), is_stderr=False))
    assert p.result(1, 1.0, "/w").error_kind is ErrorKind.RATE_LIMIT
