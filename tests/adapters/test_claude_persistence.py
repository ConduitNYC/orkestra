from __future__ import annotations
import asyncio, base64, json, stat
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from orkestra.adapters.claude_code import ClaudeCodeAdapter
from orkestra.adapters.runner import run_invocation
from orkestra.kernel.scheduler import Orchestrator, validate_review_result
from orkestra.schemas.agent import ErrorKind, ResultStatus
from orkestra.schemas.common import TaskKind
from orkestra.schemas.task import TaskBrief
from orkestra.store import Database, Store

def make_cli(tmp_path: Path, stdout_line: str, marker: Path | None = None) -> Path:
    cli=tmp_path/'claude-fixture'
    marker_code=f"Path({str(marker)!r}).write_text('started')" if marker else 'pass'
    cli.write_text("#!/usr/bin/env python3\nfrom pathlib import Path\n"+marker_code+"\nprint("+repr(stdout_line)+")\n")
    cli.chmod(0o700); return cli

def brief(path: Path) -> TaskBrief:
    from orkestra.schemas.director import ReviewVerdict
    return TaskBrief(task_id='task_fixture',run_id='run_fixture',title='review fixture',kind=TaskKind.REVIEW,instructions='offline',cwd=str(path),timeout_s=5,json_schema=ReviewVerdict.model_json_schema())

def envelope(structured=None,result='',usage=None):
    value={'type':'result','subtype':'success','is_error':False,'result':result,'session_id':'fixture-session','usage':usage or {}}
    if structured is not None: value['structured_output']=structured
    return json.dumps(value)

def invoke(path: Path,line: str,transcript: Path):
    b=brief(path); adapter=ClaudeCodeAdapter(model='fixture'); cli=make_cli(path,line); adapter.which=lambda:str(cli)
    spec=replace(adapter.build_invocation(b),transcript_path=str(transcript))
    result=asyncio.run(run_invocation(spec,adapter.make_parser(b),lambda event:None)); return result,spec

def test_actual_claude_valid_verdict_captures_raw_and_persists_usage(tmp_path: Path):
    verdict={'schema_version':1,'approve':True,'findings':[],'required_changes':[],'severity':'none'}
    raw=envelope(verdict,json.dumps(verdict),{'input_tokens':11,'output_tokens':7})
    transcript=tmp_path/'secure'/'run'/'attempt.jsonl'; result,spec=invoke(tmp_path,raw,transcript)
    assert result.ok and validate_review_result(result).ok
    assert spec.argv[spec.argv.index('--output-format')+1]=='json' and '--json-schema' in spec.argv
    assert stat.S_IMODE(transcript.stat().st_mode)==0o600
    record=json.loads(transcript.read_text().splitlines()[0]); assert base64.b64decode(record['raw_b64']).decode().strip()==raw
    store=Store(Database(tmp_path/'store.db')); run=store.create_run('fixture')
    orch=object.__new__(Orchestrator); orch.config=SimpleNamespace(policy=SimpleNamespace(sandbox='none'),agents={}); orch.store=store
    orch._attempt_event_cb=lambda *args: (lambda event: None)
    cli=make_cli(tmp_path,raw); adapter=ClaudeCodeAdapter(model='fixture'); adapter.which=lambda:str(cli)
    persisted=asyncio.run(orch._invoke(adapter,brief(tmp_path),run,'task_fixture','attempt_fixture',asyncio.Event(),agent_name='claude'))
    summary=store.usage_summary(run)[0]; assert persisted.ok and summary['input_tokens']==11 and summary['output_tokens']==7 and summary['unknown_calls']==0
    assert (tmp_path/'transcripts'/run/'attempt_fixture.jsonl').exists()

def test_actual_claude_malformed_json_preserves_response_and_unknown_usage(tmp_path: Path):
    result,_=invoke(tmp_path,'{malformed',tmp_path/'raw.jsonl')
    assert result.status is ResultStatus.ERROR and result.error_kind is ErrorKind.INVALID_OUTPUT
    assert result.usage.input_tokens is None and result.usage.output_tokens is None
    assert '{malformed' in base64.b64decode(json.loads((tmp_path/'raw.jsonl').read_text())['raw_b64']).decode()
    store=Store(Database(tmp_path/'store.db')); run=store.create_run('fixture')
    orch=object.__new__(Orchestrator); orch.config=SimpleNamespace(policy=SimpleNamespace(sandbox='none'),agents={}); orch.store=store
    orch._attempt_event_cb=lambda *args: (lambda event: None)
    cli=make_cli(tmp_path,'{malformed'); adapter=ClaudeCodeAdapter(); adapter.which=lambda:str(cli)
    persisted=asyncio.run(orch._invoke(adapter,brief(tmp_path),run,'task_fixture','bad_attempt',asyncio.Event(),agent_name='claude'))
    summary=store.usage_summary(run)[0]; assert not persisted.ok and summary['input_tokens'] is None and summary['unknown_calls']==1

def test_missing_verdict_with_zero_exit_is_invalid(tmp_path: Path):
    result,_=invoke(tmp_path,envelope(usage={'input_tokens':2,'output_tokens':3}),tmp_path/'raw.jsonl')
    assert result.exit_code==0 and result.ok
    checked=validate_review_result(result); assert not checked.ok and checked.error_kind is ErrorKind.INVALID_OUTPUT

def test_invalid_verdict_schema_with_zero_exit_is_invalid(tmp_path: Path):
    result,_=invoke(tmp_path,envelope({'approve':'yes','unexpected':True}),tmp_path/'raw.jsonl')
    assert result.exit_code==0 and result.ok
    checked=validate_review_result(result); assert not checked.ok and checked.error_kind is ErrorKind.INVALID_OUTPUT

def test_failed_transcript_persistence_does_not_launch_cli(tmp_path: Path):
    marker=tmp_path/'started'; cli=make_cli(tmp_path,envelope({'approve':True}),marker)
    adapter=ClaudeCodeAdapter(); adapter.which=lambda:str(cli); b=brief(tmp_path); existing=tmp_path/'exists'; existing.write_text('keep')
    spec=replace(adapter.build_invocation(b),transcript_path=str(existing))
    result=asyncio.run(run_invocation(spec,adapter.make_parser(b),lambda event:None))
    assert not result.ok and result.transcript_status=='failed' and not marker.exists() and existing.read_text()=='keep'


def test_transcript_write_failure_retains_parsed_usage(tmp_path: Path, monkeypatch):
    import orkestra.adapters.runner as runner
    verdict = {"schema_version": 1, "approve": True, "findings": [], "required_changes": [], "severity": "none"}
    raw = envelope(verdict, json.dumps(verdict), {"input_tokens": 13, "output_tokens": 5})
    adapter = ClaudeCodeAdapter(model="fixture")
    cli = make_cli(tmp_path, raw)
    adapter.which = lambda: str(cli)
    task = brief(tmp_path)
    spec = replace(adapter.build_invocation(task), transcript_path=str(tmp_path / "transcript.jsonl"))
    original_open = runner.os.open
    original_write = runner.os.write
    transcript_fds = set()

    def capture_open(path, flags, mode=0o777):
        fd = original_open(path, flags, mode)
        if str(path) == spec.transcript_path:
            transcript_fds.add(fd)
        return fd

    def fail_transcript_write(fd, data):
        if fd in transcript_fds:
            raise OSError("fixture disk failure")
        return original_write(fd, data)

    monkeypatch.setattr(runner.os, "open", capture_open)
    monkeypatch.setattr(runner.os, "write", fail_transcript_write)
    result = asyncio.run(runner.run_invocation(spec, adapter.make_parser(task), lambda event: None))
    assert result.exit_code == 0 and not result.ok
    assert result.transcript_status == "failed"
    assert result.usage.input_tokens == 13 and result.usage.output_tokens == 5
