"""Shell integration: the claude subprocess wrapper against a stub executable
that mimics `claude -p --output-format json`."""

from __future__ import annotations

import json
import stat
import time
from pathlib import Path

import pytest

from rigorloop.core.types import (
    AgentTextRequest,
    CallFailed,
    CallTimeout,
    EnvelopeError,
    Err,
    Ok,
)
from rigorloop.shell import agent_calls

pytestmark = pytest.mark.integration


def make_stub(tmp_path: Path, body: str) -> str:
    """A tiny python-backed `claude` stand-in; `body` decides its behavior."""
    stub = tmp_path / "claude-stub"
    stub.write_text(f"#!/usr/bin/env python3\nimport json, os, sys, time\n{body}\n")
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    return str(stub)


def request(timeout_s: float = 10.0, extra_args: tuple[str, ...] = ()) -> AgentTextRequest:
    return AgentTextRequest("the prompt", "SYSTEM", "model-x", timeout_s, extra_args)


def no_sleep(_: float) -> None:
    return None


class TestBuildArgs:
    def test_headless_no_tools_json_minimal_context(self) -> None:
        args = agent_calls.build_claude_args(request(), "claude")
        assert args == [
            "claude",
            "-p",
            "--tools",
            "",
            "--output-format",
            "json",
            "--model",
            "model-x",
            "--system-prompt",
            "SYSTEM",
            "--no-session-persistence",
            "--strict-mcp-config",
        ]

    def test_extra_args_are_appended_last(self) -> None:
        args = agent_calls.build_claude_args(request(extra_args=("--bare",)), "claude")
        assert args[-1] == "--bare"
        assert "--append-system-prompt" not in args


class TestParseEnvelope:
    def test_success_with_cost(self) -> None:
        outcome = agent_calls.parse_envelope(json.dumps({"result": "hi", "total_cost_usd": 0.25}))
        assert outcome == agent_calls.CallOutcome(Ok("hi"), 0.25)

    def test_is_error_flag_still_reports_cost(self) -> None:
        outcome = agent_calls.parse_envelope(
            json.dumps({"is_error": True, "result": "boom", "total_cost_usd": 0.1})
        )
        assert outcome == agent_calls.CallOutcome(Err(CallFailed("boom")), 0.1)

    def test_garbage(self) -> None:
        parsed = agent_calls.parse_envelope("not json")
        assert isinstance(parsed.result, Err)
        assert isinstance(parsed.result.error, EnvelopeError)
        assert isinstance(agent_calls.parse_envelope('["a"]').result, Err)
        assert isinstance(agent_calls.parse_envelope('{"other": 1}').result, Err)

    def test_non_numeric_cost_is_ignored(self) -> None:
        outcome = agent_calls.parse_envelope(json.dumps({"result": "x", "total_cost_usd": True}))
        assert outcome.cost_usd == 0.0


class TestRunAgentOnce:
    def test_success_echoes_prompt(self, tmp_path: Path) -> None:
        stub = make_stub(tmp_path, "print(json.dumps({'result': 'echo: ' + sys.stdin.read()}))")
        assert agent_calls.run_agent_once(request(), stub).result == Ok("echo: the prompt")

    def test_runs_in_an_empty_temp_dir(self, tmp_path: Path) -> None:
        stub = make_stub(
            tmp_path, "print(json.dumps({'result': os.getcwd() + '|' + str(os.listdir())}))"
        )
        outcome = agent_calls.run_agent_once(request(), stub)
        assert isinstance(outcome.result, Ok)
        cwd, listing = outcome.result.value.split("|")
        assert listing == "[]"
        assert Path(cwd).resolve() != Path.cwd().resolve()
        assert not Path(cwd).exists()  # cleaned up afterwards

    def test_nonzero_exit(self, tmp_path: Path) -> None:
        stub = make_stub(tmp_path, "sys.stderr.write('kaput'); sys.exit(3)")
        outcome = agent_calls.run_agent_once(request(), stub)
        assert isinstance(outcome.result, Err)
        assert isinstance(outcome.result.error, CallFailed)
        assert "kaput" in outcome.result.error.detail

    def test_nonzero_exit_with_error_envelope_keeps_cost_and_reason(self, tmp_path: Path) -> None:
        stub = make_stub(
            tmp_path,
            "print(json.dumps({'is_error': True, 'result': 'rate limited', "
            "'total_cost_usd': 0.5})); sys.exit(1)",
        )
        outcome = agent_calls.run_agent_once(request(), stub)
        assert outcome.cost_usd == 0.5
        assert outcome.result == Err(CallFailed("exit 1: rate limited"))

    def test_invalid_utf8_output_does_not_crash(self, tmp_path: Path) -> None:
        stub = make_stub(tmp_path, "sys.stdout.buffer.write(b'\\xff\\xfe not json')")
        outcome = agent_calls.run_agent_once(request(), stub)
        assert isinstance(outcome.result, Err)
        assert isinstance(outcome.result.error, EnvelopeError)

    def test_timeout(self, tmp_path: Path) -> None:
        stub = make_stub(tmp_path, "time.sleep(5)")
        assert agent_calls.run_agent_once(request(timeout_s=0.3), stub).result == Err(
            CallTimeout(0.3)
        )

    def test_timeout_kills_grandchildren(self, tmp_path: Path) -> None:
        marker = tmp_path / "grandchild-survived"
        child = f"import time; time.sleep(1.5); open({str(marker)!r}, 'w').close()"
        stub = make_stub(
            tmp_path,
            f"import subprocess\nsubprocess.Popen([sys.executable, '-c', {child!r}])\n"
            "time.sleep(5)",
        )
        started = time.monotonic()
        outcome = agent_calls.run_agent_once(request(timeout_s=0.3), stub)
        assert outcome.result == Err(CallTimeout(0.3))
        assert time.monotonic() - started < 3
        time.sleep(2.0)
        assert not marker.exists()

    def test_missing_executable(self) -> None:
        outcome = agent_calls.run_agent_once(request(), "/nonexistent/claude")
        assert isinstance(outcome.result, Err)
        assert isinstance(outcome.result.error, CallFailed)


class TestMakeRunner:
    def test_counts_calls_spend_and_retries_with_backoff(self, tmp_path: Path) -> None:
        # Fails on the first invocation, succeeds after (state via a marker file).
        marker = tmp_path / "called-once"
        stub = make_stub(
            tmp_path,
            f"m = {str(marker)!r}\n"
            "if not os.path.exists(m):\n"
            "    open(m, 'w').close(); sys.exit(1)\n"
            "print(json.dumps({'result': 'recovered', 'total_cost_usd': 0.2}))",
        )
        pauses: list[float] = []
        handle = agent_calls.make_runner(stub, sleep=pauses.append, backoff_s=(1.5, 9.0))
        assert handle.run(request()) == Ok("recovered")
        assert handle.calls_made() == 2
        assert handle.spend_usd() == pytest.approx(0.2)
        assert pauses == [1.5]

    def test_persistent_failure_exhausts_retries(self, tmp_path: Path) -> None:
        stub = make_stub(tmp_path, "sys.exit(2)")
        pauses: list[float] = []
        handle = agent_calls.make_runner(stub, sleep=pauses.append, backoff_s=(1.0, 2.0))
        result = handle.run(request())
        assert isinstance(result, Err)
        assert handle.calls_made() == 3
        assert pauses == [1.0, 2.0]

    def test_timeouts_are_not_retried(self, tmp_path: Path) -> None:
        stub = make_stub(tmp_path, "time.sleep(5)")
        handle = agent_calls.make_runner(stub, sleep=no_sleep)
        assert handle.run(request(timeout_s=0.3)) == Err(CallTimeout(0.3))
        assert handle.calls_made() == 1

    def test_success_costs_one_call(self, tmp_path: Path) -> None:
        stub = make_stub(tmp_path, "print(json.dumps({'result': 'ok'}))")
        handle = agent_calls.make_runner(stub, sleep=no_sleep)
        assert handle.run(request()) == Ok("ok")
        assert handle.calls_made() == 1
        assert handle.spend_usd() == 0.0


class TestRunConcurrently:
    def test_preserves_order(self, tmp_path: Path) -> None:
        stub = make_stub(tmp_path, "print(json.dumps({'result': sys.stdin.read().upper()}))")
        handle = agent_calls.make_runner(stub, sleep=no_sleep)
        requests = tuple(AgentTextRequest(f"req {i}", "S", "m", 10.0) for i in range(5))
        results = agent_calls.run_concurrently(requests, handle.run, max_workers=3)
        assert [r.value for r in results if isinstance(r, Ok)] == [f"REQ {i}" for i in range(5)]

    def test_sequential_fallback_and_empty(self) -> None:
        assert agent_calls.run_concurrently((1, 2, 3), lambda x: x * 2, max_workers=1) == (2, 4, 6)
        assert agent_calls.run_concurrently((), lambda x: x, 4) == ()
