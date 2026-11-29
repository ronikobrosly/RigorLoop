"""Shell wrapper around the claude CLI: subprocess calls, JSON envelope
parsing, transport retries, cost accounting, and concurrency. All CLI flags
live in one function so flag drift is absorbed in one place."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from rigorloop.core.types import (
    AgentCallError,
    AgentTextRequest,
    CallFailed,
    CallTimeout,
    EnvelopeError,
    Err,
    Ok,
    Result,
)

AgentRunner = Callable[[AgentTextRequest], Result[str, AgentCallError]]

_STDERR_PREVIEW = 500
# Transport failures (rate limits, transient API errors) get two retries with
# growing pauses; timeouts are never retried (a retry would double the stall).
RETRY_BACKOFF_S = (5.0, 20.0)


@dataclass(frozen=True, slots=True)
class CallOutcome:
    """One CLI invocation: its result plus the spend the envelope reported
    (calls that fail after reaching the API still cost money)."""

    result: Result[str, AgentCallError]
    cost_usd: float


@dataclass(frozen=True, slots=True)
class RunnerHandle:
    run: AgentRunner
    calls_made: Callable[[], int]
    spend_usd: Callable[[], float]


def build_claude_args(request: AgentTextRequest, claude_cmd: str) -> list[str]:
    """The single place that knows the claude CLI's flags.

    Headless (`-p`), no tools, JSON envelope output, and a minimal context:
    the system prompt REPLACES the harness default, no session is written to
    disk, and no MCP servers are loaded. The prompt itself travels via stdin.
    `agents.extra_args` (e.g. `--bare` for API-key users) is appended last."""
    return [
        claude_cmd,
        "-p",
        "--tools",
        "",
        "--output-format",
        "json",
        "--model",
        request.model,
        "--system-prompt",
        request.system_prompt,
        "--no-session-persistence",
        "--strict-mcp-config",
        *request.extra_args,
    ]


def _envelope_cost(obj: dict[str, object]) -> float:
    cost = obj.get("total_cost_usd", 0.0)
    return float(cost) if isinstance(cost, int | float) and not isinstance(cost, bool) else 0.0


def parse_envelope(stdout: str) -> CallOutcome:
    try:
        obj = json.loads(stdout)
    except json.JSONDecodeError as exc:
        return CallOutcome(Err(EnvelopeError(f"non-JSON envelope: {exc}")), 0.0)
    if not isinstance(obj, dict):
        return CallOutcome(Err(EnvelopeError("envelope is not a JSON object")), 0.0)
    cost = _envelope_cost(obj)
    result = obj.get("result")
    if obj.get("is_error"):
        detail = result if isinstance(result, str) else "agent envelope flagged is_error"
        return CallOutcome(Err(CallFailed(detail)), cost)
    if not isinstance(result, str):
        return CallOutcome(Err(EnvelopeError("envelope has no string 'result' field")), cost)
    return CallOutcome(Ok(result), cost)


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
    """Kill the process and anything it spawned (it leads its own session)."""
    if os.name == "posix":
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
    else:  # pragma: no cover - CI runs POSIX only
        proc.kill()


def run_agent_once(request: AgentTextRequest, claude_cmd: str) -> CallOutcome:
    # An empty, throwaway working directory: the CLI never picks up the
    # project's CLAUDE.md / .claude settings, and nothing it writes lands in
    # the project.
    with tempfile.TemporaryDirectory(prefix="rigorloop-agent-") as cwd:
        try:
            proc = subprocess.Popen(
                build_claude_args(request, claude_cmd),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=cwd,
                start_new_session=True,
            )
        except OSError as exc:
            return CallOutcome(Err(CallFailed(f"could not launch {claude_cmd!r}: {exc}")), 0.0)
        try:
            out, err = proc.communicate(
                input=request.user_prompt.encode("utf-8"), timeout=request.timeout_s
            )
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            proc.communicate()
            return CallOutcome(Err(CallTimeout(request.timeout_s)), 0.0)
    stdout = out.decode("utf-8", errors="replace")
    stderr = err.decode("utf-8", errors="replace")
    if proc.returncode != 0:
        # A non-zero exit can still carry a JSON envelope (e.g. an API error);
        # keep its reported cost and its error text when present.
        envelope = parse_envelope(stdout)
        detail = f"exit {proc.returncode}: {stderr.strip()[:_STDERR_PREVIEW]}"
        match envelope.result:
            case Err(CallFailed(reason)):
                detail = f"exit {proc.returncode}: {reason[:_STDERR_PREVIEW]}"
            case Ok(_) | Err(_):
                pass
        return CallOutcome(Err(CallFailed(detail)), envelope.cost_usd)
    return parse_envelope(stdout)


def make_runner(
    claude_cmd: str,
    sleep: Callable[[float], None] = time.sleep,
    backoff_s: tuple[float, ...] = RETRY_BACKOFF_S,
) -> RunnerHandle:
    """A counting, cost-accumulating runner with backed-off transport
    retries. The counters are shared mutable shell state, guarded by a lock
    (effects live at the shell)."""
    lock = threading.Lock()
    totals = {"calls": 0, "spend": 0.0}

    def record(outcome: CallOutcome) -> None:
        with lock:
            totals["calls"] += 1
            totals["spend"] += outcome.cost_usd

    def run(request: AgentTextRequest) -> Result[str, AgentCallError]:
        outcome = run_agent_once(request, claude_cmd)
        record(outcome)
        for pause in backoff_s:
            match outcome.result:
                case Ok(_) | Err(CallTimeout()):
                    return outcome.result
                case Err(_):
                    sleep(pause)
                    outcome = run_agent_once(request, claude_cmd)
                    record(outcome)
        return outcome.result

    def calls_made() -> int:
        with lock:
            return int(totals["calls"])

    def spend_usd() -> float:
        with lock:
            return float(totals["spend"])

    return RunnerHandle(run, calls_made, spend_usd)


def run_concurrently[T, R](
    items: tuple[T, ...], fn: Callable[[T], R], max_workers: int
) -> tuple[R, ...]:
    """Order-preserving parallel map over a bounded thread pool."""
    if not items:
        return ()
    if max_workers <= 1 or len(items) == 1:
        return tuple(fn(item) for item in items)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return tuple(pool.map(fn, items))
