"""Shell I/O: the run directory, artifact persistence and reload for resume,
and isolated execution of candidate scripts and custom checks.

The JSON (de)serialization helpers here are pure data conversions; the
functions that touch the filesystem or subprocesses are the effects. Decoders
raise ValueError/KeyError/TypeError on malformed data; callers report the
artifact as corrupt."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from rigorloop.core.types import (
    NOTHING,
    BudgetExhausted,
    CandidateScore,
    ChampionArtifact,
    CheckOutcome,
    CheckPassRate,
    DevExample,
    Directive,
    Errored,
    Example,
    ExampleDigest,
    ExecutionFailed,
    ExecutionOk,
    ExecutionResult,
    Failed,
    FailureSample,
    GuidanceSolution,
    JsonValue,
    LeaderboardEntry,
    Nothing,
    Option,
    Passed,
    RunScriptRequest,
    RunState,
    ScriptSolution,
    SkillSolution,
    SolutionKind,
    Some,
    SpendCapReached,
    SplitManifest,
    SplitRatios,
    StopReason,
    StrategyLogEntry,
    StrategyRequestedStop,
    StrategyUnresponsive,
    TargetReached,
    ValCheckpoint,
    ValidatedCandidate,
    ValidationPlateau,
)

SCRIPT_TIMEOUT_S = 60.0
OUTPUT_CAP_BYTES = 262_144
_STDERR_PREVIEW = 300
_POLL_S = 0.02


# --------------------------------------------------------------------------
# Filesystem primitives
# --------------------------------------------------------------------------


def write_text(path: Path, text: str) -> None:
    """Atomic replace: a crash mid-write leaves the previous file intact, so
    state.json and friends are never half-written on resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json(path: Path, data: JsonValue) -> None:
    write_text(path, json.dumps(data, indent=2, sort_keys=True) + "\n")


def append_jsonl(path: Path, data: JsonValue) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(data, sort_keys=True) + "\n")


def read_json(path: Path) -> JsonValue:
    loaded: JsonValue = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def write_examples_jsonl(path: Path, examples: tuple[Example, ...]) -> None:
    write_text(
        path,
        "\n".join(json.dumps(example_to_json(e), sort_keys=True) for e in examples) + "\n",
    )


# --------------------------------------------------------------------------
# Run directory layout
# --------------------------------------------------------------------------


def run_dir(base: Path, run_id: str) -> Path:
    return base / "runs" / run_id


def loop_dir(run: Path, loop_index: int) -> Path:
    return run / "loops" / str(loop_index)


def candidate_dir(run: Path, loop_index: int, candidate_id: str) -> Path:
    return loop_dir(run, loop_index) / "candidates" / candidate_id


def solution_filename(kind: SolutionKind) -> str:
    match kind:
        case ScriptSolution():
            return "solution.py"
        case SkillSolution():
            return "SKILL.md"
        case GuidanceSolution():
            return "GUIDANCE.md"


# --------------------------------------------------------------------------
# Pure JSON conversions (kind, examples, scores, state)
# --------------------------------------------------------------------------


def kind_to_name(kind: SolutionKind) -> str:
    match kind:
        case ScriptSolution():
            return "script"
        case SkillSolution():
            return "skill"
        case GuidanceSolution():
            return "guidance"


def kind_from_name(name: str) -> SolutionKind:
    match name:
        case "script":
            return ScriptSolution()
        case "skill":
            return SkillSolution()
        case "guidance":
            return GuidanceSolution()
        case other:
            raise ValueError(f"unknown solution kind {other!r}")


def example_to_json(example: Example) -> dict[str, JsonValue]:
    return {
        "id": example.example_id,
        "input": example.input_text,
        "expected_output": example.expected_output,
    }


def example_from_json(data: dict[str, JsonValue]) -> Example:
    return Example(str(data["id"]), str(data["input"]), str(data["expected_output"]))


def manifest_to_json(manifest: SplitManifest) -> dict[str, JsonValue]:
    def digests(split: str) -> list[JsonValue]:
        entries: tuple[object, ...] = getattr(manifest, split)
        return [
            {"id": d.example_id, "hash": d.content_hash}  # type: ignore[attr-defined]
            for d in entries
        ]

    return {
        "seed": manifest.seed,
        "ratios": [manifest.ratios.dev, manifest.ratios.val, manifest.ratios.test],
        "dev": digests("dev"),
        "val": digests("val"),
        "test": digests("test"),
        "eval_model": manifest.eval_model,
        "cli_version": manifest.cli_version,
    }


def manifest_from_json(data: dict[str, JsonValue]) -> SplitManifest:
    def digests(split: str) -> tuple[ExampleDigest, ...]:
        raw = data[split]
        if not isinstance(raw, list):
            raise ValueError(f"manifest {split} is not a list")
        return tuple(
            ExampleDigest(str(d["id"]), str(d["hash"])) for d in raw if isinstance(d, dict)
        )

    ratios = data["ratios"]
    if not isinstance(ratios, list) or len(ratios) != 3:
        raise ValueError("manifest ratios must be a list of three numbers")
    return SplitManifest(
        seed=int(str(data["seed"])),
        ratios=SplitRatios(float(str(ratios[0])), float(str(ratios[1])), float(str(ratios[2]))),
        dev=digests("dev"),
        val=digests("val"),
        test=digests("test"),
        eval_model=str(data["eval_model"]),
        cli_version=str(data["cli_version"]),
    )


def score_to_json(score: CandidateScore) -> dict[str, JsonValue]:
    return {
        "n": score.n,
        "passes": score.passes,
        "pass_rate": score.pass_rate,
        "ci_low": score.ci_low,
        "ci_high": score.ci_high,
        "per_check": [
            {"check": c.check_name, "passes": c.passes, "n": c.n} for c in score.per_check
        ],
        "pass_vector": list(score.pass_vector),
        "eval_aborted": score.eval_aborted,
    }


def score_from_json(data: dict[str, JsonValue]) -> CandidateScore:
    per_check_raw = data["per_check"]
    per_check = (
        tuple(
            CheckPassRate(str(c["check"]), int(str(c["passes"])), int(str(c["n"])))
            for c in per_check_raw
            if isinstance(c, dict)
        )
        if isinstance(per_check_raw, list)
        else ()
    )
    vector_raw = data["pass_vector"]
    vector = tuple(bool(v) for v in vector_raw) if isinstance(vector_raw, list) else ()
    return CandidateScore(
        n=int(str(data["n"])),
        passes=int(str(data["passes"])),
        pass_rate=float(str(data["pass_rate"])),
        ci_low=float(str(data["ci_low"])),
        ci_high=float(str(data["ci_high"])),
        per_check=per_check,
        pass_vector=vector,
        eval_aborted=bool(data["eval_aborted"]),
    )


def entry_to_json(entry: LeaderboardEntry) -> dict[str, JsonValue]:
    return {
        "candidate_id": entry.candidate_id,
        "loop_index": entry.loop_index,
        "kind": kind_to_name(entry.kind),
        "content": entry.content,
        "score": score_to_json(entry.score),
        "based_on_champion": entry.based_on_champion,
    }


def _entry_from_json(data: dict[str, JsonValue]) -> LeaderboardEntry:
    score = data["score"]
    return LeaderboardEntry(
        candidate_id=str(data["candidate_id"]),
        loop_index=int(str(data["loop_index"])),
        kind=kind_from_name(str(data["kind"])),
        content=str(data["content"]),
        score=score_from_json(score if isinstance(score, dict) else {}),
        # Absent in state persisted before validation cohorts existed.
        based_on_champion=bool(data.get("based_on_champion", False)),
    )


def _directive_to_json(directive: Directive) -> dict[str, JsonValue]:
    base: JsonValue
    match directive.base:
        case Some(artifact):
            base = {
                "candidate_id": artifact.candidate_id,
                "kind": kind_to_name(artifact.kind),
                "content": artifact.content,
            }
        case Nothing():
            base = None
    return {
        "directive_id": directive.directive_id,
        "approach_summary": directive.approach_summary,
        "instructions": directive.instructions,
        "base": base,
    }


def _directive_from_json(data: dict[str, JsonValue]) -> Directive:
    raw_base = data["base"]
    base: Option[ChampionArtifact] = (
        Some(
            ChampionArtifact(
                str(raw_base["candidate_id"]),
                kind_from_name(str(raw_base["kind"])),
                str(raw_base["content"]),
            )
        )
        if isinstance(raw_base, dict)
        else NOTHING
    )
    return Directive(
        directive_id=str(data["directive_id"]),
        approach_summary=str(data["approach_summary"]),
        instructions=str(data["instructions"]),
        base=base,
    )


def log_entry_to_json(entry: StrategyLogEntry) -> dict[str, JsonValue]:
    val_summary: JsonValue
    match entry.val_summary:
        case Some(summary):
            val_summary = summary
        case Nothing():
            val_summary = None
    return {
        "loop_index": entry.loop_index,
        "observations": entry.observations,
        "hypotheses": entry.hypotheses,
        "directives": [_directive_to_json(d) for d in entry.directives],
        "dev_summary": entry.dev_summary,
        "val_summary": val_summary,
        "fallback": entry.fallback,
    }


def log_entry_from_json(data: dict[str, JsonValue]) -> StrategyLogEntry:
    raw_directives = data["directives"]
    directives = tuple(
        _directive_from_json(d)
        for d in (raw_directives if isinstance(raw_directives, list) else [])
        if isinstance(d, dict)
    )
    raw_val = data["val_summary"]
    return StrategyLogEntry(
        loop_index=int(str(data["loop_index"])),
        observations=str(data["observations"]),
        hypotheses=str(data["hypotheses"]),
        directives=directives,
        dev_summary=str(data["dev_summary"]),
        val_summary=Some(raw_val) if isinstance(raw_val, str) else NOTHING,
        fallback=bool(data["fallback"]),
    )


def failure_sample_to_json(sample: FailureSample) -> dict[str, JsonValue]:
    return {
        "example": example_to_json(sample.dev_example.example),
        "actual_output": sample.actual_output,
        "failed_checks": list(sample.failed_checks),
    }


def failure_sample_from_json(data: dict[str, JsonValue]) -> FailureSample:
    raw_example = data["example"]
    raw_checks = data["failed_checks"]
    return FailureSample(
        dev_example=DevExample(
            example_from_json(raw_example if isinstance(raw_example, dict) else {})
        ),
        actual_output=str(data["actual_output"]),
        failed_checks=(tuple(str(c) for c in raw_checks) if isinstance(raw_checks, list) else ()),
    )


def write_failure_samples(path: Path, samples: tuple[FailureSample, ...]) -> None:
    """Persist a candidate's dev failure samples keyed by its candidate dir,
    so champion diagnostics survive non-improving loops and resume."""
    write_json(path, [failure_sample_to_json(s) for s in samples])


def read_failure_samples(path: Path) -> tuple[FailureSample, ...]:
    """Missing or unreadable files read as no samples: diagnostics are
    best-effort and must never block a run or a resume."""
    if not path.is_file():
        return ()
    try:
        loaded = read_json(path)
    except (OSError, json.JSONDecodeError):
        return ()
    if not isinstance(loaded, list):
        return ()
    return tuple(failure_sample_from_json(d) for d in loaded if isinstance(d, dict))


def validated_to_json(validated: ValidatedCandidate) -> dict[str, JsonValue]:
    return {
        "candidate_id": validated.candidate_id,
        "kind": kind_to_name(validated.kind),
        "content": validated.content,
        "dev_score": score_to_json(validated.dev_score),
        "val_score": score_to_json(validated.val_score),
    }


def validated_from_json(data: dict[str, JsonValue]) -> ValidatedCandidate:
    dev_score = data["dev_score"]
    val_score = data["val_score"]
    return ValidatedCandidate(
        candidate_id=str(data["candidate_id"]),
        kind=kind_from_name(str(data["kind"])),
        content=str(data["content"]),
        dev_score=score_from_json(dev_score if isinstance(dev_score, dict) else {}),
        val_score=score_from_json(val_score if isinstance(val_score, dict) else {}),
    )


def _checkpoint_to_json(checkpoint: ValCheckpoint) -> dict[str, JsonValue]:
    return {
        "loop_index": checkpoint.loop_index,
        "candidate_id": checkpoint.candidate_id,
        "dev_pass_rate": checkpoint.dev_pass_rate,
        "val_pass_rate": checkpoint.val_pass_rate,
        "displaced_champion": checkpoint.displaced_champion,
    }


def _checkpoint_from_json(data: dict[str, JsonValue]) -> ValCheckpoint:
    return ValCheckpoint(
        loop_index=int(str(data["loop_index"])),
        candidate_id=str(data["candidate_id"]),
        dev_pass_rate=float(str(data["dev_pass_rate"])),
        val_pass_rate=float(str(data["val_pass_rate"])),
        displaced_champion=bool(data["displaced_champion"]),
    )


def state_to_json(state: RunState) -> dict[str, JsonValue]:
    val_champion: JsonValue
    match state.val_champion:
        case Some(champion):
            val_champion = validated_to_json(champion)
        case Nothing():
            val_champion = None
    last_peek: JsonValue
    match state.last_peek_loop:
        case Some(loop_index):
            last_peek = loop_index
        case Nothing():
            last_peek = None
    return {
        "loops_completed": state.loops_completed,
        "leaderboard": [entry_to_json(e) for e in state.leaderboard],
        "strategy_log": [log_entry_to_json(e) for e in state.strategy_log],
        "val_champion": val_champion,
        "checkpoints": [_checkpoint_to_json(c) for c in state.checkpoints],
        "peeks_used": state.peeks_used,
        "last_peek_loop": last_peek,
        "consecutive_fallbacks": state.consecutive_fallbacks,
        "agent_calls_made": state.agent_calls_made,
        "spend_usd": state.spend_usd,
    }


def state_from_json(data: dict[str, JsonValue]) -> RunState:
    raw_leaderboard = data["leaderboard"]
    raw_log = data["strategy_log"]
    raw_checkpoints = data["checkpoints"]
    raw_champion = data["val_champion"]
    raw_peek = data["last_peek_loop"]
    return RunState(
        loops_completed=int(str(data["loops_completed"])),
        leaderboard=tuple(
            _entry_from_json(e)
            for e in (raw_leaderboard if isinstance(raw_leaderboard, list) else [])
            if isinstance(e, dict)
        ),
        strategy_log=tuple(
            log_entry_from_json(e)
            for e in (raw_log if isinstance(raw_log, list) else [])
            if isinstance(e, dict)
        ),
        val_champion=(
            Some(validated_from_json(raw_champion)) if isinstance(raw_champion, dict) else NOTHING
        ),
        checkpoints=tuple(
            _checkpoint_from_json(c)
            for c in (raw_checkpoints if isinstance(raw_checkpoints, list) else [])
            if isinstance(c, dict)
        ),
        peeks_used=int(str(data["peeks_used"])),
        last_peek_loop=Some(int(raw_peek)) if isinstance(raw_peek, int) else NOTHING,
        consecutive_fallbacks=int(str(data["consecutive_fallbacks"])),
        # Absent in state persisted before cumulative accounting existed.
        agent_calls_made=int(str(data.get("agent_calls_made", 0))),
        spend_usd=float(str(data.get("spend_usd", 0.0))),
    )


def stop_reason_to_json(reason: StopReason) -> dict[str, JsonValue]:
    match reason:
        case BudgetExhausted(max_loops):
            return {"type": "budget_exhausted", "max_loops": max_loops}
        case ValidationPlateau(checkpoints):
            return {"type": "validation_plateau", "checkpoints": checkpoints}
        case TargetReached(pass_rate):
            return {"type": "target_reached", "pass_rate": pass_rate}
        case StrategyRequestedStop(why):
            return {"type": "strategy_requested_stop", "reason": why}
        case StrategyUnresponsive(fallbacks):
            return {"type": "strategy_unresponsive", "fallbacks": fallbacks}
        case SpendCapReached(cap_usd, spent_usd):
            return {"type": "spend_cap_reached", "cap_usd": cap_usd, "spent_usd": spent_usd}


def stop_reason_from_json(data: dict[str, JsonValue]) -> StopReason:
    match data.get("type"):
        case "budget_exhausted":
            return BudgetExhausted(int(str(data["max_loops"])))
        case "validation_plateau":
            return ValidationPlateau(int(str(data["checkpoints"])))
        case "target_reached":
            return TargetReached(float(str(data["pass_rate"])))
        case "strategy_requested_stop":
            return StrategyRequestedStop(str(data["reason"]))
        case "strategy_unresponsive":
            return StrategyUnresponsive(int(str(data["fallbacks"])))
        case "spend_cap_reached":
            return SpendCapReached(float(str(data["cap_usd"])), float(str(data["spent_usd"])))
        case other:
            raise ValueError(f"unknown stop reason type {other!r}")


# --------------------------------------------------------------------------
# Isolated execution of untrusted generated code.
# NOT a security boundary (see SECURITY.md). Mitigations: the script runs from
# a fresh empty temp directory (never next to the run's split files), with
# Python's isolated mode, a minimal environment, a hard timeout that kills the
# whole process group, and a byte cap on output enforced while it runs.
# --------------------------------------------------------------------------


def _minimal_env(home: Path) -> dict[str, str]:
    """Only what a stdlib script needs; nothing that names the project."""
    env = {
        "PATH": os.defpath,
        "HOME": str(home),
        "TMPDIR": str(home),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONIOENCODING": "utf-8",
    }
    if os.name == "nt":  # pragma: no cover - CI runs POSIX only
        env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
    return env


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
    if os.name == "posix":
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
    else:  # pragma: no cover - CI runs POSIX only
        proc.kill()
    proc.wait()


@dataclass(frozen=True, slots=True)
class _Bounded:
    returncode: int | None  # None: killed (timeout or output cap)
    stdout: bytes
    stderr: str
    timed_out: bool
    over_cap: bool


def _run_bounded(
    argv: list[str], stdin_bytes: bytes, cwd: Path, env: dict[str, str], timeout_s: float
) -> _Bounded:
    """Run with file-backed stdio (no pipe deadlocks, no unbounded buffering),
    polling so the output cap and the deadline are enforced while running.
    Raises OSError if the process cannot be launched."""
    io_dir = Path(tempfile.mkdtemp(prefix="rigorloop-io-"))
    try:
        (io_dir / "stdin").write_bytes(stdin_bytes)
        with (
            (io_dir / "stdin").open("rb") as stdin,
            (io_dir / "stdout").open("wb") as stdout,
            (io_dir / "stderr").open("wb") as stderr,
        ):
            proc = subprocess.Popen(
                argv,
                stdin=stdin,
                stdout=stdout,
                stderr=stderr,
                cwd=cwd,
                env=env,
                start_new_session=True,
            )
            deadline = time.monotonic() + timeout_s
            timed_out = over_cap = False
            while proc.poll() is None:
                if (io_dir / "stdout").stat().st_size > OUTPUT_CAP_BYTES:
                    over_cap = True
                elif time.monotonic() >= deadline:
                    timed_out = True
                if timed_out or over_cap:
                    _kill_group(proc)
                    break
                time.sleep(_POLL_S)
            else:
                # The script exited; reap anything it left running.
                _kill_group(proc)
        # Read at most one byte past the cap: a fast writer can overshoot the
        # file between polls, and that excess must never reach memory.
        with (io_dir / "stdout").open("rb") as handle:
            out = handle.read(OUTPUT_CAP_BYTES + 1)
        with (io_dir / "stderr").open("rb") as handle:
            err = handle.read(_STDERR_PREVIEW * 4)
        return _Bounded(
            returncode=None if (timed_out or over_cap) else proc.returncode,
            stdout=out,
            stderr=err.decode("utf-8", errors="replace"),
            timed_out=timed_out,
            over_cap=over_cap or len(out) > OUTPUT_CAP_BYTES,
        )
    finally:
        shutil.rmtree(io_dir, ignore_errors=True)


def run_script(request: RunScriptRequest) -> ExecutionResult:
    """Run one candidate script on one input, from a copy in a fresh temp dir."""
    with tempfile.TemporaryDirectory(prefix="rigorloop-exec-") as sandbox:
        sandbox_dir = Path(sandbox)
        script = sandbox_dir / "solution.py"
        try:
            shutil.copyfile(request.script_path, script)
            bounded = _run_bounded(
                [sys.executable, "-I", "-X", "utf8", str(script)],
                request.stdin_text.encode("utf-8"),
                sandbox_dir,
                _minimal_env(sandbox_dir),
                request.timeout_s,
            )
        except OSError as exc:
            return ExecutionFailed(f"could not run script: {exc}")
    if bounded.timed_out:
        return ExecutionFailed(f"timed out after {request.timeout_s}s")
    if bounded.over_cap:
        return ExecutionFailed(f"output exceeded {OUTPUT_CAP_BYTES} bytes")
    if bounded.returncode != 0:
        return ExecutionFailed(
            f"exit {bounded.returncode}: {bounded.stderr.strip()[:_STDERR_PREVIEW]}"
        )
    try:
        stdout = bounded.stdout.decode("utf-8")
    except UnicodeDecodeError as exc:
        return ExecutionFailed(f"output is not valid UTF-8 (byte {exc.start})")
    # Scripts conventionally end stdout with one newline; the expected outputs
    # are single-line JSONL strings, so exactly one trailing newline is shed.
    return ExecutionOk(stdout.removesuffix("\n"))


def run_custom_check(
    script_path: str,
    example: Example,
    actual_output: str,
    project_dir: Path,
    timeout_s: float = SCRIPT_TIMEOUT_S,
) -> CheckOutcome:
    """User-supplied checker: JSON on stdin, exit 0 = pass, exit 1 = fail
    (stderr as the reason), anything else = error. The path resolves against
    the project directory, which is also the working directory, so a check
    behaves the same whatever directory `rigorloop` was launched from."""
    resolved = project_dir / script_path
    if not resolved.is_file():
        return Errored(f"custom check script not found: {resolved}")
    payload = json.dumps(
        {
            "input": example.input_text,
            "expected_output": example.expected_output,
            "actual_output": actual_output,
        }
    )
    try:
        bounded = _run_bounded(
            [sys.executable, str(resolved)],
            payload.encode("utf-8"),
            project_dir,
            dict(os.environ),  # the user's own checker: trusted, full environment
            timeout_s,
        )
    except OSError as exc:
        return Errored(f"could not run custom check: {exc}")
    if bounded.timed_out:
        return Errored(f"custom check timed out after {timeout_s}s")
    match bounded.returncode:
        case 0:
            return Passed()
        case 1:
            return Failed(bounded.stderr.strip()[:_STDERR_PREVIEW] or "custom check failed")
        case code:
            return Errored(f"custom check exit {code}: {bounded.stderr.strip()[:_STDERR_PREVIEW]}")
