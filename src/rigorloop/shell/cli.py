"""argparse entry point and the orchestration loop.

The loop is a dumb driver: at each step it hands current state to a core
function and performs the decision it gets back. The core sequences nothing."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from rigorloop import __version__
from rigorloop.core import (
    config_calcs,
    dataset_calcs,
    prompt_calcs,
    report_calcs,
    scoring_calcs,
    strategy_calcs,
)
from rigorloop.core.types import (
    NOTHING,
    AgentCallError,
    AgentConfig,
    AgentContextPrompt,
    AgentTextRequest,
    BadRatios,
    Candidate,
    CandidateScore,
    Check,
    CheckOutcome,
    ConfigParseError,
    ContinueDecision,
    CustomPython,
    DuplicateWarning,
    Err,
    EvalPrompt,
    ExactMatch,
    Example,
    ExampleParseError,
    ExampleResult,
    ExecutionFailed,
    ExecutionOk,
    ExecutionResult,
    FailureSample,
    GuidanceSolution,
    InvalidJsonLine,
    InvalidValue,
    JsonEquality,
    JudgeVerdict,
    LeaderboardEntry,
    LlmJudge,
    MissingField,
    MissingKey,
    NamedOutcome,
    NormalizedMatch,
    NotAnObject,
    Nothing,
    NumericTolerance,
    Ok,
    Option,
    RegexMatch,
    Result,
    ResumeBlocked,
    ResumeFinding,
    ResumeNotice,
    RunConfig,
    RunScriptRequest,
    RunState,
    ScriptSolution,
    SkillSolution,
    Some,
    Split,
    SplitManifest,
    StopReason,
    StopRequested,
    StrategyDecision,
    StrategyLogEntry,
    StrategyRequestedStop,
    TomlSyntax,
    TooFewExamples,
    UnknownKey,
    ValCheckpoint,
    ValidatedCandidate,
)
from rigorloop.shell import agent_calls, io_actions

_EXIT_OK = 0
_EXIT_ERROR = 1
_EXIT_NO_RESULT = 2


@dataclass(frozen=True, slots=True)
class ShellDeps:
    """Injected effects: tests swap in fakes, main() wires the real ones."""

    agent_runner: agent_calls.AgentRunner
    calls_made: Callable[[], int]  # this process only; RunState holds the total
    spend_usd: Callable[[], float]  # this process only; RunState holds the total
    script_runner: Callable[[RunScriptRequest], ExecutionResult]
    custom_check_runner: Callable[[str, Example, str, Path], CheckOutcome]
    make_run_id: Callable[[], str]
    cli_version: Callable[[], Result[str, str]]  # Err: the CLI cannot be launched
    echo: Callable[[str], None]


# --------------------------------------------------------------------------
# Channel conversion: prompts → transport requests
# --------------------------------------------------------------------------


def _request_from_context(prompt: AgentContextPrompt, agents: AgentConfig) -> AgentTextRequest:
    return AgentTextRequest(
        prompt.text,
        prompt_calcs.agent_system_prompt(prompt.role),
        agents.model,
        agents.timeout_s,
        agents.extra_args,
    )


def _request_from_eval(prompt: EvalPrompt, agents: AgentConfig) -> AgentTextRequest:
    return AgentTextRequest(
        prompt.user_prompt, prompt.system_prompt, agents.model, agents.timeout_s, agents.extra_args
    )


# --------------------------------------------------------------------------
# Candidate evaluation (the evaluation prompt channel)
# --------------------------------------------------------------------------


def _judge_outcome(
    check: LlmJudge, example: Example, actual: str, config: RunConfig, deps: ShellDeps
) -> CheckOutcome:
    prompt = prompt_calcs.build_judge_prompt(check.rubric, example, actual)

    def one_verdict(_: int) -> Result[JudgeVerdict, str]:
        reply = deps.agent_runner(_request_from_eval(prompt, config.agents))
        match reply:
            case Err(error):
                return Err(str(error))
            case Ok(text):
                parsed = strategy_calcs.parse_judge_reply(text)
                match parsed:
                    case Ok(verdict):
                        return Ok(verdict)
                    case Err(malformed):
                        retry = deps.agent_runner(
                            _request_from_eval(
                                prompt_calcs.reformat_eval_prompt(prompt, malformed.detail),
                                config.agents,
                            )
                        )
                        match retry:
                            case Ok(retry_text):
                                reparsed = strategy_calcs.parse_judge_reply(retry_text)
                                match reparsed:
                                    case Ok(verdict):
                                        return Ok(verdict)
                                    case Err(again):
                                        return Err(again.detail)
                            case Err(error):
                                return Err(str(error))

    votes = tuple(one_verdict(i) for i in range(check.n_samples))
    verdicts = tuple(v.value for v in votes if isinstance(v, Ok))
    errors = sum(1 for v in votes if isinstance(v, Err))
    return scoring_calcs.judge_outcome(check, verdicts, errors)


def _produce_output(
    candidate: Candidate,
    example: Example,
    script_path: Option[Path],
    config: RunConfig,
    deps: ShellDeps,
) -> ExecutionResult:
    match candidate.kind:
        case ScriptSolution():
            match script_path:
                case Some(path):
                    return deps.script_runner(
                        RunScriptRequest(str(path), example.input_text, io_actions.SCRIPT_TIMEOUT_S)
                    )
                case Nothing():
                    return ExecutionFailed("script was never materialized (internal error)")
        case SkillSolution() | GuidanceSolution():
            prompt = prompt_calcs.build_solution_eval_prompt(candidate.content, example)
            reply = deps.agent_runner(_request_from_eval(prompt, config.agents))
            match reply:
                case Ok(text):
                    return ExecutionOk(text.strip())
                case Err(error):
                    return ExecutionFailed(str(error))


def _check_outcomes(
    checks: tuple[tuple[str, Check], ...],
    example: Example,
    actual: str,
    config: RunConfig,
    deps: ShellDeps,
    project_dir: Path,
) -> tuple[NamedOutcome, ...]:
    def outcome(name: str, check: Check) -> NamedOutcome:
        match check:
            case LlmJudge():
                return NamedOutcome(name, _judge_outcome(check, example, actual, config, deps))
            case CustomPython(script_path):
                return NamedOutcome(
                    name, deps.custom_check_runner(script_path, example, actual, project_dir)
                )
            case (
                ExactMatch()
                | NormalizedMatch()
                | JsonEquality()
                | RegexMatch()
                | NumericTolerance()
            ):
                return NamedOutcome(
                    name,
                    scoring_calcs.evaluate_deterministic_check(
                        check, example.expected_output, actual
                    ),
                )

    return tuple(outcome(name, check) for name, check in checks)


def _evaluate_candidate(
    candidate: Candidate,
    examples: tuple[Example, ...],
    project: LoadedProject,
    deps: ShellDeps,
    work_dir: Path,
) -> tuple[tuple[ExampleResult, ...], bool]:
    """Evaluate one candidate on every example (sorted by id), short-circuiting
    after max_consecutive_eval_failures consecutive execution failures.

    Examples run in parallel chunks of loop.eval_concurrency; the core decides
    where the one-at-a-time protocol would have stopped, so the results and
    the abort point are identical to a sequential evaluation."""
    config = project.config
    checks = scoring_calcs.named_checks(config.checks)
    check_names = tuple(name for name, _ in checks)
    ordered = tuple(sorted(examples, key=lambda e: e.example_id))

    script_path: Option[Path] = NOTHING
    if isinstance(candidate.kind, ScriptSolution):
        path = work_dir / io_actions.solution_filename(candidate.kind)
        io_actions.write_text(path, candidate.content)
        script_path = Some(path)

    def evaluate(example: Example) -> ExampleResult:
        execution = _produce_output(candidate, example, script_path, config, deps)
        match execution:
            case ExecutionFailed(detail):
                outcomes = scoring_calcs.execution_failure_outcomes(check_names, detail)
            case ExecutionOk(actual):
                outcomes = _check_outcomes(
                    checks, example, actual, config, deps, project.project_dir
                )
        return ExampleResult(example.example_id, execution, outcomes)

    chunk = config.loop.eval_concurrency
    # Local accumulation: this is the shell's evaluation drive loop.
    results: tuple[ExampleResult, ...] = ()
    for start in range(0, len(ordered), chunk):
        batch = agent_calls.run_concurrently(ordered[start : start + chunk], evaluate, chunk)
        results = (*results, *batch)
        failures = tuple(isinstance(r.execution, ExecutionFailed) for r in results)
        match scoring_calcs.streak_cutoff(failures, config.loop.max_consecutive_eval_failures):
            case Some(cutoff):
                return results[:cutoff], cutoff < len(ordered)
            case Nothing():
                pass
    return results, False


def _score(
    results: tuple[ExampleResult, ...],
    examples: tuple[Example, ...],
    checks: tuple[Check, ...],
    aborted: bool,
) -> CandidateScore:
    order = tuple(sorted(e.example_id for e in examples))
    names = tuple(name for name, _ in scoring_calcs.named_checks(checks))
    return scoring_calcs.score_candidate(results, order, names, aborted)


# --------------------------------------------------------------------------
# Loading a project (config + task + examples)
# --------------------------------------------------------------------------


def _format_config_error(error: ConfigParseError) -> str:
    match error:
        case TomlSyntax(detail):
            return f"rigorloop.toml is not valid TOML: {detail}"
        case MissingKey(key):
            return f"rigorloop.toml is missing required key: {key}"
        case InvalidValue(key, detail):
            return f"rigorloop.toml has an invalid value for {key}: {detail}"
        case UnknownKey(key, suggestion):
            hint = f" (did you mean {suggestion.value!r}?)" if isinstance(suggestion, Some) else ""
            return f"rigorloop.toml has an unknown key {key!r}{hint}"


def _format_example_error(error: ExampleParseError) -> str:
    match error:
        case InvalidJsonLine(line, detail):
            return f"examples file line {line} is not valid JSON: {detail}"
        case NotAnObject(line):
            return f"examples file line {line} is not a JSON object"
        case MissingField(line, field):
            return f"examples file line {line} is missing the {field!r} field"


@dataclass(frozen=True, slots=True)
class LoadedProject:
    config: RunConfig
    config_text: str
    task_description: str
    examples: tuple[Example, ...]
    duplicates: tuple[DuplicateWarning, ...]
    project_dir: Path


def _load_project(
    project_dir: Path, config_file: str, echo: Callable[[str], None]
) -> LoadedProject | None:
    config_path = project_dir / config_file
    if not config_path.is_file():
        echo(f"error: {config_path} not found (run `rigorloop init` to scaffold a project)")
        return None
    config_text = config_path.read_text(encoding="utf-8")
    parsed = config_calcs.parse_config(config_text)
    match parsed:
        case Err(config_error):
            echo(f"error: {_format_config_error(config_error)}")
            return None
        case Ok(config):
            pass
    task_path = project_dir / config.task.description_file
    if not task_path.is_file():
        echo(f"error: task description file {task_path} not found")
        return None
    missing_checks = [
        c.script_path
        for c in config.checks
        if isinstance(c, CustomPython) and not (project_dir / c.script_path).is_file()
    ]
    if missing_checks:
        echo(
            "error: custom_python check script(s) not found relative to the project "
            f"directory {project_dir}: {', '.join(missing_checks)}"
        )
        return None
    examples_path = project_dir / config.task.examples_file
    if not examples_path.is_file():
        echo(f"error: examples file {examples_path} not found")
        return None
    examples_result = dataset_calcs.parse_examples(examples_path.read_text(encoding="utf-8"))
    match examples_result:
        case Err(example_error):
            echo(f"error: {_format_example_error(example_error)}")
            return None
        case Ok(raw_examples):
            pass
    unique, duplicates = dataset_calcs.dedupe_examples(raw_examples)
    return LoadedProject(
        config=config,
        config_text=config_text,
        task_description=task_path.read_text(encoding="utf-8"),
        examples=unique,
        duplicates=duplicates,
        project_dir=project_dir,
    )


def _split_or_report(project: LoadedProject, echo: Callable[[str], None]) -> Split | None:
    result = dataset_calcs.split_examples(
        project.examples, project.config.split.ratios, project.config.split.seed
    )
    match result:
        case Ok(split):
            return split
        case Err(error):
            match error:
                case TooFewExamples(n_total, minimum):
                    echo(f"error: {n_total} unique examples is too few (minimum {minimum})")
                case BadRatios(detail):
                    echo(f"error: bad split ratios: {detail}")
            return None


# --------------------------------------------------------------------------
# The strategy turn
# --------------------------------------------------------------------------


def _strategy_decision(
    context_prompt: AgentContextPrompt,
    config: RunConfig,
    deps: ShellDeps,
) -> tuple[Option[StrategyDecision], str]:
    """Returns (decision, raw_reply_text); Nothing means both the reply and the
    one sanctioned reformat retry were unusable and the fallback applies."""
    reply = deps.agent_runner(_request_from_context(context_prompt, config.agents))
    match reply:
        case Ok(text):
            parsed = strategy_calcs.parse_strategy_reply(text)
            match parsed:
                case Ok(decision):
                    return Some(decision), text
                case Err(malformed):
                    retry_prompt = prompt_calcs.reformat_context_prompt(
                        context_prompt, malformed.detail
                    )
                    retry = deps.agent_runner(_request_from_context(retry_prompt, config.agents))
                    match retry:
                        case Ok(retry_text):
                            reparsed = strategy_calcs.parse_strategy_reply(retry_text)
                            match reparsed:
                                case Ok(decision):
                                    return Some(decision), retry_text
                                case Err(_):
                                    return NOTHING, retry_text
                        case Err(error):
                            return NOTHING, f"(transport error: {error})"
        case Err(error):
            return NOTHING, f"(transport error: {error})"


def _executor_solution(
    reply: Result[str, AgentCallError],
    prompt: AgentContextPrompt,
    config: RunConfig,
    deps: ShellDeps,
) -> Result[str, str]:
    """An executor's solution text, after at most one reformat retry; Err
    carries why the candidate is unusable."""
    match reply:
        case Err(transport_error):
            return Err(str(transport_error))
        case Ok(text):
            pass
    match strategy_calcs.parse_executor_reply(text):
        case Ok(solution):
            return Ok(solution)
        case Err(malformed):
            retry_prompt = prompt_calcs.reformat_context_prompt(prompt, malformed.detail)
    match deps.agent_runner(_request_from_context(retry_prompt, config.agents)):
        case Err(retry_error):
            return Err(str(retry_error))
        case Ok(retry_text):
            pass
    match strategy_calcs.parse_executor_reply(retry_text):
        case Ok(solution):
            return Ok(solution)
        case Err(again):
            return Err(str(again))


# --------------------------------------------------------------------------
# The run protocol
# --------------------------------------------------------------------------


def _champion_failure_samples(run_path: Path, state: RunState) -> tuple[FailureSample, ...]:
    """Reload the search base's persisted dev failure samples, so the strategy
    agent keeps concrete counterexamples for the artifact it is refining even
    across non-improving loops and resume."""
    match strategy_calcs.search_base(state):
        case Some(entry):
            path = (
                io_actions.candidate_dir(run_path, entry.loop_index, entry.candidate_id)
                / "failure_samples.json"
            )
            return io_actions.read_failure_samples(path)
        case Nothing():
            return ()


def execute_run(
    project: LoadedProject,
    project_dir: Path,
    deps: ShellDeps,
    resume_run_id: Option[str],
) -> int:
    config = project.config
    split = _split_or_report(project, deps.echo)
    if split is None:
        return _EXIT_ERROR

    for warning in dataset_calcs.power_warnings(split):
        deps.echo(f"power warning: {warning.message}")
    for duplicate in project.duplicates:
        deps.echo(
            f"duplicate inputs collapsed: {duplicate.input_preview!r} "
            f"appears {duplicate.occurrences} times"
        )

    for rule_warning in strategy_calcs.decision_rule_warnings(len(split.val), config):
        deps.echo(f"decision-rule warning: {rule_warning.message}")

    match deps.cli_version():
        case Err(launch_error):
            deps.echo(f"error: {launch_error}")
            return _EXIT_ERROR
        case Ok(cli_version):
            pass
    manifest = dataset_calcs.build_manifest(
        split, config.split.ratios, config.split.seed, config.agents.model, cli_version
    )
    task_hash = dataset_calcs.text_hash(project.task_description)

    committed_stop: Option[StopReason] = NOTHING
    match resume_run_id:
        case Some(existing_id):
            run_id = existing_id
            run_path = io_actions.run_dir(project_dir, run_id)
            state_path = run_path / "state.json"
            manifest_path = run_path / "manifest.json"
            if not state_path.is_file() or not manifest_path.is_file():
                deps.echo(f"error: run {run_id} has no resumable state under {run_path}")
                return _EXIT_ERROR
            if (run_path / "final" / "report.md").is_file():
                deps.echo(f"error: run {run_id} is already finalized")
                return _EXIT_ERROR
            loaded = _load_resumable(run_path, manifest, project, task_hash)
            if loaded is None:
                deps.echo(
                    f"error: run {run_id} has corrupt state.json, manifest.json or winner.json"
                )
                return _EXIT_ERROR
            state, findings, committed_stop, versions_seen = loaded
            blocked = [f.detail for f in findings if isinstance(f, ResumeBlocked)]
            for finding in findings:
                match finding:
                    case ResumeNotice(detail):
                        deps.echo(f"note: {detail}")
                    case ResumeBlocked(detail):
                        deps.echo(f"error: {detail}")
            if blocked:
                deps.echo(
                    "error: refusing to resume: scores from before and after the resume "
                    "would not be comparable. Start a new run instead."
                )
                return _EXIT_ERROR
            if cli_version not in versions_seen:
                _record_cli_version(manifest_path, (*versions_seen, cli_version))
            deps.echo(f"resuming run {run_id} at loop {state.loops_completed + 1}")
        case Nothing():
            run_id = deps.make_run_id()
            run_path = io_actions.run_dir(project_dir, run_id)
            if run_path.exists():
                deps.echo(f"error: run directory {run_path} already exists")
                return _EXIT_ERROR
            io_actions.write_json(
                run_path / "manifest.json",
                {
                    "manifest": io_actions.manifest_to_json(manifest),
                    "config_snapshot": project.config_text,
                    "task_hash": task_hash,
                    "cli_versions_seen": [cli_version],
                },
            )
            for name, examples in (
                ("dev", tuple(d.example for d in split.dev)),
                ("val", tuple(v.example for v in split.val)),
                ("test", tuple(t.example for t in split.test)),
            ):
                io_actions.write_examples_jsonl(run_path / "splits" / f"{name}.jsonl", examples)
            state = strategy_calcs.initial_state()
            deps.echo(
                f"run {run_id}: dev {len(split.dev)} / val {len(split.val)} / "
                f"test {len(split.test)} examples"
            )

    # Agent calls and spend are cumulative across resumes: the injected
    # counters restart with each process, the persisted state does not.
    base_calls, base_spend = state.agent_calls_made, state.spend_usd

    def account(current: RunState) -> RunState:
        return replace(
            current,
            agent_calls_made=base_calls + deps.calls_made(),
            spend_usd=base_spend + deps.spend_usd(),
        )

    match committed_stop:
        case Some(stop_after_commit):
            # A winner was committed before a crash: never re-select, go
            # straight to (or back into) the one-shot test evaluation.
            return _finalize(
                project, split, run_path, run_id, state, stop_after_commit, deps, account
            )
        case Nothing():
            pass

    dev_examples = tuple(d.example for d in split.dev)
    val_examples = tuple(v.example for v in split.val)
    check_pairs = scoring_calcs.named_checks(config.checks)
    check_names = tuple(name for name, _ in check_pairs)

    stop_reason: StopReason | None = None
    while stop_reason is None:
        state = account(state)
        pre_stop = strategy_calcs.stopping_decision(state, config)
        match pre_stop:
            case Some(reason):
                stop_reason = reason
                continue
            case Nothing():
                pass

        loop_index = state.loops_completed + 1
        loop_path = io_actions.loop_dir(run_path, loop_index)
        deps.echo(f"loop {loop_index}: strategy turn")

        context = strategy_calcs.assemble_strategy_context(
            project.task_description,
            config,
            state,
            _champion_failure_samples(run_path, state),
            check_names,
        )
        strategy_prompt = prompt_calcs.build_strategy_prompt(context)
        io_actions.write_text(loop_path / "strategy_prompt.md", strategy_prompt.text)
        maybe_decision, raw_reply = _strategy_decision(strategy_prompt, config, deps)
        io_actions.write_text(loop_path / "strategy_reply.md", raw_reply)
        match maybe_decision:
            case Some(parsed_decision):
                decision: StrategyDecision = parsed_decision
                fallback_used = False
            case Nothing():
                base_now = strategy_calcs.search_base(state)
                decision = strategy_calcs.fallback_decision(isinstance(base_now, Some))
                fallback_used = True
                deps.echo(f"loop {loop_index}: strategy reply malformed; using fallback directive")

        consecutive_fallbacks = state.consecutive_fallbacks + 1 if fallback_used else 0
        if consecutive_fallbacks >= strategy_calcs.MAX_FALLBACKS:
            state = replace(
                state,
                loops_completed=loop_index,
                consecutive_fallbacks=consecutive_fallbacks,
            )
            io_actions.write_json(run_path / "state.json", io_actions.state_to_json(account(state)))
            continue

        match decision:
            case StopRequested(reason_text):
                stop_reason = StrategyRequestedStop(reason_text)
                stop_entry = StrategyLogEntry(
                    loop_index=loop_index,
                    observations="",
                    hypotheses="",
                    directives=(),
                    dev_summary="(strategy requested stop before executing)",
                    val_summary=NOTHING,
                    fallback=False,
                )
                state = replace(
                    state,
                    strategy_log=(*state.strategy_log, stop_entry),
                    consecutive_fallbacks=0,
                )
                io_actions.append_jsonl(
                    run_path / "strategy_log.jsonl", io_actions.log_entry_to_json(stop_entry)
                )
                io_actions.write_json(
                    run_path / "state.json", io_actions.state_to_json(account(state))
                )
                continue
            case ContinueDecision():
                pass

        # Significance for validation triggers is still judged against the raw
        # dev leader; the artifact executors refine is the search base (the
        # validation champion once one exists).
        previous_best = strategy_calcs.dev_best(state.leaderboard)
        base = strategy_calcs.search_base(state)
        champion = (
            Some(strategy_calcs.champion_artifact(base.value))
            if isinstance(base, Some)
            else NOTHING
        )
        directives = strategy_calcs.build_directives(
            decision.directive_specs, champion, loop_index, config.loop.executors_per_loop
        )
        dev_sample = strategy_calcs.sample_dev_subset(
            split.dev, config.loop.dev_examples_in_prompt, config.split.seed, loop_index
        )

        deps.echo(f"loop {loop_index}: running {len(directives)} executor(s)")
        executor_prompts = tuple(
            prompt_calcs.build_executor_prompt(
                project.task_description, config.task.solution_kind, d, config.checks, dev_sample
            )
            for d in directives
        )
        replies = agent_calls.run_concurrently(
            tuple(_request_from_context(p, config.agents) for p in executor_prompts),
            deps.agent_runner,
            config.loop.executors_per_loop,
        )

        candidates: list[Candidate] = []
        n_malformed = 0
        for directive, ex_prompt, reply in zip(directives, executor_prompts, replies, strict=True):
            candidate_id = f"cand-{directive.directive_id}"
            content = _executor_solution(reply, ex_prompt, config, deps)
            match content:
                case Ok(solution_text):
                    candidates.append(
                        Candidate(
                            candidate_id=candidate_id,
                            loop_index=loop_index,
                            kind=config.task.solution_kind,
                            content=solution_text,
                            directive_id=directive.directive_id,
                        )
                    )
                case Err(failure):
                    n_malformed += 1
                    io_actions.write_text(
                        io_actions.candidate_dir(run_path, loop_index, candidate_id)
                        / "malformed.txt",
                        str(failure),
                    )

        new_entries: list[LeaderboardEntry] = []
        for candidate in candidates:
            deps.echo(f"loop {loop_index}: evaluating {candidate.candidate_id} on dev")
            cand_path = io_actions.candidate_dir(run_path, loop_index, candidate.candidate_id)
            results, aborted = _evaluate_candidate(
                candidate, dev_examples, project, deps, cand_path
            )
            score = _score(results, dev_examples, config.checks, aborted)
            io_actions.write_text(
                cand_path / io_actions.solution_filename(candidate.kind), candidate.content
            )
            io_actions.write_json(cand_path / "scores.json", io_actions.score_to_json(score))
            io_actions.write_failure_samples(
                cand_path / "failure_samples.json",
                strategy_calcs.failure_samples(split.dev, results),
            )
            for result in results:
                io_actions.append_jsonl(
                    cand_path / "outputs.jsonl",
                    {
                        "example_id": result.example_id,
                        "output": (
                            result.execution.output_text
                            if isinstance(result.execution, ExecutionOk)
                            else None
                        ),
                        "error": (
                            result.execution.detail
                            if isinstance(result.execution, ExecutionFailed)
                            else None
                        ),
                        "outcomes": [
                            {"check": o.check_name, "outcome": type(o.outcome).__name__}
                            for o in result.outcomes
                        ],
                    },
                )
            new_entries.append(
                LeaderboardEntry(
                    candidate_id=candidate.candidate_id,
                    loop_index=loop_index,
                    kind=candidate.kind,
                    content=candidate.content,
                    score=score,
                    based_on_champion=any(
                        d.directive_id == candidate.directive_id and isinstance(d.base, Some)
                        for d in directives
                    ),
                )
            )

        new_best_significant = any(
            strategy_calcs.beats_previous_best(previous_best, entry) for entry in new_entries
        )
        leaderboard = strategy_calcs.fold_leaderboard(state.leaderboard, tuple(new_entries))
        state = replace(
            state,
            loops_completed=loop_index,
            leaderboard=leaderboard,
            consecutive_fallbacks=consecutive_fallbacks,
        )

        val_summary: Option[str] = NOTHING
        if strategy_calcs.should_validate(
            state, config, decision.request_validation, new_best_significant
        ):
            # The cohort is precommitted from pre-checkpoint state: none of
            # this checkpoint's validation outcomes influence who is in it.
            cohort = strategy_calcs.validation_cohort(state, config)
            summaries: list[str] = []
            for entry in cohort:
                deps.echo(f"loop {loop_index}: validation peek at {entry.candidate_id}")
                val_candidate = Candidate(
                    entry.candidate_id, loop_index, entry.kind, entry.content, "validation"
                )
                val_path = loop_path / "validation" / entry.candidate_id
                val_results, val_aborted = _evaluate_candidate(
                    val_candidate, val_examples, project, deps, val_path
                )
                val_score = _score(val_results, val_examples, config.checks, val_aborted)
                challenger = ValidatedCandidate(
                    candidate_id=entry.candidate_id,
                    kind=entry.kind,
                    content=entry.content,
                    dev_score=entry.score,
                    val_score=val_score,
                )
                winner, improved = strategy_calcs.select_val_champion(
                    state.val_champion, challenger, config.validation.improvement_probability
                )
                checkpoint = ValCheckpoint(
                    loop_index=loop_index,
                    candidate_id=entry.candidate_id,
                    dev_pass_rate=entry.score.pass_rate,
                    val_pass_rate=val_score.pass_rate,
                    displaced_champion=improved,
                )
                state = replace(
                    state,
                    val_champion=Some(winner),
                    checkpoints=(*state.checkpoints, checkpoint),
                    peeks_used=state.peeks_used + 1,
                    last_peek_loop=Some(loop_index),
                )
                summaries.append(strategy_calcs.val_summary_line(checkpoint))
            if summaries:
                val_summary = Some("; ".join(summaries))

        entry_log = StrategyLogEntry(
            loop_index=loop_index,
            observations=decision.observations,
            hypotheses=decision.hypotheses,
            directives=directives,
            dev_summary=strategy_calcs.dev_summary_line(
                len(new_entries),
                n_malformed,
                strategy_calcs.dev_best(
                    tuple(sorted(new_entries, key=lambda e: (-e.score.pass_rate, e.candidate_id)))
                ),
            ),
            val_summary=val_summary,
            fallback=fallback_used,
        )
        state = account(replace(state, strategy_log=(*state.strategy_log, entry_log)))

        io_actions.append_jsonl(
            run_path / "strategy_log.jsonl", io_actions.log_entry_to_json(entry_log)
        )
        io_actions.write_json(
            run_path / "leaderboard.json",
            [io_actions.entry_to_json(e) for e in state.leaderboard],
        )
        io_actions.write_json(run_path / "state.json", io_actions.state_to_json(state))

    return _finalize(project, split, run_path, run_id, state, stop_reason, deps, account)


def _load_resumable(
    run_path: Path, manifest: SplitManifest, project: LoadedProject, task_hash: str
) -> tuple[RunState, tuple[ResumeFinding, ...], Option[StopReason], tuple[str, ...]] | None:
    """Read a run's persisted state and compare it with the project now.
    None means the artifacts are corrupt (missing keys, wrong types)."""
    try:
        stored = io_actions.read_json(run_path / "manifest.json")
        stored_state = io_actions.read_json(run_path / "state.json")
        if not isinstance(stored, dict) or not isinstance(stored_state, dict):
            return None
        inner = stored["manifest"]
        if not isinstance(inner, dict):
            return None
        stored_manifest = io_actions.manifest_from_json(inner)
        state = io_actions.state_from_json(stored_state)
        committed: Option[StopReason] = NOTHING
        winner_path = run_path / "final" / "winner.json"
        if winner_path.is_file():
            committed = Some(_load_commitment(winner_path)[1])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    raw_hash = stored.get("task_hash")
    raw_versions = stored.get("cli_versions_seen")
    versions = (
        tuple(str(v) for v in raw_versions)
        if isinstance(raw_versions, list)
        else (stored_manifest.cli_version,)
    )
    snapshot = stored.get("config_snapshot")
    snapshot_text = snapshot if isinstance(snapshot, str) else ""
    findings: tuple[ResumeFinding, ...]
    match config_calcs.parse_config(snapshot_text):
        case Ok(stored_config):
            findings = dataset_calcs.resume_findings(
                stored_manifest,
                manifest,
                stored_config,
                project.config,
                Some(raw_hash) if isinstance(raw_hash, str) else NOTHING,
                task_hash,
            )
        case Err(_):
            # A snapshot this version cannot parse (or none at all) can only
            # be trusted if the text is byte-identical.
            findings = (
                ()
                if snapshot_text == project.config_text
                else (
                    ResumeBlocked(
                        "rigorloop.toml changed, and the run's stored config snapshot "
                        "cannot be parsed by this version to tell whether it matters"
                    ),
                )
            )
    return state, findings, committed, versions


def _record_cli_version(manifest_path: Path, versions: tuple[str, ...]) -> None:
    stored = io_actions.read_json(manifest_path)
    if isinstance(stored, dict):
        io_actions.write_json(manifest_path, {**stored, "cli_versions_seen": list(versions)})


def _cli_versions_text(run_path: Path) -> str:
    """Every claude CLI version that worked on this run (resumes can span
    upgrades), for the report's provenance line."""
    manifest_path = run_path / "manifest.json"
    try:
        stored = io_actions.read_json(manifest_path) if manifest_path.is_file() else None
    except (OSError, ValueError):
        return "unknown"
    if not isinstance(stored, dict):
        return "unknown"
    versions = stored.get("cli_versions_seen")
    if isinstance(versions, list) and versions:
        return ", ".join(str(v) for v in versions)
    inner = stored.get("manifest")
    return str(inner.get("cli_version", "unknown")) if isinstance(inner, dict) else "unknown"


def _load_commitment(path: Path) -> tuple[ValidatedCandidate, StopReason]:
    """Raises ValueError/KeyError/TypeError on a corrupt commitment."""
    data = io_actions.read_json(path)
    if not isinstance(data, dict):
        raise ValueError("winner.json is not an object")
    winner_raw, stop_raw = data["winner"], data["stop_reason"]
    if not isinstance(winner_raw, dict) or not isinstance(stop_raw, dict):
        raise ValueError("winner.json fields are not objects")
    return io_actions.validated_from_json(winner_raw), io_actions.stop_reason_from_json(stop_raw)


def _select_winner(
    project: LoadedProject,
    split: Split,
    run_path: Path,
    state: RunState,
    deps: ShellDeps,
) -> tuple[ValidatedCandidate, RunState]:
    match state.val_champion:
        case Some(champion):
            return champion, state
        case Nothing():
            # No checkpoint ever ran (e.g. a very short run): selection on
            # validation is mandatory, so run one final peek now.
            val_examples = tuple(v.example for v in split.val)
            entry = state.leaderboard[0]
            deps.echo(f"final validation peek at {entry.candidate_id}")
            candidate = Candidate(
                entry.candidate_id,
                state.loops_completed,
                entry.kind,
                entry.content,
                "final-validation",
            )
            results, aborted = _evaluate_candidate(
                candidate, val_examples, project, deps, run_path / "final" / "validation"
            )
            winner = ValidatedCandidate(
                candidate_id=entry.candidate_id,
                kind=entry.kind,
                content=entry.content,
                dev_score=entry.score,
                val_score=_score(results, val_examples, project.config.checks, aborted),
            )
            return winner, replace(
                state, val_champion=Some(winner), peeks_used=state.peeks_used + 1
            )


def _finalize(
    project: LoadedProject,
    split: Split,
    run_path: Path,
    run_id: str,
    state: RunState,
    stop_reason: StopReason,
    deps: ShellDeps,
    account: Callable[[RunState], RunState],
) -> int:
    """Commit the winner, evaluate it on the test set exactly once, report.

    Each step persists before the next begins, so a crash anywhere resumes
    without re-selecting the winner and without a second look at the test
    set: winner.json is the commitment, test_results.json the one result."""
    config = project.config
    final_dir = run_path / "final"
    commitment_path = final_dir / "winner.json"
    results_path = final_dir / "test_results.json"
    deps.echo(f"stopping: {report_calcs.stop_reason_label(stop_reason)}")

    winner: ValidatedCandidate
    if commitment_path.is_file():
        winner, stop_reason = _load_commitment(commitment_path)
        deps.echo(f"resuming finalization of committed winner {winner.candidate_id}")
    else:
        if not state.leaderboard:
            deps.echo("no scored candidates were produced; nothing to finalize")
            return _EXIT_NO_RESULT
        winner, state = _select_winner(project, split, run_path, state, deps)
        state = account(state)
        io_actions.write_json(run_path / "state.json", io_actions.state_to_json(state))
        io_actions.write_json(
            commitment_path,
            {
                "winner": io_actions.validated_to_json(winner),
                "stop_reason": io_actions.stop_reason_to_json(stop_reason),
            },
        )

    test_score: CandidateScore
    if results_path.is_file():
        stored_results = io_actions.read_json(results_path)
        raw_score = stored_results.get("test_score") if isinstance(stored_results, dict) else None
        if not isinstance(raw_score, dict):
            deps.echo("error: final/test_results.json is corrupt; refusing to re-test")
            return _EXIT_ERROR
        test_score = io_actions.score_from_json(raw_score)
        deps.echo("test set already evaluated for this run; reusing the stored result")
    else:
        # The only time test examples are ever read after splitting: a pure
        # harness computation, run exactly once. No agent sees test results.
        deps.echo(f"evaluating winner {winner.candidate_id} on the test set (once)")
        test_examples = tuple(t.example for t in split.test)
        test_candidate = Candidate(
            winner.candidate_id, state.loops_completed, winner.kind, winner.content, "final-test"
        )
        test_results, test_aborted = _evaluate_candidate(
            test_candidate, test_examples, project, deps, final_dir / "test"
        )
        test_score = _score(test_results, test_examples, config.checks, test_aborted)
        state = account(state)
        io_actions.write_json(
            results_path,
            {
                "run_id": run_id,
                "stop_reason": io_actions.stop_reason_to_json(stop_reason),
                "winner": io_actions.validated_to_json(winner),
                "test_score": io_actions.score_to_json(test_score),
                "agent_calls_made": state.agent_calls_made,
                "spend_usd": state.spend_usd,
            },
        )

    state = account(state)
    report = report_calcs.render_report(
        run_id=run_id,
        kind=winner.kind,
        eval_model=config.agents.model,
        cli_version=_cli_versions_text(run_path),
        stop_reason=stop_reason,
        winner=winner,
        test_score=test_score,
        state=state,
    )
    io_actions.write_text(final_dir / io_actions.solution_filename(winner.kind), winner.content)
    io_actions.write_json(run_path / "state.json", io_actions.state_to_json(state))
    io_actions.write_text(final_dir / "report.md", report)

    deps.echo(f"final artifact: {final_dir / io_actions.solution_filename(winner.kind)}")
    deps.echo(f"report: {final_dir / 'report.md'}")
    deps.echo(
        f"test pass rate: {test_score.pass_rate:.1%} "
        f"[{test_score.ci_low:.1%}, {test_score.ci_high:.1%}]"
    )
    return _EXIT_OK


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


def _cmd_init(project_dir: Path, echo: Callable[[str], None]) -> int:
    targets = {
        "rigorloop.toml": _SAMPLE_CONFIG,
        "task.md": _SAMPLE_TASK,
        "examples.jsonl": _toy_examples_jsonl(),
    }
    existing = [name for name in targets if (project_dir / name).exists()]
    if existing:
        echo(f"error: refusing to overwrite existing file(s): {', '.join(existing)}")
        return _EXIT_ERROR
    project_dir.mkdir(parents=True, exist_ok=True)
    for name, content in targets.items():
        io_actions.write_text(project_dir / name, content)
        echo(f"wrote {project_dir / name}")
    echo("next: edit task.md and examples.jsonl, then run `rigorloop check`")
    return _EXIT_OK


def _cmd_check(
    project_dir: Path,
    config_file: str,
    echo: Callable[[str], None],
    cli_version: Callable[[], Result[str, str]],
) -> int:
    project = _load_project(project_dir, config_file, echo)
    if project is None:
        return _EXIT_ERROR
    split = _split_or_report(project, echo)
    if split is None:
        return _EXIT_ERROR
    budget = report_calcs.estimate_budget(
        project.config, len(split.dev), len(split.val), len(split.test)
    )
    echo(
        report_calcs.render_check_summary(
            n_total=len(project.examples),
            n_dev=len(split.dev),
            n_val=len(split.val),
            n_test=len(split.test),
            duplicates=project.duplicates,
            warnings=dataset_calcs.power_warnings(split),
            rule_warnings=strategy_calcs.decision_rule_warnings(len(split.val), project.config),
            budget=budget,
            model=project.config.agents.model,
        )
    )
    # `check` spends no tokens, so a missing CLI is a warning here, not an error.
    match cli_version():
        case Ok(version):
            echo(f"claude CLI: {version}")
        case Err(launch_error):
            echo(f"warning: {launch_error} — `rigorloop run` will refuse to start")
    return _EXIT_OK


def _cmd_report(project_dir: Path, run_id: str, echo: Callable[[str], None]) -> int:
    run_path = io_actions.run_dir(project_dir, run_id)
    results_path = run_path / "final" / "test_results.json"
    state_path = run_path / "state.json"
    manifest_path = run_path / "manifest.json"
    if not results_path.is_file() or not state_path.is_file():
        echo(f"error: run {run_id} has no finalized results under {run_path}")
        return _EXIT_ERROR
    try:
        results = io_actions.read_json(results_path)
        stored_state = io_actions.read_json(state_path)
        manifest = io_actions.read_json(manifest_path) if manifest_path.is_file() else {}
        if not isinstance(results, dict) or not isinstance(stored_state, dict):
            raise ValueError("not JSON objects")
        winner_raw = results["winner"]
        stop_raw = results["stop_reason"]
        test_raw = results["test_score"]
        if not (
            isinstance(winner_raw, dict)
            and isinstance(stop_raw, dict)
            and isinstance(test_raw, dict)
        ):
            raise ValueError("result fields are not JSON objects")
        winner = io_actions.validated_from_json(winner_raw)
        stop_reason = io_actions.stop_reason_from_json(stop_raw)
        test_score = io_actions.score_from_json(test_raw)
        state = io_actions.state_from_json(stored_state)
    except (OSError, ValueError, KeyError, TypeError):
        echo("error: persisted artifacts are corrupt")
        return _EXIT_ERROR
    manifest_inner = manifest.get("manifest") if isinstance(manifest, dict) else None
    eval_model = (
        str(manifest_inner.get("eval_model", "unknown"))
        if isinstance(manifest_inner, dict)
        else "unknown"
    )
    # Runs from before cumulative accounting kept the call count only here.
    calls_raw = results.get("agent_calls_made", 0)
    if isinstance(calls_raw, int) and calls_raw > state.agent_calls_made:
        state = replace(state, agent_calls_made=calls_raw)
    report = report_calcs.render_report(
        run_id=run_id,
        kind=winner.kind,
        eval_model=eval_model,
        cli_version=_cli_versions_text(run_path),
        stop_reason=stop_reason,
        winner=winner,
        test_score=test_score,
        state=state,
    )
    io_actions.write_text(run_path / "final" / "report.md", report)
    echo(report)
    return _EXIT_OK


def _real_cli_version(claude_cmd: str) -> Result[str, str]:
    """Preflight: the CLI must launch before a run spends anything."""
    try:
        proc = subprocess.run(
            [claude_cmd, "--version"], capture_output=True, text=True, errors="replace", timeout=30
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return Err(
            f"could not run `{claude_cmd} --version` ({exc}); install the claude CLI or "
            "point RIGORLOOP_CLAUDE_CMD at it"
        )
    if proc.returncode != 0:
        stderr = proc.stderr.strip()[:200]
        return Err(
            f"`{claude_cmd} --version` exited {proc.returncode}" + (f": {stderr}" if stderr else "")
        )
    return Ok(proc.stdout.strip() or "unknown")


def _new_run_id() -> str:
    """Timestamp for humans, random suffix so concurrent or same-second runs
    can never share (and overwrite) a run directory."""
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"


def _real_deps(claude_cmd: str) -> ShellDeps:
    handle = agent_calls.make_runner(claude_cmd)
    return ShellDeps(
        agent_runner=handle.run,
        calls_made=handle.calls_made,
        spend_usd=handle.spend_usd,
        script_runner=io_actions.run_script,
        custom_check_runner=io_actions.run_custom_check,
        make_run_id=_new_run_id,
        cli_version=lambda: _real_cli_version(claude_cmd),
        echo=print,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rigorloop",
        description=(
            "Statistically-sound agentic build loops: dev/val/test splits, a strategy "
            "agent, executor agents, and a one-shot final test evaluation."
        ),
    )
    parser.add_argument("--version", action="version", version=f"rigorloop {__version__}")
    parser.add_argument("--dir", default=".", help="project directory (default: current directory)")
    parser.add_argument(
        "--config", default="rigorloop.toml", help="config file name inside the project directory"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("init", help="scaffold rigorloop.toml, task.md and examples.jsonl")
    subparsers.add_parser("check", help="parse everything, print split sizes and budget; no tokens")
    run_parser = subparsers.add_parser("run", help="execute the loop protocol")
    run_parser.add_argument("--resume", metavar="RUN_ID", default=None)
    report_parser = subparsers.add_parser("report", help="re-render a run's report.md")
    report_parser.add_argument("run_id")

    args = parser.parse_args(argv)
    project_dir = Path(args.dir).resolve()
    claude_cmd = os.environ.get("RIGORLOOP_CLAUDE_CMD", "claude")

    match args.command:
        case "init":
            return _cmd_init(project_dir, print)
        case "check":
            return _cmd_check(
                project_dir, args.config, print, lambda: _real_cli_version(claude_cmd)
            )
        case "run":
            project = _load_project(project_dir, args.config, print)
            if project is None:
                return _EXIT_ERROR
            resume: Option[str] = Some(args.resume) if args.resume else NOTHING
            return execute_run(project, project_dir, _real_deps(claude_cmd), resume)
        case "report":
            return _cmd_report(project_dir, args.run_id, print)
        case _:
            # argparse enforces the subcommand set; this is unreachable.
            parser.error(f"unknown command {args.command!r}")


# --------------------------------------------------------------------------
# `init` scaffolding content
# --------------------------------------------------------------------------

_SAMPLE_CONFIG = """\
# RigorLoop project configuration. Run `rigorloop check` to validate.

[task]
description_file = "task.md"
solution_kind    = "script"          # script | skill | guidance
examples_file    = "examples.jsonl"

[split]
ratios = [0.6, 0.2, 0.2]             # dev / validation / test
seed   = 17

[loop]
max_loops              = 12
executors_per_loop     = 4
dev_examples_in_prompt = 30

[validation]
val_every   = 3
max_peeks   = 10
cohort_size = 2
patience    = 2
# Optional early stop once the champion's 95% LOWER bound on validation clears
# this target. A perfect score's lower bound is n/(n + 3.84), so a target of
# 0.95 needs >= 73 validation examples; `rigorloop check` warns when a target
# is unreachable for your split.
# target_pass_rate = 0.9

[agents]
model      = "claude-sonnet-5-5"
timeout_s  = 300
# max_cost_usd = 20.0                # stop between loops once the CLI-reported spend reaches this

[[checks]]
type = "json_equality"
"""

_SAMPLE_TASK = """\
# Task

Convert a short plain-text contact card into a JSON object.

Each input is a few lines of text describing one person. Produce a single-line
JSON object with exactly these keys:

- "name": the person's full name
- "email": their email address
- "city": the city they live in

Output the JSON object only — no code fences, no commentary.
"""


def _toy_examples_jsonl() -> str:
    people = (
        ("Ada Lovelace", "ada@calc.org", "London"),
        ("Grace Hopper", "grace@navy.mil", "Arlington"),
        ("Alan Turing", "alan@bletchley.uk", "Wilmslow"),
        ("Katherine Johnson", "kj@nasa.gov", "Hampton"),
        ("Edsger Dijkstra", "ewd@utexas.edu", "Austin"),
        ("Barbara Liskov", "liskov@mit.edu", "Cambridge"),
        ("Donald Knuth", "don@stanford.edu", "Stanford"),
        ("Margaret Hamilton", "mh@draper.com", "Boston"),
        ("John McCarthy", "jmc@stanford.edu", "Palo Alto"),
        ("Frances Allen", "fran@ibm.com", "Yorktown"),
        ("Tony Hoare", "car@oxford.uk", "Oxford"),
        ("Radia Perlman", "radia@dec.com", "Boston"),
        ("Dennis Ritchie", "dmr@bell-labs.com", "Murray Hill"),
        ("Adele Goldberg", "adele@parc.com", "Palo Alto"),
        ("Ken Thompson", "ken@bell-labs.com", "Murray Hill"),
        ("Jean Bartik", "jean@eniac.org", "Philadelphia"),
        ("Niklaus Wirth", "wirth@ethz.ch", "Zurich"),
        ("Mary Shaw", "shaw@cmu.edu", "Pittsburgh"),
        ("Leslie Lamport", "ll@microsoft.com", "New York"),
        ("Shafi Goldwasser", "shafi@mit.edu", "Cambridge"),
        ("Vint Cerf", "vint@google.com", "McLean"),
        ("Lynn Conway", "lynn@umich.edu", "Ann Arbor"),
        ("Tim Berners-Lee", "timbl@w3.org", "Boston"),
        ("Anita Borg", "anita@borg.org", "Palo Alto"),
    )
    templates = (
        "Name: {name}\nEmail: {email}\nCity: {city}",
        "{name} lives in {city}. Reach them at {email}.",
        "Contact card — {name} <{email}> based in {city}",
    )
    # Every person in every template: 72 examples, so the validation split
    # (~14) is large enough for the progress rule to register real gains.
    lines = [
        json.dumps(
            {
                "input": template.format(name=name, email=email, city=city),
                "expected_output": json.dumps(
                    {"name": name, "email": email, "city": city}, sort_keys=True
                ),
            },
            sort_keys=True,
        )
        for template in templates
        for name, email, city in people
    ]
    return "\n".join(lines) + "\n"
