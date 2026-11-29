"""Pure parsing of rigorloop.toml text into a typed RunConfig.

"Parse, don't validate": the shell reads the raw file; past this boundary the
core never re-checks configuration validity. Unknown keys are rejected (with a
"did you mean" suggestion) because a typo that silently falls back to a
default is exactly the kind of quiet error a rigor tool must not allow."""

from __future__ import annotations

import difflib
import re
import tomllib

from rigorloop.core.types import (
    NOTHING,
    AgentConfig,
    Check,
    ConfigParseError,
    CustomPython,
    Err,
    ExactMatch,
    GuidanceSolution,
    InvalidValue,
    JsonEquality,
    LlmJudge,
    LoopConfig,
    MissingKey,
    NormalizedMatch,
    Nothing,
    NumericTolerance,
    Ok,
    Option,
    RegexMatch,
    Result,
    RunConfig,
    ScriptSolution,
    SkillSolution,
    SolutionKind,
    Some,
    SplitConfig,
    SplitRatios,
    TaskConfig,
    TomlSyntax,
    UnknownKey,
    ValidationConfig,
)

DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_IMPROVEMENT_PROBABILITY = 0.9

_TOP_LEVEL_KEYS = ("task", "split", "loop", "validation", "agents", "checks")
_TASK_KEYS = ("description_file", "solution_kind", "examples_file")
_SPLIT_KEYS = ("ratios", "seed")
_LOOP_KEYS = (
    "max_loops",
    "executors_per_loop",
    "dev_examples_in_prompt",
    "max_consecutive_eval_failures",
    "strategy_full_detail_loops",
    "eval_concurrency",
)
_VALIDATION_KEYS = (
    "val_every",
    "max_peeks",
    "min_loops_between_peeks",
    "patience",
    "target_pass_rate",
    "cohort_size",
    "improvement_probability",
)
_AGENTS_KEYS = ("model", "timeout_s", "max_cost_usd", "extra_args")
_CHECK_KEYS: dict[str, tuple[str, ...]] = {
    "exact_match": ("type",),
    "normalized_match": ("type", "lowercase", "strip", "collapse_whitespace"),
    "json_equality": ("type",),
    "regex_match": ("type", "pattern"),
    "numeric_tolerance": ("type", "atol", "rtol"),
    "custom_python": ("type", "script_path"),
    "llm_judge": ("type", "rubric", "n_samples", "pass_threshold"),
}


# --------------------------------------------------------------------------
# Scalar accessors
# --------------------------------------------------------------------------


def _get_str(
    table: dict[str, object], key: str, qualified: str, default: Option[str]
) -> Result[str, ConfigParseError]:
    match table.get(key), default:
        case None, Nothing():
            return Err(MissingKey(qualified))
        case None, Some(value):
            return Ok(value)
        case str(value), _:
            return Ok(value)
        case other, _:
            return Err(InvalidValue(qualified, f"expected a string, got {other!r}"))


def _get_int(
    table: dict[str, object], key: str, qualified: str, default: int, minimum: int = 1
) -> Result[int, ConfigParseError]:
    value = table.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        return Err(InvalidValue(qualified, f"expected an integer, got {value!r}"))
    if value < minimum:
        bound = "positive" if minimum == 1 else f">= {minimum}"
        return Err(InvalidValue(qualified, f"must be {bound}, got {value}"))
    return Ok(value)


def _get_float(
    table: dict[str, object], key: str, qualified: str, default: float
) -> Result[float, ConfigParseError]:
    value = table.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return Err(InvalidValue(qualified, f"expected a number, got {value!r}"))
    return Ok(float(value))


def _get_bool(
    table: dict[str, object], key: str, qualified: str, default: bool
) -> Result[bool, ConfigParseError]:
    value = table.get(key, default)
    if not isinstance(value, bool):
        return Err(InvalidValue(qualified, f"expected a boolean, got {value!r}"))
    return Ok(value)


def _get_str_list(
    table: dict[str, object], key: str, qualified: str
) -> Result[tuple[str, ...], ConfigParseError]:
    value = table.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        return Err(InvalidValue(qualified, f"expected an array of strings, got {value!r}"))
    return Ok(tuple(str(v) for v in value))


# --------------------------------------------------------------------------
# Tables and unknown keys
# --------------------------------------------------------------------------


def _unknown_key(
    table: dict[str, object], allowed: tuple[str, ...], prefix: str
) -> Option[ConfigParseError]:
    """The first key not in the schema, with the closest known key as a hint."""
    unknown = next((k for k in table if k not in allowed), None)
    if unknown is None:
        return NOTHING
    close = difflib.get_close_matches(unknown, allowed, n=1, cutoff=0.6)
    suggestion: Option[str] = Some(f"{prefix}{close[0]}") if close else NOTHING
    return Some(UnknownKey(f"{prefix}{unknown}", suggestion))


def _section(
    data: dict[str, object], key: str, allowed: tuple[str, ...]
) -> Result[dict[str, object], ConfigParseError]:
    """A known [table]: absent reads as empty; a non-table value or an unknown
    key inside it is an error."""
    value = data.get(key, {})
    if not isinstance(value, dict):
        return Err(InvalidValue(key, f"expected a [{key}] table, got {value!r}"))
    match _unknown_key(value, allowed, f"{key}."):
        case Some(error):
            return Err(error)
        case Nothing():
            return Ok(value)


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------


def _parse_kind(name: str) -> Result[SolutionKind, ConfigParseError]:
    match name:
        case "script":
            return Ok(ScriptSolution())
        case "skill":
            return Ok(SkillSolution())
        case "guidance":
            return Ok(GuidanceSolution())
        case other:
            return Err(
                InvalidValue("task.solution_kind", f"expected script|skill|guidance, got {other!r}")
            )


def _parse_task(data: dict[str, object]) -> Result[TaskConfig, ConfigParseError]:
    section = _section(data, "task", _TASK_KEYS)
    if isinstance(section, Err):
        return section
    table = section.value
    description = _get_str(table, "description_file", "task.description_file", NOTHING)
    if isinstance(description, Err):
        return description
    examples = _get_str(table, "examples_file", "task.examples_file", NOTHING)
    if isinstance(examples, Err):
        return examples
    kind_name = _get_str(table, "solution_kind", "task.solution_kind", Some("script"))
    if isinstance(kind_name, Err):
        return kind_name
    kind = _parse_kind(kind_name.value)
    if isinstance(kind, Err):
        return kind
    return Ok(TaskConfig(description.value, kind.value, examples.value))


def _parse_split(data: dict[str, object]) -> Result[SplitConfig, ConfigParseError]:
    section = _section(data, "split", _SPLIT_KEYS)
    if isinstance(section, Err):
        return section
    table = section.value
    seed = _get_int(table, "seed", "split.seed", 17, minimum=0)
    if isinstance(seed, Err):
        return seed
    raw = table.get("ratios", [0.6, 0.2, 0.2])
    if (
        not isinstance(raw, list)
        or len(raw) != 3
        or not all(isinstance(x, int | float) and not isinstance(x, bool) for x in raw)
    ):
        return Err(InvalidValue("split.ratios", f"expected three numbers, got {raw!r}"))
    ratios = SplitRatios(float(raw[0]), float(raw[1]), float(raw[2]))
    return Ok(SplitConfig(ratios, seed.value))


def _parse_loop(data: dict[str, object]) -> Result[LoopConfig, ConfigParseError]:
    section = _section(data, "loop", _LOOP_KEYS)
    if isinstance(section, Err):
        return section
    table = section.value
    max_loops = _get_int(table, "max_loops", "loop.max_loops", 12)
    if isinstance(max_loops, Err):
        return max_loops
    executors = _get_int(table, "executors_per_loop", "loop.executors_per_loop", 4)
    if isinstance(executors, Err):
        return executors
    in_prompt = _get_int(table, "dev_examples_in_prompt", "loop.dev_examples_in_prompt", 30)
    if isinstance(in_prompt, Err):
        return in_prompt
    max_fail = _get_int(
        table, "max_consecutive_eval_failures", "loop.max_consecutive_eval_failures", 5
    )
    if isinstance(max_fail, Err):
        return max_fail
    detail = _get_int(table, "strategy_full_detail_loops", "loop.strategy_full_detail_loops", 4)
    if isinstance(detail, Err):
        return detail
    concurrency = _get_int(table, "eval_concurrency", "loop.eval_concurrency", 4)
    if isinstance(concurrency, Err):
        return concurrency
    return Ok(
        LoopConfig(
            max_loops.value,
            executors.value,
            in_prompt.value,
            max_fail.value,
            detail.value,
            concurrency.value,
        )
    )


def _parse_target(table: dict[str, object]) -> Result[Option[float], ConfigParseError]:
    if "target_pass_rate" not in table:
        return Ok(NOTHING)
    parsed = _get_float(table, "target_pass_rate", "validation.target_pass_rate", 0.0)
    if isinstance(parsed, Err):
        return parsed
    if not 0.0 < parsed.value <= 1.0:
        return Err(InvalidValue("validation.target_pass_rate", "must be in (0, 1]"))
    return Ok(Some(parsed.value))


def _parse_validation(data: dict[str, object]) -> Result[ValidationConfig, ConfigParseError]:
    section = _section(data, "validation", _VALIDATION_KEYS)
    if isinstance(section, Err):
        return section
    table = section.value
    val_every = _get_int(table, "val_every", "validation.val_every", 3)
    if isinstance(val_every, Err):
        return val_every
    max_peeks = _get_int(table, "max_peeks", "validation.max_peeks", 10)
    if isinstance(max_peeks, Err):
        return max_peeks
    min_gap = _get_int(table, "min_loops_between_peeks", "validation.min_loops_between_peeks", 2)
    if isinstance(min_gap, Err):
        return min_gap
    patience = _get_int(table, "patience", "validation.patience", 2)
    if isinstance(patience, Err):
        return patience
    cohort_size = _get_int(table, "cohort_size", "validation.cohort_size", 2)
    if isinstance(cohort_size, Err):
        return cohort_size
    target = _parse_target(table)
    if isinstance(target, Err):
        return target
    probability = _get_float(
        table,
        "improvement_probability",
        "validation.improvement_probability",
        DEFAULT_IMPROVEMENT_PROBABILITY,
    )
    if isinstance(probability, Err):
        return probability
    if not 0.5 < probability.value < 1.0:
        return Err(InvalidValue("validation.improvement_probability", "must be in (0.5, 1)"))
    return Ok(
        ValidationConfig(
            val_every.value,
            max_peeks.value,
            min_gap.value,
            patience.value,
            target.value,
            cohort_size.value,
            probability.value,
        )
    )


def _parse_cost_cap(table: dict[str, object]) -> Result[Option[float], ConfigParseError]:
    if "max_cost_usd" not in table:
        return Ok(NOTHING)
    parsed = _get_float(table, "max_cost_usd", "agents.max_cost_usd", 0.0)
    if isinstance(parsed, Err):
        return parsed
    if parsed.value <= 0:
        return Err(InvalidValue("agents.max_cost_usd", "must be positive"))
    return Ok(Some(parsed.value))


def _parse_agents(data: dict[str, object]) -> Result[AgentConfig, ConfigParseError]:
    section = _section(data, "agents", _AGENTS_KEYS)
    if isinstance(section, Err):
        return section
    table = section.value
    model = _get_str(table, "model", "agents.model", Some(DEFAULT_MODEL))
    if isinstance(model, Err):
        return model
    timeout = _get_float(table, "timeout_s", "agents.timeout_s", 300.0)
    if isinstance(timeout, Err):
        return timeout
    if timeout.value <= 0:
        return Err(InvalidValue("agents.timeout_s", "must be positive"))
    cost_cap = _parse_cost_cap(table)
    if isinstance(cost_cap, Err):
        return cost_cap
    extra_args = _get_str_list(table, "extra_args", "agents.extra_args")
    if isinstance(extra_args, Err):
        return extra_args
    return Ok(AgentConfig(model.value, timeout.value, cost_cap.value, extra_args.value))


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------


def _parse_regex(where: str, table: dict[str, object]) -> Result[Check, ConfigParseError]:
    pattern = _get_str(table, "pattern", f"{where}.pattern", NOTHING)
    if isinstance(pattern, Err):
        return pattern
    # re.compile is a pure function of its arguments; its exception is
    # converted to a Result here so a bad pattern fails at `check` time
    # instead of erroring on every example of every candidate.
    try:
        re.compile(pattern.value, re.DOTALL)
    except re.error as exc:
        return Err(InvalidValue(f"{where}.pattern", f"invalid regular expression: {exc}"))
    return Ok(RegexMatch(pattern.value))


def _parse_tolerance(where: str, table: dict[str, object]) -> Result[Check, ConfigParseError]:
    atol = _get_float(table, "atol", f"{where}.atol", 1e-6)
    if isinstance(atol, Err):
        return atol
    rtol = _get_float(table, "rtol", f"{where}.rtol", 1e-6)
    if isinstance(rtol, Err):
        return rtol
    if atol.value < 0 or rtol.value < 0:
        return Err(InvalidValue(f"{where}.atol", "tolerances must be non-negative"))
    return Ok(NumericTolerance(atol.value, rtol.value))


def _parse_judge(where: str, table: dict[str, object]) -> Result[Check, ConfigParseError]:
    rubric = _get_str(table, "rubric", f"{where}.rubric", NOTHING)
    if isinstance(rubric, Err):
        return rubric
    n_samples = _get_int(table, "n_samples", f"{where}.n_samples", 3)
    if isinstance(n_samples, Err):
        return n_samples
    threshold = _get_float(table, "pass_threshold", f"{where}.pass_threshold", 0.5)
    if isinstance(threshold, Err):
        return threshold
    if not 0.0 < threshold.value <= 1.0:
        return Err(InvalidValue(f"{where}.pass_threshold", "must be in (0, 1]"))
    return Ok(LlmJudge(rubric.value, n_samples.value, threshold.value))


def _parse_normalized(where: str, table: dict[str, object]) -> Result[Check, ConfigParseError]:
    lowercase = _get_bool(table, "lowercase", f"{where}.lowercase", True)
    if isinstance(lowercase, Err):
        return lowercase
    strip = _get_bool(table, "strip", f"{where}.strip", True)
    if isinstance(strip, Err):
        return strip
    collapse = _get_bool(table, "collapse_whitespace", f"{where}.collapse_whitespace", True)
    if isinstance(collapse, Err):
        return collapse
    return Ok(NormalizedMatch(lowercase.value, strip.value, collapse.value))


def _parse_check(index: int, table: dict[str, object]) -> Result[Check, ConfigParseError]:
    where = f"checks[{index}]"
    kind = _get_str(table, "type", f"{where}.type", NOTHING)
    if isinstance(kind, Err):
        return kind
    allowed = _CHECK_KEYS.get(kind.value)
    if allowed is None:
        return Err(InvalidValue(f"{where}.type", f"unknown check type {kind.value!r}"))
    match _unknown_key(table, allowed, f"{where}."):
        case Some(error):
            return Err(error)
        case Nothing():
            pass
    match kind.value:
        case "exact_match":
            return Ok(ExactMatch())
        case "normalized_match":
            return _parse_normalized(where, table)
        case "json_equality":
            return Ok(JsonEquality())
        case "regex_match":
            return _parse_regex(where, table)
        case "numeric_tolerance":
            return _parse_tolerance(where, table)
        case "custom_python":
            path = _get_str(table, "script_path", f"{where}.script_path", NOTHING)
            if isinstance(path, Err):
                return path
            return Ok(CustomPython(path.value))
        case "llm_judge":
            return _parse_judge(where, table)
        case other:
            # Unreachable: `allowed` lookup above already rejected unknown types.
            return Err(InvalidValue(f"{where}.type", f"unknown check type {other!r}"))


def _parse_checks(data: dict[str, object]) -> Result[tuple[Check, ...], ConfigParseError]:
    raw = data.get("checks")
    if raw is None:
        return Err(MissingKey("checks"))
    if not isinstance(raw, list) or not all(isinstance(t, dict) for t in raw) or not raw:
        return Err(InvalidValue("checks", "expected a non-empty array of [[checks]] tables"))
    parsed = [_parse_check(i, t) for i, t in enumerate(raw)]
    failures = [p for p in parsed if isinstance(p, Err)]
    if failures:
        return failures[0]
    return Ok(tuple(p.value for p in parsed if isinstance(p, Ok)))


def parse_config(toml_text: str) -> Result[RunConfig, ConfigParseError]:
    # tomllib.loads is a pure parse; the exception is converted to a Result at
    # this boundary and never propagates inward.
    try:
        data: dict[str, object] = tomllib.loads(toml_text)
    except tomllib.TOMLDecodeError as exc:
        return Err(TomlSyntax(str(exc)))

    match _unknown_key(data, _TOP_LEVEL_KEYS, ""):
        case Some(error):
            return Err(error)
        case Nothing():
            pass
    task = _parse_task(data)
    if isinstance(task, Err):
        return task
    split = _parse_split(data)
    if isinstance(split, Err):
        return split
    loop = _parse_loop(data)
    if isinstance(loop, Err):
        return loop
    validation = _parse_validation(data)
    if isinstance(validation, Err):
        return validation
    agents = _parse_agents(data)
    if isinstance(agents, Err):
        return agents
    checks = _parse_checks(data)
    if isinstance(checks, Err):
        return checks
    return Ok(
        RunConfig(task.value, split.value, loop.value, validation.value, agents.value, checks.value)
    )
