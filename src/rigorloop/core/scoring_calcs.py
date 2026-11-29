"""Pure scoring logic: check evaluation, aggregation, and the statistics that
make the loop rigorous (Wilson intervals, exact McNemar tests, and a paired
Bayesian sign test for "credible improvement")."""

from __future__ import annotations

import itertools
import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from rigorloop.core.types import (
    NOTHING,
    CandidateScore,
    Check,
    CheckOutcome,
    CheckPassRate,
    CustomPython,
    DeterministicCheck,
    Errored,
    ExactMatch,
    ExampleResult,
    Failed,
    JsonEquality,
    JudgeVerdict,
    LlmJudge,
    NamedOutcome,
    NormalizedMatch,
    NumericTolerance,
    Option,
    Passed,
    RegexMatch,
    Some,
)

Z_95 = 1.959963984540054


# --------------------------------------------------------------------------
# Check names and deterministic evaluation
# --------------------------------------------------------------------------


def check_name(check: Check) -> str:
    match check:
        case ExactMatch():
            return "exact_match"
        case NormalizedMatch():
            return "normalized_match"
        case JsonEquality():
            return "json_equality"
        case RegexMatch():
            return "regex_match"
        case NumericTolerance():
            return "numeric_tolerance"
        case CustomPython():
            return "custom_python"
        case LlmJudge():
            return "llm_judge"


def named_checks(checks: tuple[Check, ...]) -> tuple[tuple[str, Check], ...]:
    """Stable, unique display names: duplicates get #2, #3, … suffixes so two
    checks of the same type can't collide in per-check breakdowns."""

    def name_at(index: int, check: Check) -> str:
        base = check_name(check)
        prior = sum(1 for c in checks[:index] if check_name(c) == base)
        return base if prior == 0 else f"{base}#{prior + 1}"

    return tuple((name_at(i, c), c) for i, c in enumerate(checks))


def _normalize(text: str, check: NormalizedMatch) -> str:
    lowered = text.lower() if check.lowercase else text
    stripped = lowered.strip() if check.strip else lowered
    return re.sub(r"\s+", " ", stripped) if check.collapse_whitespace else stripped


def _truncate(text: str, limit: int = 120) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


@dataclass(frozen=True, slots=True)
class _JsonNumber:
    """Wraps every parsed JSON number so it can never compare equal to a JSON
    boolean (Python's True == 1 would otherwise make `true` match `1`).
    Decimal keeps 1 == 1.0 == 1e0 while avoiding float rounding."""

    value: Decimal


def _json_number(literal: str) -> _JsonNumber:
    # Decimal parses every literal json hands to parse_int/parse_float/
    # parse_constant (including NaN and +/-Infinity), so this is total.
    return _JsonNumber(Decimal(literal))


def _load_json_strict(text: str) -> object:
    """json.loads with type-faithful numbers; raises like json.loads."""
    return json.loads(
        text, parse_int=_json_number, parse_float=_json_number, parse_constant=_json_number
    )


def evaluate_deterministic_check(
    check: DeterministicCheck, expected: str, actual: str
) -> CheckOutcome:
    match check:
        case ExactMatch():
            return (
                Passed()
                if actual == expected
                else Failed(f"expected {_truncate(expected)!r}, got {_truncate(actual)!r}")
            )
        case NormalizedMatch():
            return (
                Passed()
                if _normalize(actual, check) == _normalize(expected, check)
                else Failed(
                    f"normalized mismatch: expected {_truncate(expected)!r}, "
                    f"got {_truncate(actual)!r}"
                )
            )
        case JsonEquality():
            # json.loads is a pure parse; its exceptions become outcomes here.
            try:
                expected_obj = _load_json_strict(expected)
            except (json.JSONDecodeError, InvalidOperation) as exc:
                return Errored(f"expected output is not valid JSON: {exc}")
            try:
                actual_obj = _load_json_strict(actual)
            except (json.JSONDecodeError, InvalidOperation) as exc:
                return Failed(f"output is not valid JSON: {exc}")
            return Passed() if actual_obj == expected_obj else Failed("JSON values differ")
        case RegexMatch():
            try:
                pattern = re.compile(check.pattern, re.DOTALL)
            except re.error as exc:
                return Errored(f"invalid pattern {check.pattern!r}: {exc}")
            return (
                Passed()
                if pattern.search(actual) is not None
                else Failed(f"pattern {check.pattern!r} not found in output")
            )
        case NumericTolerance():
            try:
                expected_num = float(expected.strip())
            except ValueError:
                return Errored(f"expected output {_truncate(expected)!r} is not numeric")
            try:
                actual_num = float(actual.strip())
            except ValueError:
                return Failed(f"output {_truncate(actual)!r} is not numeric")
            return (
                Passed()
                if math.isclose(actual_num, expected_num, rel_tol=check.rtol, abs_tol=check.atol)
                else Failed(f"{actual_num} not within tolerance of {expected_num}")
            )


def judge_outcome(check: LlmJudge, verdicts: tuple[JudgeVerdict, ...], errors: int) -> CheckOutcome:
    """Aggregate n judge samples into one outcome (vote against the configured
    threshold). `errors` counts judge calls that failed outright; they stay in
    the denominator, so a flaky judge can never turn one lucky vote into a
    pass. When the failed calls alone decide the vote, the outcome is Errored
    (undetermined), not Failed."""
    total = len(verdicts) + errors
    if not verdicts:
        return Errored(f"all {errors} judge calls failed")
    passes = sum(1 for v in verdicts if v.passed)
    if passes / total >= check.pass_threshold:
        return Passed()
    if (passes + errors) / total >= check.pass_threshold:
        return Errored(
            f"{errors} of {total} judge calls failed; the verdict is undetermined "
            f"({passes} pass vote(s), threshold {check.pass_threshold:.2f})"
        )
    failing = [v.reason for v in verdicts if not v.passed]
    return Failed(
        f"judge pass fraction {passes / total:.2f} < {check.pass_threshold:.2f}: "
        + _truncate("; ".join(failing))
    )


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------


def wilson_interval(passes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion; honest at small n."""
    if n == 0:
        return (0.0, 1.0)
    p_hat = passes / n
    denom = 1 + z * z / n
    center = (p_hat + z * z / (2 * n)) / denom
    margin = (z / denom) * math.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n))
    return (max(0.0, center - margin), min(1.0, center + margin))


def min_examples_for_target(target: float, z: float = Z_95) -> Option[int]:
    """Smallest set size on which even a PERFECT score's Wilson lower bound
    reaches `target` (n/(n+z^2) >= target). Nothing when no size suffices."""
    if target >= 1.0:
        return NOTHING
    estimate = math.ceil(z * z * target / (1.0 - target))
    return Some(next(n for n in (estimate, estimate + 1) if wilson_interval(n, n, z)[0] >= target))


def mcnemar_p(vector_a: tuple[bool, ...], vector_b: tuple[bool, ...]) -> float:
    """Exact two-sided McNemar test on paired pass/fail vectors.

    Returns the p-value for the null that both candidates have the same
    per-example pass probability. Vectors must be aligned to the same example
    order; unequal lengths are treated as maximally uninformative (p=1)."""
    if len(vector_a) != len(vector_b) or not vector_a:
        return 1.0
    a_only = sum(1 for a, b in zip(vector_a, vector_b, strict=True) if a and not b)
    b_only = sum(1 for a, b in zip(vector_a, vector_b, strict=True) if b and not a)
    discordant = a_only + b_only
    if discordant == 0:
        return 1.0
    k = min(a_only, b_only)
    # Exact binomial: 2 * P(X <= k) under X ~ Bin(discordant, 0.5), capped at 1.
    tail = sum(math.comb(discordant, i) for i in range(k + 1)) / (1 << discordant)
    return min(1.0, 2 * tail)


def significantly_better(
    challenger: tuple[bool, ...], incumbent: tuple[bool, ...], alpha: float = 0.05
) -> bool:
    """True iff the challenger beats the incumbent beyond the paired noise band."""
    challenger_wins = sum(challenger) > sum(incumbent)
    return challenger_wins and mcnemar_p(challenger, incumbent) < alpha


def improvement_probability(challenger: tuple[bool, ...], incumbent: tuple[bool, ...]) -> float:
    """Posterior probability that the challenger truly beats the incumbent,
    from a paired Bayesian sign test on the discordant examples.

    With b = challenger-only passes and c = incumbent-only passes, and a
    uniform prior on q = P(challenger wins | discordant), the posterior is
    Beta(b+1, c+1) and P(q > 1/2) = P(Bin(b+c+1, 1/2) <= b), computed exactly.
    Unlike a p < 0.05 test, this registers moderate evidence on the small
    validation sets this tool typically sees (3 one-sided wins -> 0.94).
    Misaligned or empty vectors are uninformative (0.5)."""
    if len(challenger) != len(incumbent) or not challenger:
        return 0.5
    b = sum(1 for x, y in zip(challenger, incumbent, strict=True) if x and not y)
    c = sum(1 for x, y in zip(challenger, incumbent, strict=True) if y and not x)
    trials = b + c + 1
    return sum(math.comb(trials, i) for i in range(b + 1)) / (1 << trials)


def credibly_better(
    challenger: tuple[bool, ...], incumbent: tuple[bool, ...], threshold: float
) -> bool:
    """True iff the posterior probability of improvement clears `threshold`."""
    return improvement_probability(challenger, incumbent) >= threshold


def min_credible_wins(n: int, threshold: float) -> Option[int]:
    """The fewest one-sided paired wins (with no losses) that count as a
    credible improvement on a set of n examples; Nothing if even a sweep of
    all n examples would not."""
    return next(
        (
            Some(wins)
            for wins in range(n + 1)
            if credibly_better((True,) * wins, (False,) * wins, threshold)
        ),
        NOTHING,
    )


def streak_cutoff(failures: tuple[bool, ...], max_consecutive: int) -> Option[int]:
    """How many leading results a sequential evaluation would have produced
    before short-circuiting: Some(k) when the k-th result completes a run of
    `max_consecutive` consecutive failures, Nothing if no such run occurs.

    Lets the shell evaluate examples in parallel chunks yet keep exactly the
    results (and abort point) the sequential protocol defines."""
    streaks = itertools.accumulate(
        failures, lambda run, failed: run + 1 if failed else 0, initial=0
    )
    return next(
        (Some(i) for i, run in enumerate(streaks) if i > 0 and run >= max_consecutive),
        NOTHING,
    )


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------


def example_passed(result: ExampleResult) -> bool:
    """The headline metric is conjunctive: every configured check must pass."""
    return bool(result.outcomes) and all(isinstance(o.outcome, Passed) for o in result.outcomes)


def _per_check_rates(
    results: tuple[ExampleResult, ...], names: tuple[str, ...]
) -> tuple[CheckPassRate, ...]:
    def rate(name: str) -> CheckPassRate:
        outcomes = [o for r in results for o in r.outcomes if o.check_name == name]
        return CheckPassRate(
            check_name=name,
            passes=sum(1 for o in outcomes if isinstance(o.outcome, Passed)),
            n=len(outcomes),
        )

    return tuple(rate(name) for name in names)


def score_candidate(
    results: tuple[ExampleResult, ...],
    example_order: tuple[str, ...],
    check_names: tuple[str, ...],
    eval_aborted: bool,
) -> CandidateScore:
    """Fold per-example results into a CandidateScore.

    `example_order` is the id order of the FULL evaluation set; examples with
    no result (short-circuited evaluation) count as failures so pass vectors
    stay aligned for paired tests."""
    by_id = {r.example_id: r for r in results}
    pass_vector = tuple(ex_id in by_id and example_passed(by_id[ex_id]) for ex_id in example_order)
    n = len(example_order)
    passes = sum(pass_vector)
    ci_low, ci_high = wilson_interval(passes, n)
    return CandidateScore(
        n=n,
        passes=passes,
        pass_rate=passes / n if n else 0.0,
        ci_low=ci_low,
        ci_high=ci_high,
        per_check=_per_check_rates(results, check_names),
        pass_vector=pass_vector,
        eval_aborted=eval_aborted,
    )


def execution_failure_outcomes(
    check_names: tuple[str, ...], detail: str
) -> tuple[NamedOutcome, ...]:
    """When a candidate fails to produce output, every check is Errored."""
    return tuple(NamedOutcome(name, Errored(detail)) for name in check_names)
