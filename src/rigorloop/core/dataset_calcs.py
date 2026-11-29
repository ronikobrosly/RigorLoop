"""Pure dataset logic: parsing examples, deduplication, splitting, manifests,
resume compatibility, and statistical power warnings. No I/O; text in, typed
values out."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter

from rigorloop.core.types import (
    BadRatios,
    DevExample,
    DuplicateWarning,
    Err,
    Example,
    ExampleDigest,
    ExampleParseError,
    InvalidJsonLine,
    MissingField,
    NotAnObject,
    Nothing,
    Ok,
    Option,
    PowerWarning,
    Result,
    ResumeBlocked,
    ResumeFinding,
    ResumeNotice,
    RunConfig,
    Some,
    Split,
    SplitError,
    SplitManifest,
    SplitRatios,
    TestExample,
    TooFewExamples,
    ValExample,
)

_MIN_EXAMPLES = 5
_PREVIEW_CHARS = 60


def _content_hash(input_text: str, expected_output: str) -> str:
    digest = hashlib.sha256(f"{input_text}\x1f{expected_output}".encode()).hexdigest()
    return digest[:16]


def _example_id(input_text: str) -> str:
    return "ex-" + hashlib.sha256(input_text.encode()).hexdigest()[:12]


def _field_as_text(value: object) -> str:
    """Structured inputs are JSON-encoded; plain strings pass through."""
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True)


def _parse_line(line_number: int, line: str) -> Result[Example, ExampleParseError]:
    try:
        obj = json.loads(line)
    except json.JSONDecodeError as exc:
        return Err(InvalidJsonLine(line_number, str(exc)))
    if not isinstance(obj, dict):
        return Err(NotAnObject(line_number))
    if "input" not in obj:
        return Err(MissingField(line_number, "input"))
    if "expected_output" not in obj:
        return Err(MissingField(line_number, "expected_output"))
    input_text = _field_as_text(obj["input"])
    expected = _field_as_text(obj["expected_output"])
    return Ok(Example(_example_id(input_text), input_text, expected))


def parse_examples(jsonl_text: str) -> Result[tuple[Example, ...], ExampleParseError]:
    """Parse a JSONL document of {"input": ..., "expected_output": ...} records.

    Blank lines are skipped. The first malformed line aborts the parse."""
    numbered = [
        (i, line) for i, line in enumerate(jsonl_text.splitlines(), start=1) if line.strip()
    ]
    parsed = [_parse_line(i, line) for i, line in numbered]
    failures = [r for r in parsed if isinstance(r, Err)]
    if failures:
        return failures[0]
    return Ok(tuple(r.value for r in parsed if isinstance(r, Ok)))


def dedupe_examples(
    examples: tuple[Example, ...],
) -> tuple[tuple[Example, ...], tuple[DuplicateWarning, ...]]:
    """Collapse examples with identical input text (first occurrence wins).

    A duplicate straddling dev and test would silently corrupt the holdout."""
    counts = Counter(ex.example_id for ex in examples)
    first_by_id = {ex.example_id: ex for ex in reversed(examples)}
    seen_order = tuple(dict.fromkeys(ex.example_id for ex in examples))
    unique = tuple(first_by_id[ex_id] for ex_id in seen_order)
    warnings = tuple(
        DuplicateWarning(first_by_id[ex_id].input_text[:_PREVIEW_CHARS], counts[ex_id])
        for ex_id in seen_order
        if counts[ex_id] > 1
    )
    return unique, warnings


def _split_sizes(n: int, ratios: SplitRatios) -> tuple[int, int, int]:
    """Largest-remainder allocation: disjoint, exhaustive, each split non-empty
    (callers guarantee n >= _MIN_EXAMPLES)."""
    raw = (n * ratios.dev, n * ratios.val, n * ratios.test)
    floors = tuple(max(1, math.floor(x)) for x in raw)
    delta = n - sum(floors)
    by_frac = sorted(range(3), key=lambda i: raw[i] - math.floor(raw[i]), reverse=True)
    bumped = tuple(floors[i] + (1 if delta > 0 and i in by_frac[:delta] else 0) for i in range(3))
    # If the minimum-1 bumps overshot (tiny n), take the excess from the largest split.
    excess = sum(bumped) - n
    largest = max(range(3), key=lambda i: bumped[i])
    sizes = tuple(bumped[i] - (excess if i == largest else 0) for i in range(3))
    return (sizes[0], sizes[1], sizes[2])


def split_examples(
    examples: tuple[Example, ...], ratios: SplitRatios, seed: int
) -> Result[Split, SplitError]:
    """Deterministically partition examples into dev/val/test.

    Guarantees: disjoint, exhaustive, stable for a given seed, each split
    non-empty. Input order does not matter (examples are sorted before the
    seeded shuffle)."""
    if abs(ratios.dev + ratios.val + ratios.test - 1.0) > 1e-9:
        return Err(BadRatios(f"ratios must sum to 1, got {ratios}"))
    if min(ratios.dev, ratios.val, ratios.test) <= 0:
        return Err(BadRatios("every split ratio must be positive"))
    if len(examples) < _MIN_EXAMPLES:
        return Err(TooFewExamples(len(examples), _MIN_EXAMPLES))

    ordered = sorted(examples, key=lambda e: e.example_id)
    # random.Random(seed) is a pure function of the seed parameter: same seed,
    # same shuffle, no ambient randomness touched.
    shuffled = random.Random(seed).sample(ordered, k=len(ordered))
    n_dev, n_val, _ = _split_sizes(len(shuffled), ratios)
    return Ok(
        Split(
            dev=tuple(DevExample(e) for e in shuffled[:n_dev]),
            val=tuple(ValExample(e) for e in shuffled[n_dev : n_dev + n_val]),
            test=tuple(TestExample(e) for e in shuffled[n_dev + n_val :]),
        )
    )


def build_manifest(
    split: Split, ratios: SplitRatios, seed: int, eval_model: str, cli_version: str
) -> SplitManifest:
    """Content-hash manifest pinning the split and the evaluating model, so a
    resume can never reshuffle examples across splits."""
    return SplitManifest(
        seed=seed,
        ratios=ratios,
        dev=tuple(_digest(d.example) for d in split.dev),
        val=tuple(_digest(v.example) for v in split.val),
        test=tuple(_digest(t.example) for t in split.test),
        eval_model=eval_model,
        cli_version=cli_version,
    )


def _digest(example: Example) -> ExampleDigest:
    return ExampleDigest(
        example.example_id, _content_hash(example.input_text, example.expected_output)
    )


def text_hash(text: str) -> str:
    """Content fingerprint for files a run must not silently drift from."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _changed_settings(stored: RunConfig, current: RunConfig) -> tuple[str, ...]:
    """Names of the config settings that differ, coarsest-safe-first."""
    pairs: tuple[tuple[str, object, object], ...] = (
        ("loop.max_loops", stored.loop.max_loops, current.loop.max_loops),
        (
            "loop.executors_per_loop",
            stored.loop.executors_per_loop,
            current.loop.executors_per_loop,
        ),
        (
            "loop.dev_examples_in_prompt",
            stored.loop.dev_examples_in_prompt,
            current.loop.dev_examples_in_prompt,
        ),
        (
            "loop.max_consecutive_eval_failures",
            stored.loop.max_consecutive_eval_failures,
            current.loop.max_consecutive_eval_failures,
        ),
        (
            "loop.strategy_full_detail_loops",
            stored.loop.strategy_full_detail_loops,
            current.loop.strategy_full_detail_loops,
        ),
        ("loop.eval_concurrency", stored.loop.eval_concurrency, current.loop.eval_concurrency),
        ("validation", stored.validation, current.validation),
        ("agents.timeout_s", stored.agents.timeout_s, current.agents.timeout_s),
        ("agents.max_cost_usd", stored.agents.max_cost_usd, current.agents.max_cost_usd),
    )
    return tuple(name for name, old, new in pairs if old != new)


def _blocking_config_changes(stored: RunConfig, current: RunConfig) -> tuple[str, ...]:
    """Settings whose change makes earlier scores incomparable with later ones."""
    pairs: tuple[tuple[str, object, object], ...] = (
        ("task", stored.task, current.task),
        ("split", stored.split, current.split),
        ("checks", stored.checks, current.checks),
        ("agents.model", stored.agents.model, current.agents.model),
        ("agents.extra_args", stored.agents.extra_args, current.agents.extra_args),
    )
    return tuple(name for name, old, new in pairs if old != new)


def resume_findings(
    stored_manifest: SplitManifest,
    current_manifest: SplitManifest,
    stored_config: RunConfig,
    current_config: RunConfig,
    stored_task_hash: Option[str],
    current_task_hash: str,
) -> tuple[ResumeFinding, ...]:
    """Everything that differs between the run on disk and the project now.

    Blocked: anything that would make scores from before and after the resume
    incomparable (split membership/content, the task, the checks, the
    evaluating model or its CLI arguments). Notice: harmless differences —
    the claude CLI binary version, or budget/cadence knobs such as raising
    max_loops to extend a run."""
    split_same = (
        stored_manifest.dev == current_manifest.dev
        and stored_manifest.val == current_manifest.val
        and stored_manifest.test == current_manifest.test
    )
    split_finding: tuple[ResumeFinding, ...] = (
        ()
        if split_same
        else (
            ResumeBlocked(
                "the examples file or split settings changed since this run started; "
                "resuming would mix examples across the dev/validation/test splits"
            ),
        )
    )
    task_finding: tuple[ResumeFinding, ...]
    match stored_task_hash:
        case Some(stored_hash) if stored_hash != current_task_hash:
            task_finding = (ResumeBlocked("the task description changed since this run started"),)
        case Some(_):
            task_finding = ()
        case Nothing():
            task_finding = (
                ResumeNotice(
                    "this run predates task fingerprinting; cannot verify that the task "
                    "description is unchanged"
                ),
            )
    blocking = _blocking_config_changes(stored_config, current_config)
    config_block: tuple[ResumeFinding, ...] = (
        (
            ResumeBlocked(
                "rigorloop.toml changed in settings that define the evaluation: "
                + ", ".join(blocking)
            ),
        )
        if blocking
        else ()
    )
    harmless = _changed_settings(stored_config, current_config)
    config_notice: tuple[ResumeFinding, ...] = (
        (ResumeNotice("continuing with changed settings: " + ", ".join(harmless)),)
        if harmless
        else ()
    )
    version_notice: tuple[ResumeFinding, ...] = (
        (
            ResumeNotice(
                f"claude CLI version changed from {stored_manifest.cli_version} to "
                f"{current_manifest.cli_version}; both are recorded in the report"
            ),
        )
        if stored_manifest.cli_version != current_manifest.cli_version
        else ()
    )
    return (*split_finding, *task_finding, *config_block, *config_notice, *version_notice)


def manifest_matches(manifest: SplitManifest, split: Split) -> bool:
    """True iff the split's membership and contents match the manifest exactly."""
    return (
        manifest.dev == tuple(_digest(d.example) for d in split.dev)
        and manifest.val == tuple(_digest(v.example) for v in split.val)
        and manifest.test == tuple(_digest(t.example) for t in split.test)
    )


def power_warnings(split: Split, threshold: float = 0.10) -> tuple[PowerWarning, ...]:
    """Warn when a split is too small to pin down a pass rate. Half-width is
    the worst-case (p=0.5) 95% margin ~1.96*sqrt(.25/n) of ONE pass rate; the
    smallest reliably detectable difference between two candidates is larger
    still, so the message says so instead of quoting the half-width as a
    detectable difference."""
    sizes = (("dev", len(split.dev)), ("validation", len(split.val)), ("test", len(split.test)))
    widths = tuple((name, n, 1.96 * math.sqrt(0.25 / n)) for name, n in sizes)
    return tuple(
        PowerWarning(
            split_name=name,
            n=n,
            half_width=hw,
            message=(
                f"{name} set of {n} examples pins a pass rate down only to about "
                f"±{round(hw * 100)} points (95% interval, worst case); differences "
                "between candidates smaller than that are generally indistinguishable "
                "from noise"
            ),
        )
        for name, n, hw in widths
        if hw > threshold
    )
