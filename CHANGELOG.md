# Changelog

All notable changes to this project are documented in this file, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[SemVer](https://semver.org/) (`0.x`: minor = features/breaking, patch = fixes).

## [Unreleased]

## [0.3.0] - 2026-11-29

### Breaking

- **Unknown keys in `rigorloop.toml` are now an error**, with a "did you mean"
  suggestion (`unknown key 'validation.max_peek' (did you mean
  'validation.max_peeks'?)`). Previously a typo silently fell back to the
  default. Non-table values for a section (e.g. `loop = 3`), negative
  `atol`/`rtol`, a negative `split.seed`, and invalid `regex_match` patterns
  are also rejected at `check` time.
- **The validation progress rule changed.** A challenger now counts as an
  improvement (for the plateau/patience rule) when the posterior probability
  that it truly beats the champion — a paired Bayesian sign test on the
  discordant validation examples — reaches the new
  `validation.improvement_probability` (default 0.9: e.g. 3 more passes than
  the champion with no regressions). The exact McNemar p < 0.05 gate it
  replaces needed 6+ one-sided wins, so on a 20-example validation set even a
  60% → 85% jump did not count and the plateau rule stopped runs that were
  still improving. Raise `improvement_probability` for a stricter rule.
- Default model is now `claude-sonnet-5-5` (was `claude-sonnet-5`).
- Agent calls pass an explicit `--system-prompt` (replacing Claude Code's
  default system prompt) instead of `--append-system-prompt`, plus
  `--no-session-persistence` and `--strict-mcp-config`, from an empty temporary
  working directory. Skill/guidance scores from earlier versions are not
  directly comparable.
- Run IDs gain a random suffix (`20261129-101500-a1b2c3`); starting a run never
  reuses an existing run directory.
- `rigorloop init` scaffolds 72 examples (every person in every template) so
  the toy project's validation split can register progress, and no longer
  sets `target_pass_rate = 0.95`, which a 5-example validation set could never
  reach (a perfect score's lower bound is n/(n + 3.84); 0.95 needs ≥ 73).

### Added

- `rigorloop check` reports **decision-rule warnings**: a validation set too
  small for the progress rule to register realistic gains, and a
  `target_pass_rate` the Wilson lower bound can never clear (with the
  validation size that would be needed).
- `agents.max_cost_usd`: stop between loops once the spend the claude CLI
  reports (`total_cost_usd`) reaches the cap (new `spend_cap_reached` stop
  reason). The report shows cumulative agent calls and spend, carried across
  resumes.
- `agents.extra_args`: extra flags appended to every `claude` call (e.g.
  `["--bare"]` for API-key users who want no user-level configuration loaded).
- `loop.eval_concurrency` (default 4): examples are evaluated in parallel per
  candidate, with exactly the results and abort point of a sequential pass.
- Preflight: `rigorloop run` refuses to start (before creating a run
  directory) when `claude --version` fails; `check` warns.
- The report records the agent model and every claude CLI version that worked
  on the run.
- CI typechecks on Python 3.12, 3.13 and 3.14.

### Fixed

- **Holdout isolation at execution time.** Candidate scripts ran next to the
  run directory, so a script that searched its own location for
  `splits/test.jsonl` scored 100% on an unlearnable task. Scripts now run from
  a copy in an empty temp directory, in Python's isolated mode, with a minimal
  environment (no API keys or project paths), a timeout that kills the whole
  process group (grandchildren included), and a byte cap on output enforced
  while running (a script printing forever is cut off instead of exhausting
  memory). Invalid UTF-8 output is a clean failure instead of a crash.
- **`json_equality` treated `true` as equal to `1`** (and `false` to `0`).
  Numbers now compare by exact decimal value and never equal booleans.
- **LLM-judge errors were dropped from the vote**: one pass and two failed
  judge calls counted as a 1/1 pass. Failed calls now stay in the denominator;
  a vote they could have swung is reported as Errored (undetermined).
- **Resume refused after any claude CLI update**, with a message blaming the
  examples file. A CLI upgrade is now a recorded notice; resume still refuses,
  naming the reason, when the split, the task description, the checks, the
  model or its CLI arguments changed. Budget knobs (e.g. raising `max_loops`)
  may change on resume. Runs started with 0.2.x can be resumed.
- **A crash during finalization could evaluate the test set twice** (and
  re-select the winner). The winner is now committed (`final/winner.json`)
  before the test evaluation, and `final/test_results.json` is written as soon
  as it completes; a resume continues from whichever step was reached.
- Executor replies with prose after the closing ```` ``` ```` fence were
  rejected, wasting the reformat retry. The closing fence is now the last bare
  fence line, and trailing text is ignored.
- `custom_python` checks resolved `script_path` against the current working
  directory instead of the project directory; they now resolve against (and
  run in) the project directory, and a missing script fails `check` up front.
- Persisted state is written atomically; unknown stop reasons and solution
  kinds in persisted files are reported as corruption instead of silently
  decoding as defaults.
- Transport failures are retried twice with backoff (5 s, 20 s) instead of
  once immediately; timeouts are still never retried.
- Power warnings no longer claim a split "can only distinguish differences
  of ±N points": the figure is the precision of a single pass rate, and the
  message now says so.
- `mypy` failed on Python 3.13+ in `cli.py` (generic variance under dataclass
  `__replace__`).

### Removed

- `scoring_calcs.bootstrap_ci` (unused).

## [0.2.0] - 2026-07-10

### Changed

- **Validation now steers the search, not just final selection.** Previously
  the raw dev leaderboard chose both the artifact each loop refined and the
  only candidate ever validated, so an overfit dev leader could monopolize the
  run while a better generalizer was never measured on validation:
  - The base artifact for refinement (`base_on_champion`) and the strategy
    prompt's primary "champion" are now the **validation champion** once any
    candidate has been validated (the dev leader before that). A diverging dev
    leader is still shown, as a clearly labeled diagnostic line with an
    overfit warning — aggregate scores only, never its content.
  - Each validation checkpoint evaluates a **precommitted cohort** (new
    `validation.cohort_size` knob, default 2): the top unvalidated candidates
    by dev score, with the last slot reserved for the best unvalidated
    candidate not built on the champion (approach diversity). `max_peeks` now
    budgets individual candidate evaluations, and an already-validated dev
    leader no longer stalls validation of newer candidates.
  - Within the McNemar noise band, champion selection tie-breaks on the
    validation pass rate instead of the dev pass rate (dev is the one metric
    under direct selection pressure). Significant wins still gate the
    plateau/patience rule, which now counts checkpoint loops rather than
    individual cohort evaluations.
  - `target_pass_rate` early stopping requires the validation score's Wilson
    lower confidence bound to clear the target, not the raw point estimate.
  - Per-candidate dev failure samples are persisted
    (`failure_samples.json` in each candidate directory) and the champion's
    are reloaded every loop, so the strategy agent keeps concrete
    counterexamples across non-improving loops and `--resume`.
  - The report's selection-bias caveat now states that validation both steered
    the search and selected the winner (the untouched test set remains the
    honest number).

## [0.1.1] - 2026-07-09

Documentation and repository-hygiene only; no changes to the `rigorloop`
package or its behavior.

### Added

- `AGENTS.md`: an orientation guide for coding agents, describing the package,
  the functional-core / imperative-shell architecture (pointing at
  `CODING_STYLE.md` as the binding rules), and a full annotated folder tree.

### Changed

- `CONTRIBUTING.md`: expanded the maintainer *Releases* section to document the
  tag-driven flow — `hatch-vcs` derives the version from the `vX.Y.Z` tag (no
  file to bump), the `[Unreleased]` → `[X.Y.Z]` changelog promotion, OIDC
  Trusted Publishing, prerelease/TestPyPI rehearsal, and the "publish a tag
  exactly once, fix forward" rule.

### Removed

- Internal planning docs `PLAN.md`, `PACKAGING_PLAN.md`, and `CLAUDE.md` removed
  from the repository (superseded by the shipped implementation and the
  README/CONTRIBUTING docs).

## [0.1.0] - 2026-07-08

### Added

- Initial implementation of the full RigorLoop protocol:
  - `rigorloop init | check | run | report` CLI.
  - Deterministic dev/validation/test splitting with content-hash manifests,
    exact-duplicate collapsing, and statistical power warnings.
  - Strategy agent / executor agent loop over the `claude` CLI (headless,
    tool-less), with strict output contracts, reformat retries, and a
    fallback path for malformed strategy replies.
  - Checks: exact/normalized/JSON/regex/numeric matching, custom Python
    checkers, and n-sample majority-vote LLM judges.
  - Statistics: Wilson intervals, seeded bootstrap CIs, exact McNemar paired
    tests; CI-band-gated champion selection, budgeted validation peeks, and
    a one-shot final test evaluation with a selection-bias caveat in the
    report.
  - Solution kinds: executable Python scripts, agent skills (SKILL.md), and
    guidance markdown (AGENTS.md/CLAUDE.md style).
  - Resumable run directories (`runs/<run_id>/`) with split-drift protection.
  - Type-level and test-level leakage guards keeping holdout data out of all
    agent-context prompts.
