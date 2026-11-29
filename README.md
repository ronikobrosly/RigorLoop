<p align="center">
  <img src="logo.webp" alt="RigorLoop logo" width="800">
</p>

# RigorLoop

A statistically-sound agentic loop-engineering framework. You give it a task description,
a pile of gold-standard input/output examples, and a set of checks; it runs
agentic loops (a strategy agent directing concurrent executor agents) that
iteratively build and refine a solution — and it evaluates that solution the
way a careful data scientist would: on a strict **dev / validation / test**
split, so the score you see at the end is one you can actually trust.

The solution it produces is a portable artifact you can take away and use
without RigorLoop:

- an **executable Python script** (reads your input on stdin, writes the output),
- an **agent skill** (a `SKILL.md`-style document, e.g. for Claude Skills), or
- a **guidance file** (an `AGENTS.md`/`CLAUDE.md`-style document for coding agents).

## When to use it (and when not to)

Use RigorLoop for **data-science-like transformation tasks**: you have many
representative examples of messy inputs (structured or unstructured text) and
the structured outputs you want, and you need a solution that generalizes to
*new* inputs — extraction, normalization, classification-with-output-format,
reformatting, tagging.

Do **not** use it to generate a simple deterministic script that just needs to
pass a handful of fixed unit tests — a single coding-agent session does that
job better. RigorLoop's machinery (splits, confidence intervals, budgeted
validation peeks) only pays off when overfitting is a real risk.

## Requirements

- **Python ≥ 3.12** on Linux or macOS (Windows is not supported in v1)
- The **[claude CLI](https://claude.com/claude-code)** installed and
  authenticated (`claude --version` should work; `rigorloop run` checks it
  before spending anything) — agents are invoked headless and tool-less via
  `claude -p`
- **Examples: the more, the better.** RigorLoop will run with a couple dozen,
  but it will warn you plainly about what small sets can and cannot prove
  (with ~30 examples, a validation set of 6 pins a pass rate down only to
  about ±40 points, and a challenger must win 3 of its 6 examples outright to
  count as progress). Aim for 100+ if you can.
- A budget: every loop spends real model calls. `rigorloop check` estimates
  the call count before you commit (skill/guidance artifacts cost far more to
  evaluate than scripts, because *evaluating* each example is itself a model
  call).

## Install

```bash
pip install rigorloop
```

## Quickstart

```bash
mkdir my-task && cd my-task
rigorloop init      # scaffolds rigorloop.toml, task.md, examples.jsonl (a toy dataset)
# 1. Describe your task in task.md
# 2. Replace examples.jsonl with your real examples
# 3. Adjust rigorloop.toml (solution kind, checks, budgets)
rigorloop check     # validates everything, prints split sizes, warnings, and
                    # the agent-call budget estimate — spends no tokens
rigorloop run       # runs the loops; artifacts land in runs/<run_id>/
```

When the run finishes you get, under `runs/<run_id>/final/`:

- **the solution** (`solution.py`, `SKILL.md`, or `GUIDANCE.md`) — copy it out
  and use it anywhere;
- **`report.md`** — pass rates with 95% confidence intervals on all three
  splits, per-check breakdowns, the loop history, and honest caveats about
  what the numbers mean;
- `test_results.json` — the same, machine-readable.

A run that stops midway (crash, Ctrl-C) can be continued with
`rigorloop run --resume <run_id>`, and `rigorloop report <run_id>` re-renders
the report of a finished run.

## What you provide

**`task.md`** — a plain-language description of the transformation, written
for the agent that will build the solution. Say what the inputs look like,
what the outputs must look like, and any rules that matter.

**`examples.jsonl`** — one JSON object per line:

```jsonl
{"input": "Name: Ada Lovelace\nEmail: ada@calc.org\nCity: London", "expected_output": "{\"city\": \"London\", \"email\": \"ada@calc.org\", \"name\": \"Ada Lovelace\"}"}
```

Both fields may be strings or JSON structures (structures are canonicalized to
JSON text). These examples should be *highly representative* of the inputs
you'll see in production — the final score is only as honest as the examples
are representative.

**Checks** — one or more `[[checks]]` blocks in `rigorloop.toml`. An example
passes only if **every** check passes:

| `type` | What it verifies | Options (defaults) |
|---|---|---|
| `exact_match` | output equals the expected output | — |
| `normalized_match` | equal after normalization | `lowercase`, `strip`, `collapse_whitespace` (all `true`) |
| `json_equality` | output parses to the same JSON value | — |
| `regex_match` | output contains a match | `pattern` (required) |
| `numeric_tolerance` | output is a number within tolerance | `atol`, `rtol` (`1e-6`) |
| `custom_python` | your own checker script passes | `script_path` (required); gets JSON on stdin, exit 0 = pass, 1 = fail |
| `llm_judge` | a model judges the output against a rubric | `rubric` (required), `n_samples` (3), `pass_threshold` (0.5) |

## The knobs (`rigorloop.toml`)

Everything has a sensible default; a minimal config is just the `[task]`
section and one check.

```toml
[task]
description_file = "task.md"
solution_kind    = "script"        # script | skill | guidance
examples_file    = "examples.jsonl"

[split]
ratios = [0.6, 0.2, 0.2]           # dev / validation / test
seed   = 17                        # same seed => same split, always

[loop]
max_loops              = 12        # hard cap on strategy loops
executors_per_loop     = 4         # concurrent solution builders per loop
dev_examples_in_prompt = 30        # examples each builder sees (resampled per loop)
eval_concurrency       = 4         # examples evaluated in parallel per candidate

[validation]
val_every        = 3               # scheduled validation checkpoint cadence
max_peeks        = 10              # total candidate validation evaluations per run
cohort_size      = 2               # candidates validated per checkpoint: top dev
                                   # scorers + one diverse (non-champion-based) slot
patience         = 2               # checkpoint loops without credible improvement => stop
improvement_probability = 0.9      # posterior P(challenger truly better) needed to
                                   # count as progress (see "How it stays honest")
# target_pass_rate = 0.9           # optional: stop early once the validation score's
                                   # 95% LOWER bound clears this (0.95 needs >= 73
                                   # validation examples; `check` warns if unreachable)

[agents]
model        = "claude-sonnet-5-5" # model for all agent roles
timeout_s    = 300
# max_cost_usd = 20.0              # stop between loops once CLI-reported spend reaches this
# extra_args   = ["--bare"]        # appended to every `claude` call (see below)

[[checks]]
type = "json_equality"
```

The knobs that matter most in practice:

- **`solution_kind`** — also sets the evaluation cost model: scripts are
  executed locally (cheap); skills/guidance are evaluated by running a model
  per example (expensive — check the budget estimate).
- **`max_loops` × `executors_per_loop`** — your primary cost lever.
- **`max_peeks` / `cohort_size` / `patience`** — how many candidate evaluations
  the loop may spend on the validation set, how many candidates each checkpoint
  compares, and how long the loop tolerates no credible improvement before
  stopping. For expensive artifact kinds (skill/guidance), every validation
  evaluation is a model call per example — keep `cohort_size` small and watch
  the budget estimate.
- **`max_cost_usd`** — a spend cap, using the cost the claude CLI reports per
  call. It is checked between loops, so a run can overshoot by up to one
  loop's spend.
- **`seed`** — makes the split reproducible; changing it reshuffles which
  examples land in the holdout.

Unknown keys are an error (with a "did you mean" hint), so a typo such as
`max_peek` can never silently fall back to a default.

## How it stays honest

- Your examples are split once, up front; the split, the task description and
  the evaluation-defining config (checks, model, split settings) are
  fingerprinted, so a resumed run refuses to continue if any of them changed.
  Budget knobs such as `max_loops` may change on resume (to extend a run),
  and a claude CLI upgrade between sessions is recorded, not fatal.
- The building agents only ever see **dev** examples. Validation scores reach
  the strategy agent only as aggregates; test examples reach no agent, ever.
- The artifact each loop refines is the **validation champion** — the
  candidate with the best evidence of generalizing — not the raw dev leader.
  Each checkpoint validates a precommitted cohort (the top unvalidated dev
  candidates plus one diverse alternative not built on the champion), so a
  candidate that is slightly worse on dev but generalizes better still gets
  discovered. The dev leaderboard is a diagnostic, not a selection rule.
- "Improved" always means *credibly better on paired validation evidence*,
  not just a higher number — so the loop doesn't chase luck. A challenger
  displaces the champion as progress only when the posterior probability that
  it is truly better (a paired Bayesian sign test on the examples where the
  two disagree) reaches `improvement_probability` (default 0.9: e.g. 3 more
  validation passes than the champion with no regressions). Earlier versions
  required an exact McNemar test at p < 0.05, which needs six or more
  one-sided wins — on a 20-example validation set even a 60% → 85% jump didn't
  count, so the plateau rule ended runs that were still improving. The
  posterior rule is deliberately more permissive; the cost of a wrongly
  counted improvement is only a longer search, because the final number comes
  from the untouched test set. Early stopping on `target_pass_rate` requires
  the validation score's *lower confidence bound* to clear the target, not a
  lucky point estimate. `rigorloop check` warns when your validation set is
  too small for either rule to work.
- The validation set (capped, counted peeks) steers the search and picks the
  winner — which is ordinary model selection, but it means the winner's
  validation score is optimistically biased. That is exactly what the **test
  set** is for: it is evaluated **exactly once**, at the very end, and that is
  the number to report.

## ⚠️ The final test set is only honest once

RigorLoop holds out a final test set and evaluates the winning solution on it **exactly once per run**. That guarantee cannot protect you from yourself *across* runs: if you look at the test score, tweak your task description or checks, and re-run on the same examples file, the "held-out" test set is no longer unseen. After a few such iterations it has effectively become a second validation set, and its scores will be optimistically biased.

If you iterate after seeing a test result, treat that test set as spent — supply fresh, never-before-used examples for the next run's holdout.

Related caveat: RigorLoop deduplicates *exact* duplicate inputs before splitting, but near-duplicates (the same example lightly reworded) can still straddle the dev/test boundary and quietly inflate test scores. If your dataset may contain near-duplicates, deduplicate it yourself before handing it to RigorLoop.

## Other things worth knowing

- **RigorLoop runs generated code on your machine.** Each candidate script
  runs from a copy in a fresh, empty temp directory (never next to the run's
  split files), in Python's isolated mode, with a minimal environment, a hard
  timeout that kills its whole process group, and a byte cap on output —
  guardrails, not a security boundary. A determined script can still read
  any file your user can. Run inside a container/VM if that worries you. See
  `SECURITY.md`. `custom_python` checks are your own code: they run with the
  project directory as their working directory, and `script_path` is
  resolved relative to it.
- **How agents are invoked.** Every call is `claude -p` with tools disabled,
  JSON output, an explicit `--system-prompt` that *replaces* Claude Code's
  default one, `--no-session-persistence`, `--strict-mcp-config` (no MCP
  servers), and a throwaway empty working directory, so your project's
  `CLAUDE.md` and settings never reach the agents. Your user-level Claude Code
  configuration can still apply; if you authenticate with an API key, set
  `extra_args = ["--bare"]` in `[agents]` for a fully minimal context.
  Transport failures are retried twice with backoff; timeouts are not.
- Your task description and dev examples are sent to the model; validation
  and test examples are embedded one at a time in evaluation calls. Don't
  include data that must not leave your machine.
- Skill/guidance scores are conditional on the evaluating model (pinned in
  the run manifest) and are measured tool-less; transfer to tool-using agents
  in the wild is weaker, and the report says so.

## Example

A complete toy project (contact-card text → JSON) lives in
[`examples/contact-cards/`](examples/contact-cards/) — it is exactly what
`rigorloop init` scaffolds.


## FAQ

### When should I use this?

When all three of these are true:

1. **The task is a transformation with a checkable right answer** — messy
   text in, structured output out (extraction, normalization, tagging,
   classification-with-a-format) — and "correct" can be expressed as checks.
2. **You have, or can collect, a real pile of gold examples** — dozens at
   minimum, ideally 100+ — that are representative of the inputs you'll see
   in production.
3. **What you care about is performance on *new* inputs**, and you need a
   score you can quote without an asterisk.

If any of these is false, don't reach for RigorLoop. No examples means there
is nothing to split and nothing to measure honestly. And if the goal is a
deterministic script that passes a fixed handful of unit tests, a single
coding-agent session is cheaper and better — see
[When to use it (and when not to)](#when-to-use-it-and-when-not-to).

### Can't standalone frontier agents do this? Why should I use this?

A frontier agent can absolutely write the solution — RigorLoop's executors
*are* frontier agents doing exactly that. What a standalone session can't
give you is a score you can trust. Hand an agent your examples and ask it to
iterate until things pass, and it grades its own homework: "98% accurate"
means 98% on the very examples it tuned against, which says little about the
next thousand inputs. There is no held-out data, no accounting of how many
times it peeked, and no way to tell a real improvement from a lucky one.

RigorLoop is the harness around those agents that supplies the missing
discipline:

- **a dev / validation / test split**, enforced up front — building agents
  only ever see dev examples, and the test set is scored exactly once, at
  the end;
- **statistics instead of vibes** — confidence intervals on every score,
  paired evidence so "improved" means credibly better, not luckier, and a counted,
  capped budget of validation peeks;
- **search instead of one shot** — a strategy agent directing concurrent
  executors across many loops, keeping the candidate with the best evidence
  of *generalizing* rather than the one that got luckiest on dev.

You could rebuild all of that by hand around a chat session. RigorLoop is
that machinery, prebuilt and honest by construction.

### What do I do if the solution the loop converges to still isn't accurate enough?

First, believe the number — that's the point of the tool. An honest 74% is
worth more than the inflated score a self-graded loop would have reported,
because it tells you the problem isn't solved yet. Then work through this
list, roughly cheapest first:

1. **Read `report.md`.** The per-check breakdown and loop history usually
   show *how* it fails: one check dominating the failures, scores plateauing
   after a couple of loops, or confidence intervals so wide the run couldn't
   tell candidates apart.
2. **Check your checks.** An `exact_match` where you meant
   `normalized_match` or `json_equality`, or a vague `llm_judge` rubric, can
   make a good solution look bad.
3. **Sharpen `task.md`.** Failing examples often reveal rules and edge cases
   the description never stated. Spell them out.
4. **Add more — and more representative — examples.** Small sets cap what
   the loop can even detect (heed the power warnings from
   `rigorloop check`), and noisy labels cap the ceiling no solution can
   exceed.
5. **Raise the budget.** More `max_loops`, `executors_per_loop`, and
   `max_peeks` buy a wider search; a stronger model in `[agents]` buys
   better builders.
6. **Reconsider `solution_kind`.** A deterministic script may be too rigid
   for a fuzzy task; a `skill` or `guidance` artifact puts a model in the
   loop at inference time (at a much higher evaluation cost).
7. **Decompose the task.** Two simple transformations chained often beat one
   complicated one.

One caution: the moment you iterate *after* seeing a test score, that test
set is spent — bring fresh, never-before-used examples for the next run's
holdout (see "The final test set is only honest once" above).

## Contributing & development

See [`CONTRIBUTING.md`](CONTRIBUTING.md) and the (strict) coding rules in
[`CODING_STYLE.md`](CODING_STYLE.md). The original design and packaging plans
are archived in [`stale_markdowns/`](stale_markdowns/) for history; the code
and this README are the source of truth.

## License

MIT — see [`LICENSE`](LICENSE).
