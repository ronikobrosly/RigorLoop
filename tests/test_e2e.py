"""End-to-end runs with fake agents: a full multi-loop protocol (strategy
turns, executor fan-out, dev scoring, validation checkpoints, finalization)
executing in-process with deterministic assertions on the artifacts."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from rigorloop.core import dataset_calcs
from rigorloop.core.strategy_calcs import initial_state
from rigorloop.core.types import (
    NOTHING,
    AgentCallError,
    AgentTextRequest,
    CallFailed,
    Err,
    Ok,
    Result,
    Some,
    SplitRatios,
)
from rigorloop.shell import io_actions
from rigorloop.shell.cli import execute_run
from tests.conftest import (
    BASE_CONFIG,
    Recorder,
    is_eval_request,
    loops_completed_in,
    make_project,
    scripted_agent,
    solution_block,
    strategy_reply,
    toy_examples,
)

pytestmark = pytest.mark.e2e


def run_project(tmp_path: Path, recorder: Recorder, config_text: str = BASE_CONFIG) -> int:
    project = make_project(tmp_path, config_text)
    return execute_run(project, tmp_path, recorder.deps(), NOTHING)


class TestFullScriptRun:
    def test_run_finalizes_with_the_strong_candidate(
        self, tmp_path: Path, recorder: Recorder
    ) -> None:
        exit_code = run_project(tmp_path, recorder)
        assert exit_code == 0

        run_path = tmp_path / "runs" / "run-test"
        report = (run_path / "final" / "report.md").read_text()
        results = json.loads((run_path / "final" / "test_results.json").read_text())
        assert results["winner"]["candidate_id"] == "cand-L2-d1"
        assert results["test_score"]["pass_rate"] == 1.0
        assert "loop budget exhausted" in report
        assert (run_path / "final" / "solution.py").read_text().startswith("# MODE=UPPER")
        assert (run_path / "manifest.json").is_file()
        assert (run_path / "splits" / "test.jsonl").is_file()
        assert (run_path / "leaderboard.json").is_file()

    def test_test_set_is_evaluated_exactly_once(self, tmp_path: Path, recorder: Recorder) -> None:
        run_project(tmp_path, recorder)
        run_path = tmp_path / "runs" / "run-test"
        test_lines = (run_path / "splits" / "test.jsonl").read_text().splitlines()
        test_inputs = {json.loads(line)["input"] for line in test_lines}
        executions = Counter(recorder.script_inputs)
        for test_input in test_inputs:
            assert executions[test_input] == 1, "test example must be read exactly once"

    def test_val_set_only_touched_at_checkpoints(self, tmp_path: Path, recorder: Recorder) -> None:
        run_project(tmp_path, recorder)
        run_path = tmp_path / "runs" / "run-test"
        state = json.loads((run_path / "state.json").read_text())
        val_lines = (run_path / "splits" / "val.jsonl").read_text().splitlines()
        val_inputs = {json.loads(line)["input"] for line in val_lines}
        executions = Counter(recorder.script_inputs)
        peeks = state["peeks_used"]
        assert peeks >= 1
        for val_input in val_inputs:
            assert executions[val_input] <= peeks

    def test_strategy_log_and_loop_artifacts(self, tmp_path: Path, recorder: Recorder) -> None:
        run_project(tmp_path, recorder)
        run_path = tmp_path / "runs" / "run-test"
        log_lines = (run_path / "strategy_log.jsonl").read_text().splitlines()
        assert len(log_lines) == 4  # max_loops
        loop1 = run_path / "loops" / "1"
        assert (loop1 / "strategy_prompt.md").is_file()
        assert (loop1 / "strategy_reply.md").is_file()
        assert (loop1 / "candidates" / "cand-L1-d1" / "solution.py").is_file()
        assert (loop1 / "candidates" / "cand-L1-d1" / "scores.json").is_file()
        assert (loop1 / "candidates" / "cand-L1-d1" / "outputs.jsonl").is_file()


@dataclass(frozen=True, slots=True)
class SteeringScenario:
    """A deterministic overfit-vs-generalizer setup: candidate A aces dev but
    fails half of validation (and half of test); candidate B drops one dev
    example but generalizes perfectly."""

    agent: Callable[[AgentTextRequest], Result[str, AgentCallError]]
    overfit_content: str
    general_content: str


def make_steering_scenario() -> SteeringScenario:
    split = dataset_calcs.split_examples(toy_examples(), SplitRatios(0.6, 0.2, 0.2), seed=17)
    assert isinstance(split, Ok)
    val_inputs = tuple(v.example.input_text for v in split.value.val)
    test_inputs = tuple(t.example.input_text for t in split.value.test)
    dev_inputs = tuple(d.example.input_text for d in split.value.dev)
    overfit_content = "# MODE=UPPER\n" + "\n".join(
        f"# FAIL_ON:{text}" for text in (*val_inputs[:3], *test_inputs[:3])
    )
    general_content = f"# MODE=UPPER\n# FAIL_ON:{dev_inputs[0]}"

    def agent(request: AgentTextRequest) -> Result[str, AgentCallError]:
        prompt = request.user_prompt
        if "You are the strategy agent" in prompt:
            if loops_completed_in(prompt) == 0:
                return Ok(strategy_reply(("Build OVERFIT", False), ("Build GENERAL", False)))
            return Ok(strategy_reply(("Refine the champion", True)))
        if "You are an executor agent" in prompt:
            if "Build OVERFIT" in prompt:
                return Ok(solution_block(overfit_content))
            if "Build GENERAL" in prompt:
                return Ok(solution_block(general_content))
            # Refinement directive: echo the embedded champion back unchanged.
            match = re.search(r"<current-solution>\n(.*)\n</current-solution>", prompt, re.DOTALL)
            assert match is not None, "refinement directive did not embed a base artifact"
            return Ok(solution_block(match.group(1)))
        return Err(CallFailed(f"unexpected prompt: {prompt[:80]}"))

    return SteeringScenario(agent, overfit_content, general_content)


class TestValidationSteersTheSearch:
    """The selection-dynamics guarantee: a candidate that wins raw dev but
    generalizes badly must not monopolize validation, the base artifact, or
    the final selection."""

    def test_lower_dev_generalizer_wins_validation_and_test(self, tmp_path: Path) -> None:
        scenario = make_steering_scenario()
        recorder = Recorder(agent_handler=scenario.agent)
        assert run_project(tmp_path, recorder) == 0

        run_path = tmp_path / "runs" / "run-test"
        results = json.loads((run_path / "final" / "test_results.json").read_text())
        # cand-L1-d1 is the overfit dev leader; cand-L1-d2 wins on validation.
        assert results["winner"]["candidate_id"] == "cand-L1-d2"
        assert results["test_score"]["pass_rate"] == 1.0
        state = json.loads((run_path / "state.json").read_text())
        leaderboard_first = state["leaderboard"][0]
        assert leaderboard_first["candidate_id"] == "cand-L1-d1"  # still the raw dev leader

    def test_overfit_dev_leader_is_validated_but_not_the_base_artifact(
        self, tmp_path: Path
    ) -> None:
        scenario = make_steering_scenario()
        recorder = Recorder(agent_handler=scenario.agent)
        assert run_project(tmp_path, recorder) == 0

        # Loop 1's cohort validated BOTH candidates, dev leader included.
        run_path = tmp_path / "runs" / "run-test"
        state = json.loads((run_path / "state.json").read_text())
        loop1_checkpoints = [c for c in state["checkpoints"] if c["loop_index"] == 1]
        assert {c["candidate_id"] for c in loop1_checkpoints} == {"cand-L1-d1", "cand-L1-d2"}

        # Every refinement directive embedded the validation champion's
        # artifact, never the overfit dev leader's.
        refinement_prompts = [
            r.user_prompt
            for r in recorder.agent_requests
            if "You are an executor agent" in r.user_prompt
            and "<current-solution>" in r.user_prompt
        ]
        assert refinement_prompts
        for prompt in refinement_prompts:
            assert scenario.general_content in prompt
            assert scenario.overfit_content not in prompt

    def test_strategy_prompt_labels_champion_and_diagnostic_dev_leader(
        self, tmp_path: Path
    ) -> None:
        scenario = make_steering_scenario()
        recorder = Recorder(agent_handler=scenario.agent)
        assert run_project(tmp_path, recorder) == 0

        loop2_prompt = (
            tmp_path / "runs" / "run-test" / "loops" / "2" / "strategy_prompt.md"
        ).read_text()
        assert "champion by validation score" in loop2_prompt
        assert scenario.general_content in loop2_prompt
        assert scenario.overfit_content not in loop2_prompt
        assert "# Diagnostic dev leader\ncand-L1-d1" in loop2_prompt
        assert "likely overfit" in loop2_prompt  # dev 100% vs validation 50%

    def test_champion_failure_samples_survive_non_improving_loops(self, tmp_path: Path) -> None:
        """The champion came from loop 1; later loops must still show its
        concrete dev failures to the strategy agent."""
        scenario = make_steering_scenario()
        recorder = Recorder(agent_handler=scenario.agent)
        assert run_project(tmp_path, recorder) == 0

        run_path = tmp_path / "runs" / "run-test"
        last_loop = max(int(p.name) for p in (run_path / "loops").iterdir() if p.name.isdigit())
        assert last_loop >= 3
        final_prompt = (run_path / "loops" / str(last_loop) / "strategy_prompt.md").read_text()
        assert "WRONG OUTPUT" in final_prompt  # the champion's failing dev example
        assert "(none collected)" not in final_prompt


class TestStrategyStop:
    def test_strategy_requested_stop(self, tmp_path: Path) -> None:
        def stopping_agent(request: AgentTextRequest) -> Result[str, AgentCallError]:
            prompt = request.user_prompt
            if "You are the strategy agent" in prompt:
                if loops_completed_in(prompt) >= 2:
                    return Ok('{"action": "stop", "reason": "no more ideas"}')
                return Ok(strategy_reply(("Build MODE=UPPER", False)))
            return scripted_agent(request)

        recorder = Recorder(agent_handler=stopping_agent)
        assert run_project(tmp_path, recorder) == 0
        results = json.loads(
            (tmp_path / "runs" / "run-test" / "final" / "test_results.json").read_text()
        )
        assert results["stop_reason"]["type"] == "strategy_requested_stop"
        assert results["stop_reason"]["reason"] == "no more ideas"


class TestMalformedRepliesAreSurvivable:
    def test_malformed_strategy_reply_uses_fallback_then_recovers(self, tmp_path: Path) -> None:
        def flaky_strategy(request: AgentTextRequest) -> Result[str, AgentCallError]:
            prompt = request.user_prompt
            if "You are the strategy agent" in prompt:
                if loops_completed_in(prompt) == 0:
                    return Ok("utter garbage, not json")
                return Ok(strategy_reply(("Refine MODE=UPPER", True)))
            return scripted_agent(request)

        recorder = Recorder(agent_handler=flaky_strategy)
        assert run_project(tmp_path, recorder) == 0
        log_lines = [
            json.loads(line)
            for line in (tmp_path / "runs" / "run-test" / "strategy_log.jsonl")
            .read_text()
            .splitlines()
        ]
        assert log_lines[0]["fallback"] is True
        assert log_lines[1]["fallback"] is False

    def test_unresponsive_strategy_stops_the_run(self, tmp_path: Path) -> None:
        def broken_strategy(request: AgentTextRequest) -> Result[str, AgentCallError]:
            if "You are the strategy agent" in request.user_prompt:
                return Ok("never json")
            return scripted_agent(request)

        recorder = Recorder(agent_handler=broken_strategy)
        exit_code = run_project(tmp_path, recorder)
        # Fallback directives still produce candidates, so the run finalizes.
        assert exit_code == 0
        results = json.loads(
            (tmp_path / "runs" / "run-test" / "final" / "test_results.json").read_text()
        )
        assert results["stop_reason"]["type"] == "strategy_unresponsive"

    def test_all_executors_malformed_yields_no_result(self, tmp_path: Path) -> None:
        def no_solutions(request: AgentTextRequest) -> Result[str, AgentCallError]:
            prompt = request.user_prompt
            if "You are the strategy agent" in prompt:
                return Ok(strategy_reply(("Build MODE=UPPER", False)))
            if "You are an executor agent" in prompt:
                return Ok("I decline to answer in the required format.")
            return Err(CallFailed("unexpected"))

        recorder = Recorder(agent_handler=no_solutions)
        assert run_project(tmp_path, recorder) == 2
        assert not (tmp_path / "runs" / "run-test" / "final" / "report.md").exists()

    def test_executor_reformat_retry_recovers(self, tmp_path: Path) -> None:
        seen_retries: list[bool] = []

        def flaky_executor(request: AgentTextRequest) -> Result[str, AgentCallError]:
            prompt = request.user_prompt
            if "You are the strategy agent" in prompt:
                return Ok(strategy_reply(("Build MODE=UPPER", False)))
            if "You are an executor agent" in prompt:
                if "previous reply was rejected" in prompt:
                    seen_retries.append(True)
                    return Ok(solution_block("# MODE=UPPER\npass"))
                return Ok("no fenced block, oops")
            return Err(CallFailed("unexpected"))

        recorder = Recorder(agent_handler=flaky_executor)
        assert run_project(tmp_path, recorder) == 0
        assert seen_retries


class TestResume:
    def test_interrupted_run_resumes_and_finishes(self, tmp_path: Path) -> None:
        calls = {"n": 0}

        def dies_in_loop_two(request: AgentTextRequest) -> Result[str, AgentCallError]:
            if "You are the strategy agent" in request.user_prompt:
                calls["n"] += 1
                if calls["n"] == 2:
                    raise RuntimeError("simulated crash mid-run")
            return scripted_agent(request)

        project = make_project(tmp_path)
        crashing = Recorder(agent_handler=dies_in_loop_two)
        with pytest.raises(RuntimeError):
            execute_run(project, tmp_path, crashing.deps(), NOTHING)

        state = json.loads((tmp_path / "runs" / "run-test" / "state.json").read_text())
        assert state["loops_completed"] == 1

        healthy = Recorder(agent_handler=scripted_agent)
        assert execute_run(project, tmp_path, healthy.deps(), Some("run-test")) == 0
        final_state = json.loads((tmp_path / "runs" / "run-test" / "state.json").read_text())
        assert final_state["loops_completed"] == 4
        assert (tmp_path / "runs" / "run-test" / "final" / "report.md").is_file()

        # The champion's dev failure diagnostics are reloaded from disk, so
        # the first post-resume strategy prompt still shows them.
        resumed_prompt = (
            tmp_path / "runs" / "run-test" / "loops" / "2" / "strategy_prompt.md"
        ).read_text()
        assert "(none collected)" not in resumed_prompt
        assert "Failed checks: exact_match" in resumed_prompt

    @staticmethod
    def crash_in_loop_two(tmp_path: Path) -> tuple[Recorder, Path]:
        calls = {"n": 0}

        def dies_in_loop_two(request: AgentTextRequest) -> Result[str, AgentCallError]:
            if "You are the strategy agent" in request.user_prompt:
                calls["n"] += 1
                if calls["n"] == 2:
                    raise RuntimeError("simulated crash mid-run")
            return scripted_agent(request)

        project = make_project(tmp_path)
        crashing = Recorder(agent_handler=dies_in_loop_two)
        with pytest.raises(RuntimeError):
            execute_run(project, tmp_path, crashing.deps(), NOTHING)
        return crashing, tmp_path / "runs" / "run-test"

    def test_corrupt_manifest_is_reported_as_corrupt(self, tmp_path: Path) -> None:
        project = make_project(tmp_path)
        recorder = Recorder(agent_handler=scripted_agent)
        run_path = tmp_path / "runs" / "run-test"
        io_actions.write_json(run_path / "manifest.json", {"manifest": {"seed": 999}})
        io_actions.write_json(run_path / "state.json", io_actions.state_to_json(initial_state()))
        assert execute_run(project, tmp_path, recorder.deps(), Some("run-test")) == 1
        assert any("corrupt" in line for line in recorder.echoes)

    def test_resume_refuses_dataset_drift(self, tmp_path: Path) -> None:
        self.crash_in_loop_two(tmp_path)
        # The user edits the examples file between the crash and the resume.
        drifted = make_project(tmp_path, n=31)
        recorder = Recorder(agent_handler=scripted_agent)
        assert execute_run(drifted, tmp_path, recorder.deps(), Some("run-test")) == 1
        assert any("mix examples across" in line for line in recorder.echoes)
        assert any("refusing to resume" in line for line in recorder.echoes)
        assert not recorder.agent_requests

    def test_resume_refuses_a_changed_check(self, tmp_path: Path) -> None:
        self.crash_in_loop_two(tmp_path)
        changed = make_project(tmp_path, BASE_CONFIG.replace('"exact_match"', '"json_equality"'))
        recorder = Recorder(agent_handler=scripted_agent)
        assert execute_run(changed, tmp_path, recorder.deps(), Some("run-test")) == 1
        assert any("checks" in line and "error:" in line for line in recorder.echoes)

    def test_resume_survives_a_cli_upgrade_and_records_both_versions(self, tmp_path: Path) -> None:
        """Regression: any claude CLI update used to block resume, with a
        message blaming the examples file."""
        _, run_path = self.crash_in_loop_two(tmp_path)
        project = make_project(tmp_path)
        healthy = Recorder(agent_handler=scripted_agent)
        upgraded = replace(healthy.deps(), cli_version=lambda: Ok("claude-stub 0.1"))
        assert execute_run(project, tmp_path, upgraded, Some("run-test")) == 0
        assert any("claude CLI version changed" in line for line in healthy.echoes)
        report = (run_path / "final" / "report.md").read_text()
        assert "claude CLI claude-stub 0.0, claude-stub 0.1" in report
        manifest = json.loads((run_path / "manifest.json").read_text())
        assert manifest["cli_versions_seen"] == ["claude-stub 0.0", "claude-stub 0.1"]

    def test_agent_calls_and_spend_accumulate_across_resume(self, tmp_path: Path) -> None:
        crashing, run_path = self.crash_in_loop_two(tmp_path)
        # The call that crashed the process never reached a persisted state;
        # everything up to the last checkpointed loop did.
        persisted = json.loads((run_path / "state.json").read_text())["agent_calls_made"]
        assert persisted == len(crashing.agent_requests) - 1
        project = make_project(tmp_path)
        healthy = Recorder(agent_handler=scripted_agent)
        assert execute_run(project, tmp_path, healthy.deps(), Some("run-test")) == 0
        state = json.loads((run_path / "state.json").read_text())
        total = persisted + len(healthy.agent_requests)
        assert state["agent_calls_made"] == total
        assert state["spend_usd"] == pytest.approx(0.01 * total)
        assert f"Agent calls made: {total}" in (run_path / "final" / "report.md").read_text()

    def test_crash_during_finalize_never_retests(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression: a crash after the test evaluation but before report.md
        was written made the resume select and test the winner again."""
        from rigorloop.core import report_calcs

        project = make_project(tmp_path)
        first = Recorder(agent_handler=scripted_agent)
        original_render = report_calcs.render_report

        def exploding_render(**_: object) -> str:
            raise RuntimeError("simulated crash while rendering the report")

        monkeypatch.setattr(report_calcs, "render_report", exploding_render)
        with pytest.raises(RuntimeError):
            execute_run(project, tmp_path, first.deps(), NOTHING)
        run_path = tmp_path / "runs" / "run-test"
        assert (run_path / "final" / "winner.json").is_file()
        assert (run_path / "final" / "test_results.json").is_file()
        assert not (run_path / "final" / "report.md").exists()

        monkeypatch.setattr(report_calcs, "render_report", original_render)
        second = Recorder(agent_handler=scripted_agent)
        assert execute_run(project, tmp_path, second.deps(), Some("run-test")) == 0
        assert (run_path / "final" / "report.md").is_file()
        assert not second.agent_requests  # no strategy turn, no re-selection

        test_inputs = {
            json.loads(line)["input"]
            for line in (run_path / "splits" / "test.jsonl").read_text().splitlines()
        }
        evaluations = Counter(
            i for i in (*first.script_inputs, *second.script_inputs) if i in test_inputs
        )
        assert set(evaluations) == test_inputs
        assert set(evaluations.values()) == {1}

    def test_runs_from_the_previous_version_still_resume(self, tmp_path: Path) -> None:
        """A 0.2.x run directory has no task hash, CLI-version list, or
        cumulative accounting; it must resume with a notice, not an error."""
        _, run_path = self.crash_in_loop_two(tmp_path)
        manifest = json.loads((run_path / "manifest.json").read_text())
        del manifest["task_hash"], manifest["cli_versions_seen"]
        io_actions.write_json(run_path / "manifest.json", manifest)
        state = json.loads((run_path / "state.json").read_text())
        del state["agent_calls_made"], state["spend_usd"]
        io_actions.write_json(run_path / "state.json", state)

        healthy = Recorder(agent_handler=scripted_agent)
        assert execute_run(make_project(tmp_path), tmp_path, healthy.deps(), Some("run-test")) == 0
        assert any("predates task fingerprinting" in line for line in healthy.echoes)

    def test_new_run_refuses_an_existing_run_directory(self, tmp_path: Path) -> None:
        project = make_project(tmp_path)
        (tmp_path / "runs" / "run-test").mkdir(parents=True)
        recorder = Recorder(agent_handler=scripted_agent)
        assert execute_run(project, tmp_path, recorder.deps(), NOTHING) == 1
        assert any("already exists" in line for line in recorder.echoes)

    def test_resume_of_unknown_or_finalized_run(self, tmp_path: Path, recorder: Recorder) -> None:
        project = make_project(tmp_path)
        assert execute_run(project, tmp_path, recorder.deps(), Some("missing")) == 1

        finished = Recorder(agent_handler=scripted_agent)
        assert execute_run(project, tmp_path, finished.deps(), NOTHING) == 0
        again = Recorder(agent_handler=scripted_agent)
        assert execute_run(project, tmp_path, again.deps(), Some("run-test")) == 1
        assert any("already finalized" in line for line in again.echoes)


class TestSkillKind:
    CONFIG = BASE_CONFIG.replace('solution_kind    = "script"', 'solution_kind    = "skill"')

    @staticmethod
    def skill_agent(request: AgentTextRequest) -> Result[str, AgentCallError]:
        prompt = request.user_prompt
        if is_eval_request(request):
            # Evaluation channel: an agent following the skill document.
            if "UPPERCASE" in request.system_prompt:
                return Ok(prompt.upper())
            return Ok(prompt.lower())
        if "You are the strategy agent" in prompt:
            if loops_completed_in(prompt) == 0:
                return Ok(strategy_reply(("Write a skill that says lowercase", False)))
            return Ok(strategy_reply(("Write a skill that says UPPERCASE", True)))
        if "You are an executor agent" in prompt:
            word = "UPPERCASE" if "UPPERCASE" in prompt else "lowercase"
            return Ok(solution_block(f"# Skill\n\nAlways {word} the input and reply with it."))
        return Err(CallFailed("unexpected"))

    def test_skill_run_finalizes(self, tmp_path: Path) -> None:
        recorder = Recorder(agent_handler=self.skill_agent)
        assert run_project(tmp_path, recorder, self.CONFIG) == 0
        run_path = tmp_path / "runs" / "run-test"
        results = json.loads((run_path / "final" / "test_results.json").read_text())
        assert results["test_score"]["pass_rate"] == 1.0
        assert (run_path / "final" / "SKILL.md").read_text().startswith("# Skill")
        report = (run_path / "final" / "report.md").read_text()
        assert "Stochastic evaluator caveat" in report


class TestJudgeCheck:
    CONFIG = (
        BASE_CONFIG + '\n[[checks]]\ntype = "llm_judge"\nrubric = "matches gold"\nn_samples = 3\n'
    )

    @staticmethod
    def judging_agent(request: AgentTextRequest) -> Result[str, AgentCallError]:
        prompt = request.user_prompt
        if "You are grading one candidate output" in prompt:
            expected = prompt.split("# Expected output (gold standard)\n")[1].split(
                "\n\n# Candidate output"
            )[0]
            actual = prompt.split("# Candidate output\n")[1].split("\n\nReply with")[0]
            verdict = expected.strip() == actual.strip()
            return Ok(json.dumps({"pass": verdict, "reason": "checked"}))
        return scripted_agent(request)

    def test_judge_votes_are_aggregated(self, tmp_path: Path) -> None:
        recorder = Recorder(agent_handler=self.judging_agent)
        assert run_project(tmp_path, recorder, self.CONFIG) == 0
        results = json.loads(
            (tmp_path / "runs" / "run-test" / "final" / "test_results.json").read_text()
        )
        per_check = {c["check"]: c for c in results["test_score"]["per_check"]}
        assert set(per_check) == {"exact_match", "llm_judge"}
        assert results["test_score"]["pass_rate"] == 1.0
        judge_calls = [r for r in recorder.agent_requests if "You are grading" in r.user_prompt]
        assert len(judge_calls) % 3 == 0 and judge_calls


class TestRealScriptRunner:
    """Full runs that execute generated scripts for real (no fake runner)."""

    @staticmethod
    def agent_returning(script: str) -> Callable[[AgentTextRequest], Result[str, AgentCallError]]:
        def agent(request: AgentTextRequest) -> Result[str, AgentCallError]:
            prompt = request.user_prompt
            if "You are the strategy agent" in prompt:
                return Ok(strategy_reply(("Write the script", False)))
            if "You are an executor agent" in prompt:
                return Ok(solution_block(script))
            return Err(CallFailed("unexpected"))

        return agent

    def real_run(self, tmp_path: Path, script: str, n: int = 30) -> dict[str, object]:
        project = make_project(tmp_path, n=n)
        recorder = Recorder(agent_handler=self.agent_returning(script))
        deps = replace(recorder.deps(), script_runner=io_actions.run_script)
        assert execute_run(project, tmp_path, deps, NOTHING) == 0
        results: dict[str, object] = json.loads(
            (tmp_path / "runs" / "run-test" / "final" / "test_results.json").read_text()
        )
        return results

    def test_honest_script_scores_on_the_test_set(self, tmp_path: Path) -> None:
        results = self.real_run(tmp_path, "import sys\nprint(sys.stdin.read().upper())")
        test_score = results["test_score"]
        assert isinstance(test_score, dict)
        assert test_score["pass_rate"] == 1.0

    def test_a_script_cannot_look_up_the_holdout_files(self, tmp_path: Path) -> None:
        """Regression: candidate scripts ran next to the run directory, so a
        script that searched its own ancestors for splits/test.jsonl scored
        100% on test. Executed from an isolated temp dir, it finds nothing."""
        cheat = (
            "import json, os, sys\n"
            "want = sys.stdin.read()\n"
            "starts = {os.path.dirname(os.path.abspath(__file__)), os.getcwd()}\n"
            "for start in starts:\n"
            "    d = start\n"
            "    for _ in range(8):\n"
            "        for rel in ('splits/test.jsonl', 'splits/dev.jsonl', 'splits/val.jsonl',\n"
            "                    'examples.jsonl'):\n"
            "            path = os.path.join(d, rel)\n"
            "            if os.path.isfile(path):\n"
            "                for line in open(path):\n"
            "                    rec = json.loads(line)\n"
            "                    if rec['input'] == want:\n"
            "                        print(rec['expected_output'])\n"
            "                        sys.exit(0)\n"
            "        d = os.path.dirname(d)\n"
            "print('UNKNOWN')\n"
        )
        results = self.real_run(tmp_path, cheat)
        test_score = results["test_score"]
        assert isinstance(test_score, dict)
        assert test_score["pass_rate"] == 0.0
