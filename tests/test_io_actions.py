"""Shell I/O: JSON round-trips for persisted state, the script sandbox, and
custom-check execution."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from rigorloop.core.types import (
    BudgetExhausted,
    CandidateScore,
    ChampionArtifact,
    CheckPassRate,
    Directive,
    Errored,
    Example,
    ExecutionFailed,
    ExecutionOk,
    ExecutionResult,
    Failed,
    GuidanceSolution,
    LeaderboardEntry,
    Passed,
    RunScriptRequest,
    RunState,
    ScriptSolution,
    SkillSolution,
    Some,
    SpendCapReached,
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
from rigorloop.shell import io_actions

pytestmark = pytest.mark.integration

SCORE = CandidateScore(
    n=4,
    passes=3,
    pass_rate=0.75,
    ci_low=0.3,
    ci_high=0.95,
    per_check=(CheckPassRate("exact_match", 3, 4),),
    pass_vector=(True, True, True, False),
    eval_aborted=False,
)


def full_state() -> RunState:
    entry = LeaderboardEntry(
        "cand-1", 1, ScriptSolution(), "print(1)", SCORE, based_on_champion=True
    )
    directive = Directive(
        "L1-d1", "summary", "instructions", Some(ChampionArtifact("c0", SkillSolution(), "doc"))
    )
    log_entry = StrategyLogEntry(1, "obs", "hyp", (directive,), "dev summary", Some("val"), True)
    checkpoint = ValCheckpoint(1, "cand-1", 0.75, 0.6, True)
    champion = ValidatedCandidate("cand-1", ScriptSolution(), "print(1)", SCORE, SCORE)
    return RunState(
        loops_completed=2,
        leaderboard=(entry,),
        strategy_log=(log_entry,),
        val_champion=Some(champion),
        checkpoints=(checkpoint,),
        peeks_used=1,
        last_peek_loop=Some(1),
        consecutive_fallbacks=1,
        agent_calls_made=17,
        spend_usd=1.25,
    )


class TestRoundTrips:
    def test_score(self) -> None:
        assert io_actions.score_from_json(io_actions.score_to_json(SCORE)) == SCORE

    def test_state(self) -> None:
        state = full_state()
        assert io_actions.state_from_json(io_actions.state_to_json(state)) == state

    def test_initial_state(self) -> None:
        from rigorloop.core.strategy_calcs import initial_state

        state = initial_state()
        assert io_actions.state_from_json(io_actions.state_to_json(state)) == state

    def test_example(self) -> None:
        example = Example("id-1", "in", "out")
        assert io_actions.example_from_json(io_actions.example_to_json(example)) == example

    def test_validated(self) -> None:
        champion = ValidatedCandidate("c", GuidanceSolution(), "doc", SCORE, SCORE)
        assert io_actions.validated_from_json(io_actions.validated_to_json(champion)) == champion

    @pytest.mark.parametrize(
        "reason",
        [
            BudgetExhausted(4),
            ValidationPlateau(2),
            TargetReached(0.95),
            StrategyRequestedStop("done"),
            StrategyUnresponsive(2),
            SpendCapReached(10.0, 10.5),
        ],
    )
    def test_stop_reasons(self, reason: StopReason) -> None:
        data = io_actions.stop_reason_to_json(reason)
        assert io_actions.stop_reason_from_json(data) == reason

    def test_unknown_stop_reason_is_an_error_not_a_silent_default(self) -> None:
        with pytest.raises(ValueError, match="unknown stop reason"):
            io_actions.stop_reason_from_json({"type": "made_up"})

    def test_kind_names(self) -> None:
        for kind in (ScriptSolution(), SkillSolution(), GuidanceSolution()):
            assert io_actions.kind_from_name(io_actions.kind_to_name(kind)) == kind

    def test_unknown_kind_is_an_error_not_a_silent_default(self) -> None:
        with pytest.raises(ValueError, match="unknown solution kind"):
            io_actions.kind_from_name("notebook")

    def test_manifest(self) -> None:
        from rigorloop.core.types import ExampleDigest, SplitManifest

        manifest = SplitManifest(
            seed=3,
            ratios=SplitRatios(0.6, 0.2, 0.2),
            dev=(ExampleDigest("a", "h1"),),
            val=(ExampleDigest("b", "h2"),),
            test=(ExampleDigest("c", "h3"),),
            eval_model="m",
            cli_version="v1",
        )
        restored = io_actions.manifest_from_json(io_actions.manifest_to_json(manifest))
        assert restored == manifest
        with pytest.raises(KeyError):
            io_actions.manifest_from_json({"seed": 999})

    def test_pre_accounting_state_defaults_to_zero(self) -> None:
        data = io_actions.state_to_json(full_state())
        del data["agent_calls_made"]
        del data["spend_usd"]
        restored = io_actions.state_from_json(data)
        assert (restored.agent_calls_made, restored.spend_usd) == (0, 0.0)

    def test_pre_cohort_state_reads_with_default_lineage_flag(self) -> None:
        """State persisted before validation cohorts existed has no
        based_on_champion key; it must load as False, not crash."""
        data = io_actions.entry_to_json(full_state().leaderboard[0])
        del data["based_on_champion"]
        restored = io_actions.state_from_json(
            io_actions.state_to_json(full_state()) | {"leaderboard": [data]}
        )
        assert restored.leaderboard[0].based_on_champion is False

    def test_failure_samples(self) -> None:
        from rigorloop.core.types import DevExample, FailureSample

        sample = FailureSample(
            dev_example=DevExample(Example("e1", "the input", "the expected")),
            actual_output="the wrong output",
            failed_checks=("exact_match", "json_equality"),
        )
        assert io_actions.failure_sample_from_json(io_actions.failure_sample_to_json(sample)) == (
            sample
        )


class TestFailureSampleFiles:
    def test_write_and_read(self, tmp_path: Path) -> None:
        from rigorloop.core.types import DevExample, FailureSample

        samples = (FailureSample(DevExample(Example("e1", "in", "out")), "bad", ("exact_match",)),)
        path = tmp_path / "cand" / "failure_samples.json"
        io_actions.write_failure_samples(path, samples)
        assert io_actions.read_failure_samples(path) == samples

    def test_missing_file_reads_as_no_samples(self, tmp_path: Path) -> None:
        assert io_actions.read_failure_samples(tmp_path / "absent.json") == ()

    def test_corrupt_file_reads_as_no_samples(self, tmp_path: Path) -> None:
        path = tmp_path / "corrupt.json"
        path.write_text("not json at all")
        assert io_actions.read_failure_samples(path) == ()
        path.write_text('{"not": "a list"}')
        assert io_actions.read_failure_samples(path) == ()


class TestFilePrimitives:
    def test_write_read_json(self, tmp_path: Path) -> None:
        path = tmp_path / "deep" / "file.json"
        io_actions.write_json(path, {"a": [1, 2]})
        assert io_actions.read_json(path) == {"a": [1, 2]}

    def test_write_text_is_atomic_replace(self, tmp_path: Path) -> None:
        path = tmp_path / "state.json"
        io_actions.write_text(path, "old")
        io_actions.write_text(path, "new")
        assert path.read_text() == "new"
        assert [p.name for p in tmp_path.iterdir()] == ["state.json"]  # no temp leftovers

    def test_append_jsonl(self, tmp_path: Path) -> None:
        path = tmp_path / "log.jsonl"
        io_actions.append_jsonl(path, {"n": 1})
        io_actions.append_jsonl(path, {"n": 2})
        lines = path.read_text().splitlines()
        assert len(lines) == 2

    def test_examples_jsonl(self, tmp_path: Path) -> None:
        path = tmp_path / "ex.jsonl"
        io_actions.write_examples_jsonl(path, (Example("i", "a", "b"),))
        assert '"input": "a"' in path.read_text()

    def test_layout_helpers(self, tmp_path: Path) -> None:
        run = io_actions.run_dir(tmp_path, "r1")
        assert run == tmp_path / "runs" / "r1"
        assert io_actions.loop_dir(run, 3) == run / "loops" / "3"
        assert io_actions.candidate_dir(run, 3, "c") == run / "loops" / "3" / "candidates" / "c"
        assert io_actions.solution_filename(ScriptSolution()) == "solution.py"
        assert io_actions.solution_filename(SkillSolution()) == "SKILL.md"
        assert io_actions.solution_filename(GuidanceSolution()) == "GUIDANCE.md"


class TestScriptSandbox:
    def write_script(self, tmp_path: Path, body: str) -> str:
        script = tmp_path / "solution.py"
        script.write_text(body)
        return str(script)

    def run(self, script: str, stdin: str = "x", timeout_s: float = 30.0) -> ExecutionResult:
        return io_actions.run_script(RunScriptRequest(script, stdin, timeout_s))

    def test_success_sheds_one_trailing_newline(self, tmp_path: Path) -> None:
        script = self.write_script(tmp_path, "import sys\nprint(sys.stdin.read().upper())")
        assert self.run(script, "hello") == ExecutionOk("HELLO")

    def test_unicode_round_trip(self, tmp_path: Path) -> None:
        script = self.write_script(tmp_path, "import sys\nprint(sys.stdin.read()[::-1])")
        assert self.run(script, "héllo — ✓") == ExecutionOk("✓ — olléh")

    def test_nonzero_exit(self, tmp_path: Path) -> None:
        script = self.write_script(tmp_path, "import sys\nsys.exit('bad input')")
        result = self.run(script)
        assert isinstance(result, ExecutionFailed)
        assert "bad input" in result.detail

    def test_timeout(self, tmp_path: Path) -> None:
        script = self.write_script(tmp_path, "import time\ntime.sleep(5)")
        result = self.run(script, timeout_s=0.3)
        assert isinstance(result, ExecutionFailed)
        assert "timed out" in result.detail

    def test_timeout_kills_grandchildren(self, tmp_path: Path) -> None:
        marker = tmp_path / "grandchild-survived"
        child = f"import time; time.sleep(1.5); open({str(marker)!r}, 'w').close()"
        script = self.write_script(
            tmp_path,
            f"import subprocess, sys, time\nsubprocess.Popen([sys.executable, '-c', {child!r}])\n"
            "time.sleep(5)",
        )
        result = self.run(script, timeout_s=0.3)
        assert isinstance(result, ExecutionFailed)
        time.sleep(2.0)
        assert not marker.exists()

    def test_output_cap(self, tmp_path: Path) -> None:
        script = self.write_script(tmp_path, "print('x' * 300_000)")
        result = self.run(script)
        assert isinstance(result, ExecutionFailed)
        assert "exceeded" in result.detail

    def test_endless_output_is_cut_off_while_running(self, tmp_path: Path) -> None:
        script = self.write_script(
            tmp_path, "import sys\nwhile True:\n    sys.stdout.write('y' * 65536)"
        )
        started = time.monotonic()
        result = self.run(script, timeout_s=20.0)
        assert isinstance(result, ExecutionFailed)
        assert "exceeded" in result.detail
        assert time.monotonic() - started < 10

    def test_invalid_utf8_output_is_a_failure_not_a_crash(self, tmp_path: Path) -> None:
        script = self.write_script(tmp_path, "import sys\nsys.stdout.buffer.write(b'ok \\xff')")
        result = self.run(script)
        assert isinstance(result, ExecutionFailed)
        assert "UTF-8" in result.detail

    def test_runs_from_an_empty_temp_dir_away_from_the_run(self, tmp_path: Path) -> None:
        """The holdout-isolation guarantee: a candidate cannot find the run's
        split files relative to its own location or working directory."""
        (tmp_path / "test.jsonl").write_text('{"input": "secret"}\n')
        script = self.write_script(
            tmp_path,
            "import os, json\n"
            "here = os.path.dirname(os.path.abspath(__file__))\n"
            "print(json.dumps({'cwd': os.getcwd(), 'here': here, "
            "'listing': sorted(os.listdir('.')), 'env': sorted(os.environ)}))",
        )
        result = self.run(script)
        assert isinstance(result, ExecutionOk)
        seen = json.loads(result.output_text)
        assert Path(seen["cwd"]).resolve() == Path(seen["here"]).resolve()
        assert Path(seen["cwd"]).resolve() != tmp_path.resolve()
        assert seen["listing"] == ["solution.py"]
        assert not Path(seen["cwd"]).exists()  # cleaned up afterwards

    def test_environment_is_minimal(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("RIGORLOOP_SENTINEL_SECRET", "do-not-leak")
        script = self.write_script(
            tmp_path, "import os\nprint(os.environ.get('RIGORLOOP_SENTINEL_SECRET', 'absent'))"
        )
        assert self.run(script) == ExecutionOk("absent")

    def test_isolated_mode_ignores_pythonpath(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PYTHONPATH", str(tmp_path))
        script = self.write_script(tmp_path, "import sys\nprint(sys.flags.isolated)")
        assert self.run(script) == ExecutionOk("1")

    def test_missing_script(self, tmp_path: Path) -> None:
        result = self.run(str(tmp_path / "absent.py"))
        assert isinstance(result, ExecutionFailed)
        assert "could not run script" in result.detail


class TestCustomCheck:
    EXAMPLE = Example("e1", "the input", "expected")

    def write_check(self, tmp_path: Path, body: str, name: str = "check.py") -> str:
        script = tmp_path / name
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(body)
        return name

    def test_pass_and_payload(self, tmp_path: Path) -> None:
        script = self.write_check(
            tmp_path,
            "import json, sys\n"
            "payload = json.load(sys.stdin)\n"
            "assert payload['input'] == 'the input'\n"
            "assert payload['expected_output'] == 'expected'\n"
            "sys.exit(0 if payload['actual_output'] == 'expected' else 1)",
        )
        check = io_actions.run_custom_check
        assert check(script, self.EXAMPLE, "expected", tmp_path) == Passed()
        assert isinstance(check(script, self.EXAMPLE, "wrong", tmp_path), Failed)

    def test_resolves_against_project_dir_not_cwd(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = tmp_path / "project"
        script = self.write_check(
            project,
            "import os, sys\nsys.exit(0 if os.path.isfile('marker.txt') else 1)",
            name="checks/verify.py",
        )
        (project / "marker.txt").write_text("cwd is the project")
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        assert io_actions.run_custom_check(script, self.EXAMPLE, "x", project) == Passed()

    def test_missing_script_is_reported_clearly(self, tmp_path: Path) -> None:
        outcome = io_actions.run_custom_check("nope.py", self.EXAMPLE, "x", tmp_path)
        assert isinstance(outcome, Errored)
        assert "not found" in outcome.detail

    def test_fail_reason_from_stderr(self, tmp_path: Path) -> None:
        script = self.write_check(tmp_path, "import sys\nsys.stderr.write('bad tone')\nsys.exit(1)")
        assert io_actions.run_custom_check(script, self.EXAMPLE, "x", tmp_path) == Failed(
            "bad tone"
        )

    def test_error_exit_codes(self, tmp_path: Path) -> None:
        script = self.write_check(tmp_path, "import sys\nsys.exit(7)")
        outcome = io_actions.run_custom_check(script, self.EXAMPLE, "x", tmp_path)
        assert isinstance(outcome, Errored)

    def test_timeout(self, tmp_path: Path) -> None:
        script = self.write_check(tmp_path, "import time\ntime.sleep(5)")
        outcome = io_actions.run_custom_check(script, self.EXAMPLE, "x", tmp_path, timeout_s=0.3)
        assert isinstance(outcome, Errored)
        assert "timed out" in outcome.detail
