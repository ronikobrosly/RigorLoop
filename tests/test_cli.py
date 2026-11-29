"""The argparse surface: init/check/report and project-loading errors."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from rigorloop.core.types import NOTHING
from rigorloop.shell.cli import execute_run, main
from tests.conftest import BASE_CONFIG, Recorder, make_project, scripted_agent

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def stub_claude(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep the CLI tests hermetic: `claude --version` hits a stub, never the
    real binary (which may or may not be installed)."""
    stub = tmp_path_factory.mktemp("bin") / "claude"
    stub.write_text("#!/bin/sh\necho 'stub-claude 9.9'\n")
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("RIGORLOOP_CLAUDE_CMD", str(stub))
    return stub


class TestInit:
    def test_scaffolds_a_runnable_project(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["--dir", str(tmp_path), "init"]) == 0
        assert (tmp_path / "rigorloop.toml").is_file()
        assert (tmp_path / "task.md").is_file()
        lines = (tmp_path / "examples.jsonl").read_text().splitlines()
        assert len(lines) >= 20
        record = json.loads(lines[0])
        assert set(record) == {"input", "expected_output"}
        # The scaffold must itself pass `rigorloop check`, with no decision
        # rule its own split is too small to exercise.
        assert main(["--dir", str(tmp_path), "check"]) == 0
        out = capsys.readouterr().out
        assert "Agent-call budget estimate" in out
        assert "Decision-rule warnings:\n  (none)" in out
        assert "claude CLI: stub-claude 9.9" in out

    def test_scaffold_matches_the_checked_in_example(self, tmp_path: Path) -> None:
        assert main(["--dir", str(tmp_path), "init"]) == 0
        example_dir = REPO_ROOT / "examples" / "contact-cards"
        for name in ("rigorloop.toml", "task.md", "examples.jsonl"):
            assert (tmp_path / name).read_text() == (example_dir / name).read_text(), name

    def test_refuses_to_overwrite(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        (tmp_path / "task.md").write_text("precious")
        assert main(["--dir", str(tmp_path), "init"]) == 1
        assert (tmp_path / "task.md").read_text() == "precious"
        assert "refusing to overwrite" in capsys.readouterr().out


class TestCheck:
    def test_reports_splits_warnings_and_budget(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        make_project(tmp_path)
        assert main(["--dir", str(tmp_path), "check"]) == 0
        out = capsys.readouterr().out
        assert "dev 18 / validation 6 / test 6" in out
        assert "pins a pass rate down only to about" in out  # power warning at n=6
        assert "a challenger needs at least 3 more passes" in out  # decision-rule warning
        assert "No tokens were spent" in out

    def test_unreachable_target_is_flagged(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        config = BASE_CONFIG.replace("patience   = 3", "patience   = 3\ntarget_pass_rate = 0.95")
        make_project(tmp_path, config)
        assert main(["--dir", str(tmp_path), "check"]) == 0
        out = capsys.readouterr().out
        assert "target_pass_rate 0.95 is unreachable" in out
        assert "at least 73 validation examples" in out

    def test_missing_cli_is_only_a_warning_for_check(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        make_project(tmp_path)
        monkeypatch.setenv("RIGORLOOP_CLAUDE_CMD", str(tmp_path / "no-such-claude"))
        assert main(["--dir", str(tmp_path), "check"]) == 0
        assert "will refuse to start" in capsys.readouterr().out

    def test_run_refuses_to_start_without_a_working_cli(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        make_project(tmp_path)
        monkeypatch.setenv("RIGORLOOP_CLAUDE_CMD", str(tmp_path / "no-such-claude"))
        assert main(["--dir", str(tmp_path), "run"]) == 1
        assert "could not run" in capsys.readouterr().out
        assert not (tmp_path / "runs").exists()

    def test_unknown_key_is_rejected_with_a_suggestion(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        make_project(tmp_path)
        (tmp_path / "rigorloop.toml").write_text(
            BASE_CONFIG.replace("max_peeks  = 10", "max_peek  = 10")
        )
        assert main(["--dir", str(tmp_path), "check"]) == 1
        out = capsys.readouterr().out
        assert "unknown key 'validation.max_peek'" in out
        assert "did you mean 'validation.max_peeks'" in out

    def test_missing_custom_check_script(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        config = BASE_CONFIG + '\n[[checks]]\ntype = "custom_python"\nscript_path = "checks/v.py"\n'
        make_project(tmp_path, config)
        assert main(["--dir", str(tmp_path), "check"]) == 1
        assert "checks/v.py" in capsys.readouterr().out
        (tmp_path / "checks").mkdir()
        (tmp_path / "checks" / "v.py").write_text("import sys\nsys.exit(0)\n")
        assert main(["--dir", str(tmp_path), "check"]) == 0

    def test_missing_config(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["--dir", str(tmp_path), "check"]) == 1
        assert "rigorloop init" in capsys.readouterr().out

    def test_bad_config(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        make_project(tmp_path)
        (tmp_path / "rigorloop.toml").write_text("this is not toml [")
        assert main(["--dir", str(tmp_path), "check"]) == 1
        assert "not valid TOML" in capsys.readouterr().out

    def test_missing_task_and_examples(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        make_project(tmp_path)
        (tmp_path / "task.md").unlink()
        assert main(["--dir", str(tmp_path), "check"]) == 1
        assert "task description" in capsys.readouterr().out

        make_project(tmp_path / "second")
        (tmp_path / "second" / "examples.jsonl").unlink()
        assert main(["--dir", str(tmp_path / "second"), "check"]) == 1
        assert "examples file" in capsys.readouterr().out

    def test_malformed_examples(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        make_project(tmp_path)
        (tmp_path / "examples.jsonl").write_text("garbage\n")
        assert main(["--dir", str(tmp_path), "check"]) == 1
        assert "not valid JSON" in capsys.readouterr().out

    def test_too_few_examples(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        make_project(tmp_path)
        (tmp_path / "examples.jsonl").write_text('{"input": "a", "expected_output": "b"}\n')
        assert main(["--dir", str(tmp_path), "check"]) == 1
        assert "too few" in capsys.readouterr().out


class TestReport:
    def test_rerenders_a_finalized_run(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        project = make_project(tmp_path)
        recorder = Recorder(agent_handler=scripted_agent)
        assert execute_run(project, tmp_path, recorder.deps(), NOTHING) == 0

        report_path = tmp_path / "runs" / "run-test" / "final" / "report.md"
        original = report_path.read_text()
        report_path.unlink()
        assert main(["--dir", str(tmp_path), "report", "run-test"]) == 0
        assert report_path.read_text() == original
        assert "RigorLoop report" in capsys.readouterr().out

    def test_unknown_run(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["--dir", str(tmp_path), "report", "nope"]) == 1
        assert "no finalized results" in capsys.readouterr().out


class TestVersion:
    def test_version_flag(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as excinfo:
            main(["--version"])
        assert excinfo.value.code == 0
        assert "rigorloop" in capsys.readouterr().out


def test_base_config_matches_readme_defaults() -> None:
    """BASE_CONFIG intentionally overrides loop knobs; the untouched ones must
    keep their documented defaults so tests exercise real default paths."""
    from rigorloop.core import config_calcs
    from rigorloop.core.types import Ok

    parsed = config_calcs.parse_config(BASE_CONFIG)
    assert isinstance(parsed, Ok)
    assert parsed.value.loop.max_consecutive_eval_failures == 5
    assert parsed.value.loop.strategy_full_detail_loops == 4
    assert parsed.value.loop.eval_concurrency == 4
    assert parsed.value.validation.cohort_size == 2
    assert parsed.value.validation.improvement_probability == 0.9
