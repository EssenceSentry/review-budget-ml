from pathlib import Path

import pytest

from review_budget_ml.cli import main


def test_queue_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "scores.csv"
    source.write_text("id,score\nb,0.5\nc,0.9\na,0.5\n", encoding="utf-8")
    assert main(["queue", str(source), "--budget", "2"]) == 0
    assert capsys.readouterr().out.splitlines() == ["id,score", "c,0.9", "a,0.5"]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("id\na\n", "id and score"),
        ("id,score\na,n/a\n", "invalid score"),
        ("id,score\na\n", "invalid score"),
    ],
)
def test_queue_reports_invalid_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], body: str, message: str
) -> None:
    source = tmp_path / "bad.csv"
    source.write_text(body, encoding="utf-8")
    assert main(["queue", str(source)]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert message in captured.err


def test_queue_reports_file_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["queue", str(tmp_path / "missing.csv")]) == 2
    assert "missing.csv" in capsys.readouterr().err


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert "review-budget-ml" in capsys.readouterr().out
