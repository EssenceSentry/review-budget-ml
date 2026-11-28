"""Build a finite review queue from batch scores."""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path

from review_budget_ml import __version__
from review_budget_ml.core import QueueScore, choose_queue


def build_parser() -> argparse.ArgumentParser:
    """Build the parser for the queue command.

    Returns
    -------
    argparse.ArgumentParser
        Parser for the installed command.
    """
    parser = argparse.ArgumentParser(prog="review-budget-ml", description=__doc__)
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    queue = commands.add_parser(
        "queue", help="select up to the review budget from a scores CSV"
    )
    queue.add_argument("input", type=Path, help="CSV with id and score columns")
    queue.add_argument(
        "--budget", type=int, default=100, help="maximum records, default 100"
    )
    return parser


def _read_scores(path: Path) -> list[QueueScore]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"id", "score"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV must contain id and score columns")
        parsed: list[QueueScore] = []
        for row in reader:
            raw_score = row["score"]
            try:
                if raw_score is None:
                    raise ValueError("missing score")
                score = float(raw_score)
            except ValueError as error:
                raise ValueError(
                    f"CSV line {reader.line_num} has an invalid score"
                ) from error
            parsed.append(QueueScore(row["id"] or "", score))
        return parsed


def main(argv: Sequence[str] | None = None) -> int:
    """Read scores, select a queue, and write CSV to standard output.

    Parameters
    ----------
    argv : Sequence[str] or None
        Arguments without the program name, or None to use sys.argv.

    Returns
    -------
    int
        Exit status 0 on success or 2 when input is invalid.
    """
    args = build_parser().parse_args(argv)
    try:
        rows = choose_queue(_read_scores(args.input), args.budget)
    except (OSError, ValueError, csv.Error) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("id", "score"))
    writer.writerows((row.id, row.score) for row in rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
