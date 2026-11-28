"""Train models, audit the fixed holdout, or score a new batch."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from audit import evaluate
from models import MODELS, batches, build_scorer, read_rows, train


def score_file(model_name: str, model_dir: Path, source: Path) -> None:
    """Turn JSON Lines with id and text into id and score CSV."""
    rows = read_rows(source)
    scorer = build_scorer(model_name, model_dir)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("id", "score"))
    for batch in batches(rows, 32):
        scores = scorer([row["text"] for row in batch])
        writer.writerows(
            (row["id"], float(score)) for row, score in zip(batch, scores, strict=True)
        )


def main() -> None:
    """Dispatch explicit training, evaluation, or scoring operations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=Path("work/splits"))
    parser.add_argument("--models", type=Path, default=Path("work/models"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train")
    audit = commands.add_parser("evaluate")
    audit.add_argument("--out", type=Path, default=Path("work/evaluation"))
    score = commands.add_parser("score")
    score.add_argument("input", type=Path)
    score.add_argument("--model", choices=MODELS, required=True)
    args = parser.parse_args()
    if args.command == "train":
        train(args.splits, args.models)
    elif args.command == "evaluate":
        evaluate(args.splits, args.models, args.out)
    else:
        score_file(args.model, args.models, args.input)


if __name__ == "__main__":
    main()
