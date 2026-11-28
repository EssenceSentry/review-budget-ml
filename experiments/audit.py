"""Measure fixed-budget ranking performance on development and holdout data."""

from __future__ import annotations

import json
import platform
import zipfile
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from models import (
    MODELS,
    SEED,
    THREADS,
    Scores,
    build_scorer,
    read_rows,
    score_with_timing,
)
from numpy.typing import NDArray

from review_budget_ml.core import QueueScore, choose_queue, promote_candidate

BUDGETS = (25, 100, 250)
PRIMARY = 100
REPLICATES = 1000
type Row = dict[str, Any]
type Ints = NDArray[np.int64]


def rank(rows: list[Row], scores: Scores) -> Ints:
    """Return stable row indices ordered by score and ID."""
    by_id = {row["id"]: index for index, row in enumerate(rows)}
    order = choose_queue(
        (
            QueueScore(row["id"], float(score))
            for row, score in zip(rows, scores, strict=True)
        ),
        budget=len(rows),
    )
    return np.asarray([by_id[row.id] for row in order], dtype=np.int64)


def weighted_top_count(labels: Ints, counts: Ints, budget: int) -> int:
    """Count top-ranked positives after zero or more copies of each row."""
    previous = np.cumsum(counts) - counts
    taken = np.minimum(counts, np.maximum(budget - previous, 0))
    return int(labels @ taken)


def paired_interval(
    rows: list[Row],
    labels: Ints,
    orders: dict[str, Ints],
) -> dict[str, float]:
    """Resample article clusters once per replicate and apply both queue rules."""
    articles, inverse = np.unique([row["article"] for row in rows], return_inverse=True)
    size = len(articles)
    rng = np.random.default_rng(SEED)
    ranked_groups = {name: inverse[order] for name, order in orders.items()}
    ranked_labels = {name: labels[order] for name, order in orders.items()}
    differences = []
    for _ in range(REPLICATES):
        frequencies = np.bincount(rng.integers(size, size=size), minlength=size)
        difference = weighted_top_count(
            ranked_labels["tiny_bert"],
            frequencies[ranked_groups["tiny_bert"]],
            PRIMARY,
        ) - weighted_top_count(
            ranked_labels["tfidf"], frequencies[ranked_groups["tfidf"]], PRIMARY
        )
        differences.append(difference)
    lower, upper = np.quantile(differences, [0.025, 0.975])
    return {"lower": float(lower), "upper": float(upper), "replicates": REPLICATES}


def slice_counts(mask: NDArray[np.bool_], labels: Ints, queue: Ints) -> dict[str, int]:
    """Count selected errors and missed positives in a whole-holdout slice."""
    selected = queue[mask[queue]]
    hits = int(labels[selected].sum())
    positives = int(labels[mask].sum())
    return {
        "eligible": int(mask.sum()),
        "positives": positives,
        "selected": len(selected),
        "false_positives": len(selected) - hits,
        "missed_positives": positives - hits,
    }


def audit_slices(
    rows: list[Row], labels: Ints, orders: dict[str, Ints]
) -> dict[str, Any]:
    """Report review errors by length and available annotator disagreement."""
    lengths = np.asarray([len(row["text"].split()) for row in rows])
    ratings = np.asarray([row["rating"] for row in rows])
    slices = {
        "up to 20 words": lengths <= 20,
        "21 to 80 words": (lengths > 20) & (lengths <= 80),
        "above 80 words": lengths > 80,
        "rating 0.25 to below 0.75": (ratings >= 0.25) & (ratings < 0.75),
        "rating below 0.25 or at least 0.75": (ratings < 0.25) | (ratings >= 0.75),
    }
    return {
        label: {
            model: slice_counts(mask, labels, order[:PRIMARY])
            for model, order in orders.items()
        }
        for label, mask in slices.items()
    }


def export_ranking(
    rows: list[Row], scores: dict[str, Scores], destination: Path
) -> None:
    """Write the holdout scores to a Semantic Instruments package."""
    names = {"tfidf": "TF-IDF baseline", "tiny_bert": "Tiny BERT"}
    pairs = np.column_stack([scores[name] for name in MODELS]).tolist()
    manifest = {
        "schemaVersion": 1,
        "id": "civil-comments-review-budget-v1",
        "title": "Civil Comments · 100 reviews",
        "description": "Paired scores from a chronological article-disjoint holdout.",
        "primaryScore": "tfidf",
        "scoreDefinitions": {
            name: {"label": label, "kind": "score"} for name, label in names.items()
        },
        "presets": {
            "groupBy": "group",
            "ranking": {"left": "tfidf", "right": "tiny_bert"},
        },
        "provenance": {
            "source": "Jigsaw Civil Comments, review-budget-ml frozen protocol",
            "positiveLabel": "Toxicity rating at least 0.5",
            "negativeLabel": "Toxicity rating below 0.5",
            "scoreLabels": names,
        },
        "items": [
            {
                "id": row["id"],
                "label": row["label"],
                "group": row["article"],
                "split": "holdout",
                "scores": dict(zip(MODELS, pair, strict=True)),
            }
            for row, pair in zip(rows, pairs, strict=True)
        ],
        "representations": [
            {
                "id": "comment-length",
                "name": "Comment length in words and characters",
                "kind": "features",
                "dimensions": 2,
                "matrix": {
                    "rows": len(rows),
                    "cols": 2,
                    "values": [
                        [len(row["text"].split()), len(row["text"])] for row in rows
                    ],
                },
            },
        ],
    }
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        entry = zipfile.ZipInfo("manifest.json", (2026, 1, 1, 0, 0, 0))
        archive.writestr(
            entry,
            json.dumps(manifest, separators=(",", ":"), allow_nan=False),
            compress_type=zipfile.ZIP_DEFLATED,
        )


def evaluate(splits: Path, models: Path, output: Path) -> None:
    """Run the fixed audit and save a machine-readable release decision."""
    output.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "split_protocol": json.loads(
            (splits / "splits.json").read_text(encoding="utf-8")
        ),
        "host": {
            "machine": platform.machine(),
            "platform": platform.system(),
            "threads": THREADS,
        },
        "populations": {},
        "software": {
            "python": platform.python_version(),
            **{
                name: version(name)
                for name in ("numpy", "scikit-learn", "torch", "transformers")
            },
        },
    }
    scorers = {name: build_scorer(name, models) for name in MODELS}
    for split in ("development", "holdout"):
        rows = read_rows(splits / f"{split}.jsonl")
        labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
        texts = [row["text"] for row in rows]
        measured = {
            name: score_with_timing(scorer, texts) for name, scorer in scorers.items()
        }
        scores = {name: result[0] for name, result in measured.items()}
        orders = {name: rank(rows, values) for name, values in scores.items()}
        report["populations"][split] = {
            "positives_at_budget": {
                budget: {
                    name: int(labels[order[:budget]].sum())
                    for name, order in orders.items()
                }
                for budget in BUDGETS
            },
            "timing": {name: result[1] for name, result in measured.items()},
        }
        if split == "holdout":
            interval = paired_interval(rows, labels, orders)
            report["paired_interval_at_100"] = interval
            report["holdout_slices_at_100"] = audit_slices(rows, labels, orders)
            report["unique_overlap_at_100"] = len(
                set(orders["tfidf"][:100]) & set(orders["tiny_bert"][:100])
            )
            promote = promote_candidate(
                interval["lower"], measured["tiny_bert"][1]["p95_ms"]
            )
            report["recommendation"] = (
                "replay Tiny BERT" if promote else "retain TF-IDF"
            )
            export_ranking(rows, scores, output / "civil-comments-holdout.silab")
        print(f"{split} audit completed", flush=True)
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
