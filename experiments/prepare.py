"""Download and prepare the frozen Civil Comments benchmark."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.request import urlopen

SOURCE = (
    "https://huggingface.co/datasets/shuttie/jigsaw-unintended-bias/resolve/"
    "9beb047ad342ac2c3ac209d2d74e0b7c833fe294/data/train.csv.gz"
)
SHA256 = "82d217ec5c09cf25703fec20726e40def415367f37a8ea097976dacbd6a11260"
SPLITS = ("train", "development", "holdout")


@dataclass(frozen=True)
class Comment:
    """A labeled comment and the metadata needed to split or audit it."""

    id: str
    article: str
    date: str
    text: str
    rating: float
    label: int


def split_for_date(date: str) -> str:
    """Map a UTC date to its fixed split."""
    if date < "2017-07-01":
        return "train"
    if date < "2017-09-01":
        return "development"
    return "holdout"


def download(path: Path) -> None:
    """Fetch the immutable public archive atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix(".part")
    with urlopen(SOURCE, timeout=90) as source, scratch.open("wb") as output:
        shutil.copyfileobj(source, output)
    scratch.replace(path)


def sample_comments(path: Path) -> tuple[list[Comment], dict[str, set[str]]]:
    """Read only sampled article groups and identify boundary crossings."""
    sampled: dict[str, bool] = {}
    rows: list[Comment] = []
    article_splits: dict[str, set[str]] = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            article = row["article_id"].strip()
            if not article:
                continue
            if article not in sampled:
                sampled[article] = (
                    int(hashlib.sha256(article.encode()).hexdigest()[:8], 16) % 25 == 0
                )
            if not sampled[article]:
                continue
            date = row["created_date"][:10]
            if not date:
                continue
            article_splits.setdefault(article, set()).add(split_for_date(date))
            text = row["comment_text"]
            if text.strip() and row["target"]:
                rating = float(row["target"])
                rows.append(
                    Comment(row["id"], article, date, text, rating, int(rating >= 0.5))
                )
    return rows, article_splits


def prepare_splits(path: Path, output: Path) -> None:
    """Write disjoint deterministic split files and print aggregate sizes."""
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError(f"Unexpected archive SHA-256 {digest}")
    rows, article_splits = sample_comments(path)
    output.mkdir(parents=True, exist_ok=True)
    clean: dict[str, list[Comment]] = {split: [] for split in SPLITS}
    fingerprints: set[str] = set()
    deduplicated = 0
    for row in sorted(rows, key=lambda value: (value.date, value.id)):
        if len(article_splits[row.article]) != 1:
            continue
        fingerprint = " ".join(row.text.casefold().split())
        if fingerprint in fingerprints:
            deduplicated += 1
            continue
        fingerprints.add(fingerprint)
        clean[split_for_date(row.date)].append(row)
    stats = {}
    for name, comments in clean.items():
        with (output / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for comment in comments:
                stream.write(json.dumps(asdict(comment), ensure_ascii=False) + "\n")
        stats[name] = {
            "comments": len(comments),
            "articles": len({comment.article for comment in comments}),
            "positives": sum(comment.label for comment in comments),
            "from": comments[0].date,
            "through": comments[-1].date,
        }
    manifest = {
        "source": SOURCE,
        "sha256": SHA256,
        "article_groups_crossing_boundaries": sum(
            len(values) > 1 for values in article_splits.values()
        ),
        "duplicates_removed": deduplicated,
        "splits": stats,
    }
    (output / "splits.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


def main() -> None:
    """Parse paths and prepare the archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, default=Path("work/civil-comments-train.csv.gz")
    )
    parser.add_argument("--out", type=Path, default=Path("work/splits"))
    options = parser.parse_args()
    if not options.archive.exists():
        download(options.archive)
    prepare_splits(options.archive, options.out)


if __name__ == "__main__":
    main()
