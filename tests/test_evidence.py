import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "evidence"


def test_public_package_reproduces_the_holdout_counts() -> None:
    report = json.loads((ROOT / "report.json").read_text(encoding="utf-8"))
    with zipfile.ZipFile(ROOT / "civil-comments-holdout.silab") as archive:
        manifest = json.loads(archive.read("manifest.json"))
    records = manifest["items"]
    assert len(records) == report["split_protocol"]["splits"]["holdout"]["comments"]
    assert len({record["id"] for record in records}) == len(records)
    assert all(record["split"] == "holdout" for record in records)
    at_budget = report["populations"]["holdout"]["positives_at_budget"]
    for k in (25, 100, 250):
        for model in ("tfidf", "tiny_bert"):
            # Use a separate stable sort to check the artifact rather than
            # calling the same queue helper the experiment used.
            by_id = sorted(records, key=lambda record: record["id"])
            ranked = sorted(
                by_id, key=lambda record: record["scores"][model], reverse=True
            )
            assert (
                sum(record["label"] for record in ranked[:k])
                == at_budget[str(k)][model]
            )
