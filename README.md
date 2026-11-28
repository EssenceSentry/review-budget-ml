![Review Budget ML. The paired 95% interval for Tiny BERT’s gain was −4 to +8 positives per 100 reviews. The decision was to keep TF-IDF.](.github/assets/banner.svg)

# Review Budget ML

[![CI](https://github.com/EssenceSentry/review-budget-ml/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/EssenceSentry/review-budget-ml/actions/workflows/ci.yml)

**Which model should rank 100 comments for human review?** I built and
evaluated a TF-IDF baseline and a fine-tuned two-layer BERT on public Civil
Comments data. The queue ranks comments for review against crowd labels.

| Holdout results | TF-IDF | Tiny BERT |
| --- | ---: | ---: |
| Labeled positives in 25 reviews | 25 | 25 |
| **Labeled positives in 100 reviews** | **96** | **97** |
| Labeled positives in 250 reviews | 211 | 223 |
| CPU p95 per warmed 32-comment batch | 1.3 ms | 6.4 ms |

**Decision.** Keep TF-IDF for the 100-comment queue. Tiny BERT recovered one
more labeled positive in the later holdout, with a paired 95% article
bootstrap interval from −4 to +8. The release rule required the lower endpoint
to reach +2. The latency requirement passed, and the two queues shared only
50 comments. The larger 250-comment budget is a reason to evaluate a different
operating point prospectively.

[Read the release decision](docs/release-decision.md) ·
[See the frozen protocol](docs/protocol.md) ·
[Inspect the recorded result](evidence/report.json)

## Compare the queues in a browser

**[Open the holdout in Semantic Instruments](https://essencesentry.github.io/semantic-instruments/?dataset=https%3A%2F%2Fessencesentry.github.io%2Freview-budget-ml%2Fholdout%2Fmanifest.json#rank)**
and compare **TF-IDF baseline** with **Tiny BERT** at 100 reviews. The
[downloadable package](https://github.com/EssenceSentry/review-budget-ml/raw/refs/heads/main/evidence/civil-comments-holdout.silab)
also works via **Data laboratory → Load your dataset**. It contains both
scores, reference labels, article identifiers, and comment lengths.

## Reproduce

From a checkout with Python 3.12 or newer and uv:

```sh
uv sync --locked --extra experiment
uv run --no-sync python experiments/prepare.py
uv run --no-sync python experiments/run.py train
uv run --no-sync python experiments/run.py evaluate
```

The first command with `prepare.py` downloads the 273 MB public gzip and verifies
the SHA-256. Training downloads a pinned BERT checkpoint. The audit writes
`work/evaluation/report.json` and a browser package. The [protocol](docs/protocol.md)
defines the date and article filters, label, model parameters, and release rule.

## Score and build a queue

Create a JSON Lines file with a unique string `id` and `text` per record. Train
the models first. Use a locally trained TF-IDF artifact for the recommended queue.

```sh
uv run --no-sync python experiments/run.py score comments.jsonl --model tfidf > scores.csv
uv run --no-sync review-budget-ml queue scores.csv --budget 100 > queue.csv
```

The scorer emits IDs and ranking scores. Queue selection validates inputs and
breaks ties by ID. A separate human review step assigns actions. The benchmark
covers historical news comments and reports agreement and comment length slices.
