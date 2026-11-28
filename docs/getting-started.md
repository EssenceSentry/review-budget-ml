# Getting started

Run from a clone with Python 3.12 and uv.

```sh
uv sync --locked --python 3.12 --extra experiment
uv run --no-sync python experiments/prepare.py
uv run --no-sync python experiments/run.py train
uv run --no-sync python experiments/run.py evaluate
```

The archive and model files go in `work/`. The output report includes split
sizes, the paired interval at capacity 100 and timing for both scorers.

To prioritize new comments, create a JSON Lines file with `id` and `text`
fields. Generate scores with your locally trained model. The queue command
accepts an `id,score` CSV and returns up to the requested budget.

```sh
uv run --no-sync python experiments/run.py score comments.jsonl --model tfidf > scores.csv
uv run --no-sync review-budget-ml queue scores.csv --budget 100
```

See the [release decision](release-decision.md) for the result and its scope.
