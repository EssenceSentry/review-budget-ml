"""Train and load the benchmark's two scoring models."""

from __future__ import annotations

import itertools
import json
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from transformers import AutoModelForSequenceClassification, AutoTokenizer

CHECKPOINT = "google/bert_uncased_L-2_H-128_A-2"
REVISION = "30b0a37ccaaa32f332884b96992754e246e48c5f"
SEED = 2718
THREADS = 4
MAX_TOKENS = 96
MODELS = ("tfidf", "tiny_bert")
type Scores = NDArray[np.float64]
type Scorer = Callable[[list[str]], Scores]


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Read a JSON Lines split file."""
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def batches[T](values: Sequence[T], size: int) -> Iterator[list[T]]:
    """Yield successive nonempty batches in input order."""
    for batch in itertools.batched(values, size):
        yield list(batch)


def fit_baseline(texts: list[str], labels: list[int], destination: Path) -> None:
    """Fit the frozen TF-IDF plus logistic regression baseline."""
    model = Pipeline(
        [
            (
                "features",
                TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60_000),
            ),
            ("classifier", LogisticRegression(C=1.0, max_iter=300, random_state=SEED)),
        ],
    )
    with threadpool_limits(THREADS):
        model.fit(texts, labels)
    joblib.dump(model, destination)


def tokenize(tokenizer: Any, texts: list[str]) -> dict[str, torch.Tensor]:
    """Prepare an input batch for BERT."""
    return dict(
        tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_TOKENS,
            return_tensors="pt",
        )
    )


def fit_candidate(texts: list[str], labels: list[int], destination: Path) -> None:
    """Fine-tune the pinned compact transformer for the fixed two epochs."""
    torch.set_num_threads(THREADS)
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        CHECKPOINT,
        revision=REVISION,
        num_labels=2,
        use_safetensors=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0002)
    weights = torch.tensor([1.0, 3.0])
    rng = np.random.default_rng(SEED)
    model.train()
    for epoch in range(1, 3):
        losses = []
        for step, batch in enumerate(
            batches(rng.permutation(len(texts)).tolist(), 64), 1
        ):
            features = tokenize(tokenizer, [texts[index] for index in batch])
            targets = torch.tensor([labels[index] for index in batch])
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(
                model(**features).logits, targets, weight=weights
            )
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            if step % 100 == 0:
                print(
                    f"BERT epoch {epoch}, step {step}, "
                    f"running loss {np.mean(losses):.4f}",
                    flush=True,
                )
        print(
            f"BERT epoch {epoch} finished, mean loss {np.mean(losses):.4f}", flush=True
        )
    model.save_pretrained(destination, safe_serialization=True)
    tokenizer.save_pretrained(destination)


def train(splits: Path, output: Path) -> None:
    """Fit both models using the training split only."""
    rows = read_rows(splits / "train.jsonl")
    texts = [row["text"] for row in rows]
    labels = [row["label"] for row in rows]
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    fit_baseline(texts, labels, output / "tfidf.joblib")
    print(
        f"TF-IDF trained on {len(texts):,} rows in "
        f"{time.perf_counter() - started:.1f} seconds",
        flush=True,
    )
    started = time.perf_counter()
    fit_candidate(texts, labels, output / "tiny_bert")
    print(f"BERT trained in {time.perf_counter() - started:.1f} seconds", flush=True)


def build_scorer(name: str, models: Path) -> Scorer:
    """Return a CPU scorer for locally trained model artifacts."""
    if name == "tfidf":
        model = joblib.load(models / "tfidf.joblib")
        return lambda texts: np.asarray(
            model.predict_proba(texts)[:, 1], dtype=np.float64
        )
    torch.set_num_threads(THREADS)
    tokenizer = AutoTokenizer.from_pretrained(
        models / "tiny_bert", local_files_only=True
    )
    candidate = AutoModelForSequenceClassification.from_pretrained(
        models / "tiny_bert",
        local_files_only=True,
        use_safetensors=True,
    ).eval()

    def score(texts: list[str]) -> Scores:
        with torch.inference_mode():
            logits = candidate(**tokenize(tokenizer, texts)).logits
            return np.asarray(logits.softmax(dim=1)[:, 1].numpy(), dtype=np.float64)

    return score


def score_with_timing(
    scorer: Scorer, texts: list[str]
) -> tuple[Scores, dict[str, float]]:
    """Score in order and measure warmed full-batch CPU inference."""
    chunks = list(batches(texts, 32))
    results = []
    timings = []
    with threadpool_limits(THREADS):
        scorer(chunks[0])
        for chunk in chunks:
            started = time.perf_counter()
            results.append(scorer(chunk))
            if len(chunk) == 32:
                timings.append((time.perf_counter() - started) * 1000)
    p50, p95 = np.quantile(timings, [0.50, 0.95])
    return np.concatenate(results), {"p50_ms": float(p50), "p95_ms": float(p95)}
