"""Pure queue ordering and release-policy rules."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class QueueScore:
    """A scored record eligible for the human review queue.

    Attributes
    ----------
    id : str
        Stable identifier used to break score ties.
    score : float
        Finite ranking score, where larger means higher priority.
    """

    id: str
    score: float


def choose_queue(scores: Iterable[QueueScore], budget: int) -> list[QueueScore]:
    """Select the highest-scoring records with deterministic tie handling.

    Parameters
    ----------
    scores : Iterable[QueueScore]
        Records with unique IDs.
    budget : int
        Maximum number of records to select, greater than zero.

    Returns
    -------
    list[QueueScore]
        Up to budget records, ordered by descending score and ascending ID.

    Raises
    ------
    ValueError
        If the budget, IDs, or scores are invalid.
    """
    if budget < 1:
        raise ValueError("Review budget must be positive")
    rows = list(scores)
    identifiers: set[str] = set()
    for row in rows:
        if not row.id.strip():
            raise ValueError("Empty record ID")
        if row.id in identifiers:
            raise ValueError(f"Duplicate record ID {row.id!r}")
        if not math.isfinite(row.score):
            raise ValueError(f"Score for {row.id!r} must be finite")
        identifiers.add(row.id)
    return sorted(rows, key=lambda row: (-row.score, row.id))[:budget]


def promote_candidate(delta_lower_bound: float, p95_batch_ms: float) -> bool:
    """Apply the frozen release gate for the 100-review benchmark.

    Parameters
    ----------
    delta_lower_bound : float
        Lower endpoint of the paired interval for extra positives per 100.
    p95_batch_ms : float
        Warmed CPU p95 latency for 32 comments.

    Returns
    -------
    bool
        Whether the candidate should proceed to offline replay.
    """
    return delta_lower_bound >= 2 and p95_batch_ms <= 200
