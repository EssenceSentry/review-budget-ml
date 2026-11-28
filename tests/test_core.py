from math import inf, nan

import pytest

from review_budget_ml.core import QueueScore, choose_queue, promote_candidate


def test_queue_sorts_scores_and_breaks_ties_by_id() -> None:
    scores = [QueueScore("b", 0.5), QueueScore("c", 0.7), QueueScore("a", 0.5)]
    assert [row.id for row in choose_queue(iter(scores), 2)] == ["c", "a"]


def test_empty_and_short_queues() -> None:
    assert choose_queue([], 2) == []
    row = QueueScore("only", 0.1)
    assert choose_queue([row], 4) == [row]


@pytest.mark.parametrize("bad", [-1, 0])
def test_budget_must_be_positive(bad: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        choose_queue([], bad)


@pytest.mark.parametrize("bad", [nan, inf, -inf])
def test_invalid_scores_are_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        choose_queue([QueueScore("a", bad)], 1)


def test_ids_are_required_and_unique() -> None:
    with pytest.raises(ValueError, match="Empty"):
        choose_queue([QueueScore(" ", 1.0)], 1)
    with pytest.raises(ValueError, match="Duplicate"):
        choose_queue([QueueScore("a", 1.0), QueueScore("a", 2.0)], 1)


@pytest.mark.parametrize(
    ("lower_bound", "latency", "expected"),
    [(2.0, 200.0, True), (1.99, 100.0, False), (3.0, 200.01, False)],
)
def test_promotion_requires_both_gates(
    lower_bound: float, latency: float, expected: bool
) -> None:
    assert promote_candidate(lower_bound, latency) is expected
