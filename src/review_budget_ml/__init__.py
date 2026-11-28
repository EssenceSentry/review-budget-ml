"""Train and audit classifiers that rank comments for a finite human review queue."""

from importlib.metadata import PackageNotFoundError, version

from review_budget_ml.core import QueueScore, choose_queue, promote_candidate

try:
    __version__ = version("review-budget-ml")
# Only reached when running from a source tree that was never installed.
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"

__all__ = ["QueueScore", "__version__", "choose_queue", "promote_candidate"]
