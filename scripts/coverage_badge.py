"""Turn a coverage.py JSON report into a shields.io endpoint badge.

The docs workflow runs it after the tests:

    python scripts/coverage_badge.py coverage.json docs/_build/html/coverage.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def badge(percent: float) -> dict[str, object]:
    """Describe a coverage badge in the shields.io endpoint format.

    Parameters
    ----------
    percent : float
        Covered share of lines and branches, from 0 to 100.

    Returns
    -------
    dict[str, object]
        The endpoint document.
    """
    color = "brightgreen" if percent >= 90 else "yellow" if percent >= 75 else "red"
    return {
        "schemaVersion": 1,
        "label": "coverage",
        "message": f"{percent:.0f}%",
        "color": color,
    }


def main(argv: list[str]) -> int:
    """Read a coverage report and write its badge.

    Parameters
    ----------
    argv : list[str]
        The report path and the badge path.

    Returns
    -------
    int
        Always 0.
    """
    report, target = (Path(arg) for arg in argv)
    percent = json.loads(report.read_text())["totals"]["percent_covered"]
    target.write_text(json.dumps(badge(percent)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
