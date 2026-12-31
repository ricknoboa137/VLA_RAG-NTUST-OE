"""The results file every evaluation writes, and the interval used to report it.

One JSON file per evaluated checkpoint, schema ``carma-metaworld-result/1``,
documented in ``docs/metaworld-collaboration.md``. Its ``rows`` are flat, one
per task, with the fields both labs need to merge results into one table
(task, model, N demos, seed, successes, episodes, success rate, wall-clock,
protocol hash, lab, setting); everything else in the file is provenance.

This is a proposal: NTUST's own format is to be matched once they send it
(see the collaboration doc), and the schema version is bumped when it changes.
"""

from __future__ import annotations

import math
from typing import Any

SCHEMA = "carma-metaworld-result/1"
ROW_FIELDS = (
    "lab",
    "setting",
    "task",
    "model",
    "n_demos",
    "train_seed",
    "eval_seed",
    "successes",
    "episodes",
    "success_rate",
    "train_wall_s",
    "eval_wall_s",
    "protocol_hash",
    "smoke",
)


def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score 95% interval of a success proportion; (nan, nan) for n = 0."""
    if n == 0:
        return (math.nan, math.nan)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def diff_interval(
    s1: int, n1: int, s2: int, n2: int, z: float = 1.959964
) -> tuple[float, float]:
    """Difference p1 - p2 and its 95% normal-approximation half-width, as NTUST report it."""
    p1, p2 = s1 / n1, s2 / n2
    return (p1 - p2, z * math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2))


def check_rows(rows: list[dict[str, Any]]) -> None:
    """Raise if a row lacks a field or its rate does not match its counts."""
    for row in rows:
        missing = [f for f in ROW_FIELDS if f not in row]
        if missing:
            raise ValueError(f"row for {row.get('task')} lacks {missing}")
        if (
            row["episodes"]
            and abs(row["success_rate"] - row["successes"] / row["episodes"]) > 1e-9
        ):
            raise ValueError(
                f"row for {row['task']}: success_rate does not match successes/episodes"
            )
