"""The results file every evaluation writes, and the interval used to report it.

One JSON file per evaluated checkpoint or study run, documented in
``docs/metaworld-collaboration.md`` and ``docs/carma-integration.md``. Its
``rows`` are flat, with the fields both labs need to merge results into one
table; everything else in the file is provenance.

- ``carma-metaworld-result/1``: one row per task of a plain protocol evaluation
  (task, model, N demos, seed, successes, episodes, success rate, wall-clock,
  protocol hash, lab, setting).
- ``carma-metaworld-result/2``: version 1's fields plus the decision layer's:
  ``condition``, ``asks``, ``retrieves``, ``zone_violations`` (episodes that
  entered the keep-out box), ``robot_s``, ``operator_s`` and ``time_cost_s``
  (seconds summed over the row's episodes). One row per task, condition and
  seed set. A version-1 row reads as a version-2 row with condition
  ``policy_only`` and no layer counts (:func:`as_v2`).

This is a proposal: NTUST's own format is to be matched once they send it
(see the collaboration doc), and the schema version is bumped when it changes.
"""

from __future__ import annotations

import math
from typing import Any

SCHEMA = "carma-metaworld-result/1"
SCHEMA_V2 = "carma-metaworld-result/2"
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
LAYER_FIELDS = (
    "condition",
    "asks",
    "retrieves",
    "zone_violations",
    "robot_s",
    "operator_s",
    "time_cost_s",
)
ROW_FIELDS_V2 = ROW_FIELDS + LAYER_FIELDS
#: The condition of a row that ran the policy alone, without the layer.
POLICY_ONLY = "policy_only"


def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score 95% interval of a success proportion; (nan, nan) for n = 0."""
    if n == 0:
        return (math.nan, math.nan)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def diff_interval(s1: int, n1: int, s2: int, n2: int, z: float = 1.959964) -> tuple[float, float]:
    """Difference p1 - p2 and its 95% normal-approximation half-width, as NTUST report it."""
    p1, p2 = s1 / n1, s2 / n2
    return (p1 - p2, z * math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2))


def check_rows(rows: list[dict[str, Any]], schema: str = SCHEMA) -> None:
    """Raise if a row lacks a field of ``schema`` or its counts are inconsistent."""
    fields = ROW_FIELDS_V2 if schema == SCHEMA_V2 else ROW_FIELDS
    if schema not in (SCHEMA, SCHEMA_V2):
        raise ValueError(f"unknown results schema {schema!r}")
    for row in rows:
        missing = [f for f in fields if f not in row]
        if missing:
            raise ValueError(f"row for {row.get('task')} lacks {missing}")
        if row["episodes"] and abs(row["success_rate"] - row["successes"] / row["episodes"]) > 1e-9:
            raise ValueError(
                f"row for {row['task']}: success_rate does not match successes/episodes"
            )
        if schema == SCHEMA_V2:
            for key in ("asks", "retrieves", "zone_violations"):
                if row[key] is not None and not 0 <= row[key]:
                    raise ValueError(f"row for {row['task']}: negative {key}")
            if row["zone_violations"] is not None and row["zone_violations"] > row["episodes"]:
                raise ValueError(f"row for {row['task']}: more violating episodes than episodes")


def as_v2(row: dict[str, Any]) -> dict[str, Any]:
    """A version-1 row as a version-2 row: condition ``policy_only``, no layer counts."""
    out = dict(row)
    out.setdefault("condition", POLICY_ONLY)
    for key in LAYER_FIELDS[1:]:
        out.setdefault(key, None)
    return out
