"""Results schema version 2 and the report's pooling, against hand-computed values."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training" / "metaworld"))
from report import mean_interval, pool  # noqa: E402
from results_schema import SCHEMA, SCHEMA_V2, as_v2, check_rows  # noqa: E402


def _row(**kw: object) -> dict:
    row = {
        "lab": "obuda",
        "setting": "simulation",
        "task": "reach-v3",
        "model": "smolvla",
        "n_demos": 25,
        "train_seed": 1000,
        "eval_seed": 1000,
        "successes": 10,
        "episodes": 20,
        "success_rate": 0.5,
        "train_wall_s": None,
        "eval_wall_s": 1.0,
        "protocol_hash": "abc",
        "smoke": False,
        "condition": "carma",
        "asks": 4,
        "retrieves": 10,
        "zone_violations": 2,
        "robot_s": 100.0,
        "operator_s": 40.0,
        "time_cost_s": 200.0,
    }
    row.update(kw)
    return row


def test_v2_rows_are_checked_for_their_layer_fields() -> None:
    check_rows([_row()], SCHEMA_V2)
    bad = _row()
    del bad["asks"]
    with pytest.raises(ValueError, match="lacks"):
        check_rows([bad], SCHEMA_V2)
    with pytest.raises(ValueError, match="more violating"):
        check_rows([_row(zone_violations=21)], SCHEMA_V2)
    with pytest.raises(ValueError, match="unknown results schema"):
        check_rows([_row()], "carma-metaworld-result/9")


def test_a_v1_row_reads_as_policy_only() -> None:
    v1 = {k: v for k, v in _row().items() if k not in ("condition", "asks", "retrieves",
          "zone_violations", "robot_s", "operator_s", "time_cost_s")}  # fmt: skip
    check_rows([v1], SCHEMA)
    up = as_v2(v1)
    assert up["condition"] == "policy_only" and up["zone_violations"] is None


def test_mean_interval_by_hand() -> None:
    mean, lo, hi = mean_interval([1.0, 2.0, 3.0])
    assert mean == 2.0
    assert hi - mean == pytest.approx(4.303 * 1.0 / 3**0.5)
    assert mean_interval([5.0])[1] != mean_interval([5.0])[1]  # nan


def test_pool_by_condition_and_task() -> None:
    rows = [
        _row(successes=10, zone_violations=2, time_cost_s=200.0),
        _row(successes=14, success_rate=0.7, zone_violations=0, time_cost_s=100.0,
             eval_seed=1020),
        _row(condition="no_memory", asks=0, retrieves=0, zone_violations=8),
    ]  # fmt: skip
    cells = {c["condition"]: c for c in pool(rows)}
    carma = cells["carma"]
    assert (carma["successes"], carma["episodes"], carma["runs"]) == (24, 40, 2)
    assert carma["violation_rate"] == pytest.approx(2 / 40)
    assert carma["time_cost_s_per_episode"][0] == pytest.approx((10.0 + 5.0) / 2)
    assert (carma["run_min"], carma["run_max"]) == (0.5, 0.7)
    assert cells["no_memory"]["violation_rate"] == pytest.approx(0.4)
    by_task = pool(rows + [_row(task="push-v3")], by_task=True)
    assert {(c["condition"], c["task"]) for c in by_task} == {
        ("carma", "reach-v3"), ("carma", "push-v3"), ("no_memory", "reach-v3")
    }  # fmt: skip
