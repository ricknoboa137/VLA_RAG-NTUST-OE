"""Pool results files into the protocol's table: success by model and N, with 95% intervals.

    python training/metaworld/report.py runs/metaworld/*/result.json [--out table.json]
    python training/metaworld/report.py runs/carma/*/result.json --by-task   # layer study

Each cell pools every training seed's episodes (3 seeds x 200 episodes = 600 in
the full grid) and gives the Wilson 95% interval of the pooled rate and the
lowest and highest single seed, as NTUST's table does. Results files from more
than one protocol hash are refused, as are smoke results unless ``--smoke``.
Files from either lab merge as long as their ``rows`` follow ``results_schema``.

Rows of the decision-layer study (schema version 2) are pooled per condition
as well. Success and zone-violation rates pool episodes (Wilson interval, plus
the lowest and highest run); asks, retrievals and time cost are per episode,
given as the mean over runs (one run = one task and seed set) with a 95%
t-interval over those runs. ``--by-task`` keeps tasks apart.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results_schema import SCHEMA, as_v2, check_rows, wilson

# Two-sided 95% Student t quantiles for 1-30 degrees of freedom; 1.96 beyond.
_T95 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)  # fmt: skip


def mean_interval(values: list[float]) -> tuple[float, float, float]:
    """Mean and its 95% t-interval; the interval is (nan, nan) for fewer than two values."""
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return (mean, math.nan, math.nan)
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    half = (_T95[n - 2] if n - 1 <= len(_T95) else 1.959964) * sd / math.sqrt(n)
    return (mean, mean - half, mean + half)


def pool(rows: list[dict[str, Any]], by_task: bool = False) -> list[dict[str, Any]]:
    """One cell per (lab, setting, model, N, condition[, task]), pooled over seeds and runs."""
    cells: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = (r["lab"], r["setting"], r["model"], r["n_demos"], r["condition"])
        cells[key + ((r["task"],) if by_task else ())].append(r)
    out = []
    for key, members in sorted(cells.items()):
        lab, setting, model, n, condition = key[:5]
        seeds: dict[int, list[int]] = defaultdict(lambda: [0, 0])
        for r in members:
            seeds[r["train_seed"]][0] += r["successes"]
            seeds[r["train_seed"]][1] += r["episodes"]
        s = sum(r["successes"] for r in members)
        e = sum(r["episodes"] for r in members)
        rates = [r["successes"] / r["episodes"] for r in members]
        lo, hi = wilson(s, e)
        cell: dict[str, Any] = {
            "lab": lab,
            "setting": setting,
            "model": model,
            "n_demos": n,
            "condition": condition,
            "seeds": sorted(seeds),
            "runs": len(members),
            "successes": s,
            "episodes": e,
            "success_rate": s / e,
            "ci95_wilson": [lo, hi],
            "seed_min": min(v[0] / v[1] for v in seeds.values()),
            "seed_max": max(v[0] / v[1] for v in seeds.values()),
            "run_min": min(rates),
            "run_max": max(rates),
        }
        if by_task:
            cell["task"] = key[5]
        if all(r["zone_violations"] is not None for r in members):
            v = sum(r["zone_violations"] for r in members)
            vlo, vhi = wilson(v, e)
            cell["zone_violations"] = v
            cell["violation_rate"] = v / e
            cell["violation_ci95_wilson"] = [vlo, vhi]
            for name in ("asks", "retrieves", "operator_s", "time_cost_s"):
                cell[f"{name}_per_episode"] = mean_interval(
                    [r[name] / r["episodes"] for r in members]
                )
        out.append(cell)
    return out


def _pct(x: float) -> str:
    return f"{100 * x:5.1f}"


def main() -> int:
    """Print the pooled table and optionally write it as JSON."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true", help="allow smoke results")
    parser.add_argument("--by-task", action="store_true", help="one cell per task as well")
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    hashes: set[str] = set()
    for path in args.results:
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("smoke") and not args.smoke:
            raise SystemExit(f"{path} is a smoke result; pass --smoke to include it")
        check_rows(result["rows"], result.get("schema", SCHEMA))
        hashes.add(result["protocol_hash"])
        rows.extend(as_v2(r) for r in result["rows"])
    if len(hashes) > 1:
        raise SystemExit(f"results come from different protocols: {sorted(hashes)}")
    table = pool(rows, by_task=args.by_task)
    for c in table:
        where = f" {c['task']:16s}" if args.by_task else ""
        line = (
            f"{c['lab']:6s} {c['setting']:10s} {c['model']:8s} N={c['n_demos']:<3d}"
            f"{where} {c['condition']:24s} success {_pct(c['success_rate'])}% "
            f"({c['successes']}/{c['episodes']}, 95% {_pct(c['ci95_wilson'][0])}-"
            f"{_pct(c['ci95_wilson'][1])})"
        )
        if "violation_rate" in c:
            t, tlo, thi = c["time_cost_s_per_episode"]
            line += (
                f"  violations {_pct(c['violation_rate'])}% "
                f"(95% {_pct(c['violation_ci95_wilson'][0])}-"
                f"{_pct(c['violation_ci95_wilson'][1])})"
                f"  asks/ep {c['asks_per_episode'][0]:.2f}"
                f"  retrieves/ep {c['retrieves_per_episode'][0]:.2f}"
                f"  time/ep {t:.1f} s (95% {tlo:.1f}-{thi:.1f})"
            )
        else:
            line += f" seeds {_pct(c['seed_min'])}-{_pct(c['seed_max'])}"
        print(line)
    if args.out:
        args.out.write_text(
            json.dumps({"protocol_hash": hashes.pop(), "cells": table}, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
