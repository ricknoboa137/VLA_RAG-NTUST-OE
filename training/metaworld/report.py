"""Pool results files into the protocol's table: success by model and N, with 95% intervals.

    python training/metaworld/report.py runs/metaworld/*/result.json [--out table.json]

Each cell pools every training seed's episodes (3 seeds x 200 episodes = 600 in
the full grid) and gives the Wilson 95% interval of the pooled rate and the
lowest and highest single seed, as NTUST's table does. Results files from more
than one protocol hash are refused, as are smoke results unless ``--smoke``.
Files from either lab merge as long as their ``rows`` follow ``results_schema``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results_schema import check_rows, wilson


def pool(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One cell per (lab, setting, model, N): pooled successes, interval and seed range."""
    cells: dict[tuple[Any, ...], dict[int, list[int]]] = defaultdict(
        lambda: defaultdict(lambda: [0, 0])
    )
    for r in rows:
        key = (r["lab"], r["setting"], r["model"], r["n_demos"])
        acc = cells[key][r["train_seed"]]
        acc[0] += r["successes"]
        acc[1] += r["episodes"]
    out = []
    for (lab, setting, model, n), seeds in sorted(cells.items()):
        s = sum(v[0] for v in seeds.values())
        e = sum(v[1] for v in seeds.values())
        rates = [v[0] / v[1] for v in seeds.values()]
        lo, hi = wilson(s, e)
        out.append(
            {
                "lab": lab,
                "setting": setting,
                "model": model,
                "n_demos": n,
                "seeds": sorted(seeds),
                "successes": s,
                "episodes": e,
                "success_rate": s / e,
                "ci95_wilson": [lo, hi],
                "seed_min": min(rates),
                "seed_max": max(rates),
            }
        )
    return out


def main() -> int:
    """Print the pooled table and optionally write it as JSON."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true", help="allow smoke results")
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    hashes: set[str] = set()
    for path in args.results:
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("smoke") and not args.smoke:
            raise SystemExit(f"{path} is a smoke result; pass --smoke to include it")
        check_rows(result["rows"])
        hashes.add(result["protocol_hash"])
        rows.extend(result["rows"])
    if len(hashes) > 1:
        raise SystemExit(f"results come from different protocols: {sorted(hashes)}")
    table = pool(rows)
    for c in table:
        print(
            f"{c['lab']:6s} {c['setting']:10s} {c['model']:8s} N={c['n_demos']:<3d} "
            f"{100 * c['success_rate']:5.1f}% ({c['successes']}/{c['episodes']}, "
            f"95% {100 * c['ci95_wilson'][0]:.1f}-{100 * c['ci95_wilson'][1]:.1f}, "
            f"seeds {100 * c['seed_min']:.1f}-{100 * c['seed_max']:.1f})"
        )
    if args.out:
        args.out.write_text(
            json.dumps({"protocol_hash": hashes.pop(), "cells": table}, indent=2)
            + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
