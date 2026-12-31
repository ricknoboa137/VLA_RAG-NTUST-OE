"""The protocol's 27 runs (3 models x 3 demonstration counts x 3 seeds), in schedule order.

    python training/metaworld/grid.py            # list the runs and their state
    python training/metaworld/grid.py --run 0    # train and evaluate entry 0 only

The order puts first what a comparison with NTUST needs soonest: every model at
N=50 with seed 1000 (their headline column), then N=10 and N=25 with seed
1000, then the other two seeds in the same order. Each entry trains with
``train.py`` and evaluates with ``evaluate.py``; an entry whose ``result.json``
exists is done. One entry runs at a time, because a second job on the GPU halves
the speed of both and makes the recorded speed meaningless.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol import REPO, RunName, load_protocol

RUNS = REPO / "runs" / "metaworld"


def schedule() -> list[RunName]:
    """All protocol runs in schedule order (see the module docstring)."""
    protocol = load_protocol()
    models = list(protocol["models"])
    counts = sorted(
        protocol["demo_counts"], key=lambda n: (n != max(protocol["demo_counts"]), n)
    )
    out: list[RunName] = []
    for seed in protocol["train_seeds"]:
        for n in counts:
            out.extend(RunName(model, n, seed) for model in models)
    return out


def state(name: RunName) -> str:
    """``done``, ``trained`` or ``todo``."""
    run = RUNS / str(name)
    if (run / "result.json").exists():
        return "done"
    if (run / "train_record.json").exists():
        return "trained"
    return "todo"


def main() -> int:
    """List the schedule, or run one entry."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--run", type=int, help="index of the one entry to train and evaluate"
    )
    args = parser.parse_args()
    runs = schedule()
    if args.run is None:
        for i, name in enumerate(runs):
            print(f"{i:2d}  {name!s:22s} {state(name)}")
        return 0
    name = runs[args.run]
    here = Path(__file__).resolve().parent
    if state(name) == "todo":
        cmd = [sys.executable, str(here / "train.py"), "--model", name.model]
        cmd += ["--n", str(name.n), "--seed", str(name.seed)]
        if subprocess.run(cmd, cwd=REPO, check=False).returncode != 0:
            return 1
    if state(name) == "trained":
        cmd = [
            sys.executable,
            str(here / "evaluate.py"),
            "--run",
            str(RUNS / str(name)),
        ]
        return subprocess.run(cmd, cwd=REPO, check=False).returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
