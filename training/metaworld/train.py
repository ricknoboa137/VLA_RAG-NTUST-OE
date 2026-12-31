"""Train one protocol configuration: a model, a demonstration count N and a seed.

    python training/metaworld/train.py --model act --n 50 --seed 1000

Every scientific setting comes from ``protocol.yaml``: the model's flags, steps
and batch size, the dataset, the N-split and the logging and checkpoint
frequency. The command it builds is ``training/measure_train.py`` (LeRobot's
``lerobot-train`` plus a peak-memory record and the Windows checkpoint-link
fix) with those arguments, run offline (``protocol.offline_env``).

``--steps`` shortens a run for a smoke test; such a run is tagged ``smoke`` in
its name and record and must not be reported as a protocol result.
``--vram-limit-gib`` caps PyTorch's allocator so a batch that does not fit
fails instead of spilling into shared memory (README.md, "GPU memory cap").

Writes ``runs/metaworld/<run>/train/`` (LeRobot's output), ``train.log`` and
``train_record.json``: protocol hash, commit, command, wall-clock, steps per
second (from LeRobot's own per-step timers), peak memory and last loss.

The N=10 and N=25 runs pass their episodes as ``--dataset.episodes`` and keep
the statistics of all 500 episodes for normalisation, as NTUST do; this is why
this script does not use ``measure_train.py --split``, which recomputes them.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol import (
    REPO,
    RunName,
    episodes_for_n,
    git_state,
    load_protocol,
    offline_env,
    protocol_hash,
    software_versions,
)

RUNS = REPO / "runs" / "metaworld"
_STEP_LINE = re.compile(
    r"step:(\S+).*?loss:([0-9.]+).*?updt_s:([0-9.]+).*?data_s:([0-9.]+)"
)


def build_args(
    protocol: dict[str, Any], model: str, n: int, seed: int, steps: int, out: Path
) -> list[str]:
    """The ``measure_train.py`` arguments for one run."""
    spec = protocol["models"][model]
    ds = protocol["dataset"]
    tr = protocol["train"]
    args = list(spec["args"])
    if spec.get("rename_map"):
        args.append(f"--rename_map={json.dumps(spec['rename_map'])}")
    args += [
        f"--dataset.repo_id={ds['local_repo_id']}",
        f"--dataset.root={ds['local_root']}",
    ]
    if n != ds["demos_per_task"]:
        args.append(
            f"--dataset.episodes=[{','.join(str(i) for i in episodes_for_n(n))}]"
        )
    args += [
        f"--batch_size={spec['batch_size']}",
        f"--steps={steps}",
        f"--log_freq={min(tr['log_freq'], steps)}",
        f"--save_freq={min(tr['save_freq'], steps)}",
        f"--num_workers={tr['num_workers']}",
        f"--seed={seed}",
        "--policy.device=cuda",
        "--policy.push_to_hub=false",
        "--wandb.enable=false",
        f"--output_dir={(out / 'train').relative_to(REPO).as_posix()}",
        f"--job_name={out.name}",
        f"--measure-out={(out / 'train.measure.json').relative_to(REPO).as_posix()}",
    ]
    return args


def parse_log(text: str) -> dict[str, Any]:
    """Steps per second and the last loss from LeRobot's step lines.

    Speed is ``1 / mean(updt_s + data_s)`` over the logged intervals after the
    first (which includes warm-up), so model loading and indexing do not dilute it.
    """
    rows = [(float(m[2]), float(m[3]), float(m[4])) for m in _STEP_LINE.finditer(text)]
    if not rows:
        return {
            "steps_per_s": None,
            "loss_first": None,
            "loss_last": None,
            "logged_intervals": 0,
        }
    timed = rows[1:] or rows
    per_step = sum(u + d for _, u, d in timed) / len(timed)
    return {
        "steps_per_s": round(1.0 / per_step, 3) if per_step > 0 else None,
        "data_s_share": round(
            sum(d for _, _, d in timed) / max(1e-9, sum(u + d for _, u, d in timed)), 3
        ),
        "loss_first": rows[0][0],
        "loss_last": rows[-1][0],
        "logged_intervals": len(rows),
    }


def main() -> int:
    """Run one configuration and write its record."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--n", type=int, required=True, help="demonstrations per task")
    parser.add_argument("--seed", type=int, required=True, help="training seed")
    parser.add_argument(
        "--steps", type=int, help="override for a smoke test; tags the run 'smoke'"
    )
    parser.add_argument("--vram-limit-gib", type=float, default=7.6)
    args = parser.parse_args()

    protocol = load_protocol()
    if args.model not in protocol["models"]:
        raise SystemExit(
            f"unknown model {args.model}; protocol has {sorted(protocol['models'])}"
        )
    if args.n not in protocol["demo_counts"]:
        raise SystemExit(
            f"N={args.n} is not in the protocol's demo_counts {protocol['demo_counts']}"
        )
    spec = protocol["models"][args.model]
    smoke = args.steps is not None and args.steps != spec["steps"]
    steps = args.steps if args.steps is not None else spec["steps"]
    name = RunName(args.model, args.n, args.seed, "smoke" if smoke else "")
    out = RUNS / str(name)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "train").exists():
        raise SystemExit(f"{out / 'train'} exists; remove it to retrain")

    cmd = [
        sys.executable,
        # Relative to the repo (the cwd below), so the record carries no machine path.
        "training/measure_train.py",
        *build_args(protocol, args.model, args.n, args.seed, steps, out),
        f"--vram-limit-gib={args.vram_limit_gib}",
        # LeRobot 0.6.1 decodes every image of an action chunk's rows; 0.7.0 does
        # not. Same samples, about 100x faster reads (training/lerobot_fast_columns.py).
        "--fast-columns",
    ]
    print(" ".join(cmd[1:]), flush=True)
    t0 = time.perf_counter()
    with (out / "train.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            cmd,
            cwd=REPO,
            env=offline_env(),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    wall_s = time.perf_counter() - t0

    text = (out / "train.log").read_text(encoding="utf-8", errors="replace")
    measure_file = out / "train.measure.json"
    measure = (
        json.loads(measure_file.read_text(encoding="utf-8"))
        if measure_file.exists()
        else {}
    )
    record = {
        "run": str(name),
        "model": args.model,
        "n_demos": args.n,
        "train_seed": args.seed,
        "steps": steps,
        "batch_size": spec["batch_size"],
        "smoke": smoke,
        "protocol_hash": protocol_hash(protocol),
        **git_state(),
        "exit_code": proc.returncode,
        "train_wall_s": round(wall_s, 1),
        **parse_log(text),
        "peak_vram_allocated_gib": measure.get("peak_vram_allocated_gib"),
        "peak_vram_reserved_gib": measure.get("peak_vram_reserved_gib"),
        "vram_limit_gib": args.vram_limit_gib,
        "error": measure.get("error"),
        "gpu": measure.get("gpu"),
        "software": software_versions(),
        "checkpoint": (
            out / "train" / "checkpoints" / f"{steps:06d}" / "pretrained_model"
        )
        .relative_to(REPO)
        .as_posix(),
        "command": cmd[1:],
    }
    (out / "train_record.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        k: record[k]
        for k in (
            "run",
            "exit_code",
            "train_wall_s",
            "steps_per_s",
            "peak_vram_reserved_gib",
            "loss_last",
        )
    }
    print(json.dumps(summary))
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
