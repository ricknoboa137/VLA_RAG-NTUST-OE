"""Fit the uncertainty's logistic curve on demonstrations the backbone never saw.

    python -m carma_metaworld.calibrate [--out training/results/<date>_carma-calibration]

The backbone (``backbone`` in the study file) was trained on the first
``n_demos`` demonstrations of each task. Demonstrations ``fit_demos`` and
``test_demos`` (both after ``n_demos``) were never shown to it. On every
``frame_stride``-th frame of each, the backbone draws K chunks from the
recorded image and state; the draws' spread is the input, and whether the first
draw's mean absolute error against the demonstration's next actions exceeds
the threshold (the median error of the fit half) is the outcome.

The curve is fitted on the fit half only. Brier score, expected calibration
error, reliability bins and the area under the ROC curve are reported on both
halves, next to the Brier score of always predicting the fit half's base rate.
Calibration is claimed only if it holds on the held-out half.

Output: the ``calibration`` section of ``training/metaworld/carma_fitted.json``
and, with ``--out``, a CSV of every query (task, demonstration, frame, spread,
error) and the same summary as JSON.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from typing import Any

import numpy as np

from carma_metaworld.env import make_env, read_demos, task_demos
from carma_metaworld.observation import arm_observation
from carma_metaworld.smolvla import SmolVLASampler, load_policy
from carma_metaworld.study import REPO, demo_positions, load_study, protocol_module, write_fitted
from carma_metaworld.uncertainty import (
    brier,
    chunk_error,
    chunk_spread,
    expected_calibration_error,
    fit_logistic,
    reliability,
)


def roc_auc(score: np.ndarray, label: np.ndarray) -> float:
    """Probability that a random positive outscores a random negative (ties count half)."""
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def checkpoint_of(study: dict[str, Any]) -> tuple[Path, dict[str, str]]:
    """The backbone's last checkpoint and the rename map its model uses."""
    run = REPO / study["backbone"]["run"]
    record = json.loads((run / "train_record.json").read_text(encoding="utf-8"))
    rename = protocol_module().load_protocol()["models"][study["backbone"]["model"]]["rename_map"]
    return REPO / record["checkpoint"], rename


def half_demos(study: dict[str, Any], task: str, which: str) -> list[tuple[int, int]]:
    """(local episode, 1-based demonstration number) of one half (``fit`` or ``test``)."""
    first, last = study["uncertainty"][f"{which}_demos"]
    episodes = task_demos(task, demo_positions(first, last))
    return list(zip(episodes, range(first, last + 1), strict=True))


def main() -> int:
    """Draw, measure, fit and report."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, help="folder for the per-query CSV and summary")
    parser.add_argument("--tasks", help="comma-separated subset (default: every protocol task)")
    smoke = parser.add_argument_group("smoke test (writes nothing to carma_fitted.json)")
    smoke.add_argument("--checkpoint", type=Path, help="another checkpoint than the backbone's")
    smoke.add_argument("--device", default="cuda")
    smoke.add_argument("--limit-demos", type=int, help="demonstrations per half")
    args = parser.parse_args()
    is_smoke = bool(args.checkpoint or args.limit_demos or args.device != "cuda")
    from PIL import Image

    study = load_study()
    unc = study["uncertainty"]
    protocol = protocol_module().load_protocol()
    tasks = args.tasks.split(",") if args.tasks else list(protocol["tasks"])
    checkpoint, rename = (
        checkpoint_of(study)
        if args.checkpoint is None
        else (
            args.checkpoint,
            protocol["models"][study["backbone"]["model"]]["rename_map"],
        )
    )
    parts = load_policy(checkpoint, rename, tasks[0], device=args.device)
    rng = np.random.default_rng(study["eval"]["rng_seed"])
    rows: list[dict[str, Any]] = []
    for task in tasks:
        env = make_env(task)  # only for the task's instruction, as the evaluation gives it
        text = env.task_description
        env.close()
        sampler = SmolVLASampler(parts, text)
        for which in ("fit", "test"):
            members = half_demos(study, task, which)[: args.limit_demos]
            demos = read_demos([e for e, _ in members], images=True)
            for episode, number in members:
                demo = demos[episode]
                for frame in range(0, len(demo["state"]), unc["frame_stride"]):
                    pixels = np.asarray(Image.open(io.BytesIO(demo["png"][frame])).convert("RGB"))
                    env_obs = {"pixels": pixels, "agent_pos": demo["state"][frame]}
                    obs = arm_observation(env_obs, t=0.0, instruction=text)
                    draws = sampler(obs, unc["draws_k"], rng)
                    rows.append(
                        {
                            "task": task,
                            "half": which,
                            "demo": number,
                            "frame": frame,
                            "spread": chunk_spread(draws),
                            "error": chunk_error(draws[0], demo["action"][frame:]),
                        }
                    )
        print(f"{task}: {sum(r['task'] == task for r in rows)} queries", flush=True)

    fit = [r for r in rows if r["half"] == "fit"]
    test = [r for r in rows if r["half"] == "test"]
    tau = float(np.median([r["error"] for r in fit]))

    def arrays(part: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        x = np.array([r["spread"] for r in part])
        y = np.array([1.0 if r["error"] > tau else 0.0 for r in part])
        return x, y

    xf, yf = arrays(fit)
    xt, yt = arrays(test)
    cal = fit_logistic(xf, yf)
    pf, pt = cal.predict(xf), cal.predict(xt)
    base = float(yf.mean())

    def scores(p: np.ndarray, y: np.ndarray, x: np.ndarray) -> dict[str, Any]:
        return {
            "n": len(y),
            "wrong_rate": float(y.mean()),
            "brier": brier(p, y),
            "brier_base_rate": brier(np.full_like(y, base), y),
            "ece": expected_calibration_error(p, y),
            "auc_spread": roc_auc(x, y),
            "reliability": reliability(p, y),
        }

    per_task = {}
    for task in tasks:
        part = [r for r in test if r["task"] == task]
        x, y = arrays(part)
        per_task[task] = {
            "n": len(y),
            "wrong_rate": float(y.mean()),
            "brier": brier(cal.predict(x), y),
            "brier_base_rate": brier(np.full_like(y, base), y),
            "auc_spread": roc_auc(x, y),
        }
    summary = {
        "intercept": cal.intercept,
        "slope": cal.slope,
        "wrong_threshold": tau,
        "draws_k": unc["draws_k"],
        "checkpoint": checkpoint.resolve().relative_to(REPO.resolve()).as_posix()
        if checkpoint.resolve().is_relative_to(REPO.resolve())
        else "outside the repository (smoke)",
        "smoke": is_smoke,
        "fit": scores(pf, yf, xf),
        "test": scores(pt, yt, xt),
        "test_per_task": per_task,
    }
    if not is_smoke:
        write_fitted("calibration", summary)
    f, t = summary["fit"], summary["test"]
    print(
        f"u = logistic({cal.intercept:.3f} + {cal.slope:.3f} * spread); wrong = error > "
        f"{tau:.4f}\nfit  n={f['n']} Brier {f['brier']:.4f} (base rate {f['brier_base_rate']:.4f})"
        f" ECE {f['ece']:.4f} AUC {f['auc_spread']:.3f}\n"
        f"test n={t['n']} Brier {t['brier']:.4f} (base rate {t['brier_base_rate']:.4f})"
        f" ECE {t['ece']:.4f} AUC {t['auc_spread']:.3f}"
    )
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "calibration_queries.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (args.out / "calibration.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
