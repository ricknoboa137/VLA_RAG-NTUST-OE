"""Measure the stale frame 0 on every protocol task and evaluation seed, and check the fix.

    python training/metaworld/check_frame0.py --out training/results/<dated>/frame0_check

For every task and each of the evaluation's reset seeds (``eval.seed`` to
``eval.seed + episodes_per_task - 1``, the seeds ``lerobot-eval`` uses), two
environments are reset with the same seed, one with LeRobot's own reset and one
with ``frame0_fix``. Recorded per episode, all distances in metres:

- ``stale_shift_m``: the largest displacement of any body, geom or site between
  what frame 0 shows under the original reset and the true state after
  ``mj_forward``. This is the bug.
- ``stale_obs_m``: the same for the policy-visible 39-D observation (hand,
  gripper, objects, goal).
- ``fixed_shift_m``: the same displacement under the fixed reset; must be 0.
- ``qpos_equal``: joint positions and velocities identical under both resets
  (the fix changes no state, only what is computed from it).
- ``image_changed_frac``: fraction of frame-0 pixels that differ between the
  two resets. Two renders of the same state already differ in about 0.02% of
  pixels on this machine's OpenGL, so only a larger fraction means the scene moved.

On the first ``--rollout-seeds`` seeds of every task both environments then take
the same ``--rollout-steps`` uniform random actions, and the largest difference
in the policy state and in every body position (metres), and in the image, over
those steps is recorded: only frame 0 may change, up to round-off growth
(``ROLLOUT_TOL_M``).

Writes ``<out>.csv`` (one row per task and seed) and ``<out>.json`` (per task
and overall), and exits 1 if the fix leaves any shift or changes anything after
frame 0. Environments are closed explicitly after use: on Windows, an
environment garbage-collected while another renders can corrupt that one's
first frame.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frame0_fix
from protocol import load_protocol, set_offline_env

# Positions within this distance count as equal: mj_forward is deterministic, so
# the fixed frame should match to the last bit; the margin only absorbs float noise.
TOL_M = 1e-9
# After frame 0 the two runs may drift apart by round-off: the extra mj_forward
# leaves MuJoCo's constraint-solver warm start (qacc_warmstart) different by about
# 1e-14, and contact amplifies that over the following steps (push-v3: body
# positions about 7 micrometres apart after 30 steps; the other tasks 1e-11 m or
# less). Positions must agree to a tenth of a millimetre.
ROLLOUT_TOL_M = 1e-4


def _positions(sawyer: Any) -> np.ndarray:
    """World positions of every body, geom and site, stacked (n, 3)."""
    data = sawyer.data
    return np.concatenate([data.xpos, data.geom_xpos, data.site_xpos]).copy()


def _visible_obs(sawyer: Any) -> np.ndarray:
    """Hand, gripper, objects and goal as the policy-facing observation computes them."""
    return np.concatenate(
        [sawyer._get_curr_obs_combined_no_goal(), sawyer._get_pos_goal()]
    )


def _shift(sawyer: Any) -> tuple[float, float]:
    """Displacement of the current frame versus the state after ``mj_forward``.

    Runs ``mj_forward`` on the env: call it only once the frame has been used.
    """
    before, obs_before = _positions(sawyer), _visible_obs(sawyer)
    mujoco.mj_forward(sawyer.model, sawyer.data)
    after, obs_after = _positions(sawyer), _visible_obs(sawyer)
    return (
        float(np.linalg.norm(after - before, axis=1).max()),
        float(np.abs(obs_after - obs_before).max()),
    )


def _reset(env: Any, seed: int, fixed: bool) -> dict[str, Any]:
    if fixed:
        frame0_fix.install()
    else:
        frame0_fix.uninstall()
    obs, _ = env.reset(seed=seed)
    return obs


def check_task(
    task: str, seeds: list[int], rollout_seeds: int, rollout_steps: int
) -> list[dict[str, Any]]:
    """Rows for one task; see the module docstring."""
    from lerobot.envs.metaworld import MetaworldEnv

    original = MetaworldEnv(task, obs_type="pixels_agent_pos")
    fixed = MetaworldEnv(task, obs_type="pixels_agent_pos")
    rows: list[dict[str, Any]] = []
    try:
        for k, seed in enumerate(seeds):
            obs_o = _reset(original, seed, fixed=False)
            qpos_o = original._env.data.qpos.copy()
            qvel_o = original._env.data.qvel.copy()
            obs_f = _reset(fixed, seed, fixed=True)
            qpos_equal = bool(
                np.array_equal(qpos_o, fixed._env.data.qpos)
                and np.array_equal(qvel_o, fixed._env.data.qvel)
            )
            changed = np.any(obs_o["pixels"] != obs_f["pixels"], axis=2).mean()
            row: dict[str, Any] = {
                "task": task,
                "seed": seed,
                "qpos_equal": qpos_equal,
                "agent_pos_diff_m": float(
                    np.abs(obs_o["agent_pos"] - obs_f["agent_pos"]).max()
                ),
                "image_changed_frac": float(changed),
                "rollout_state_diff_m": "",
                "rollout_image_changed_frac": "",
            }
            row["stale_shift_m"], row["stale_obs_m"] = _shift(original._env)
            row["fixed_shift_m"], row["fixed_obs_m"] = _shift(fixed._env)
            if k < rollout_seeds:
                # Restart both from the same seed; _shift ran mj_forward on them.
                _reset(original, seed, fixed=False)
                _reset(fixed, seed, fixed=True)
                rng = np.random.default_rng(seed)
                state_diff, image_diff = 0.0, 0.0
                for _ in range(rollout_steps):
                    action = rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
                    o, *_ = original.step(action)
                    f, *_ = fixed.step(action)
                    state_diff = max(
                        state_diff, float(np.abs(o["agent_pos"] - f["agent_pos"]).max())
                    )
                    body_diff = np.linalg.norm(
                        original._env.data.xpos - fixed._env.data.xpos, axis=1
                    )
                    state_diff = max(state_diff, float(body_diff.max()))
                    image_diff = max(
                        image_diff,
                        float(np.any(o["pixels"] != f["pixels"], axis=2).mean()),
                    )
                row["rollout_state_diff_m"] = state_diff
                row["rollout_image_changed_frac"] = image_diff
            rows.append(row)
    finally:
        frame0_fix.uninstall()
        original.close()
        fixed.close()
    return rows


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-task maxima and the pass/fail verdict."""
    per_task: dict[str, dict[str, Any]] = {}
    for task in dict.fromkeys(r["task"] for r in rows):
        rs = [r for r in rows if r["task"] == task]
        rollouts = [r for r in rs if r["rollout_state_diff_m"] != ""]
        per_task[task] = {
            "episodes": len(rs),
            "stale_episodes": sum(r["stale_shift_m"] > TOL_M for r in rs),
            "stale_shift_m_max": max(r["stale_shift_m"] for r in rs),
            "stale_shift_m_min": min(r["stale_shift_m"] for r in rs),
            "stale_obs_m_max": max(r["stale_obs_m"] for r in rs),
            "fixed_shift_m_max": max(r["fixed_shift_m"] for r in rs),
            "fixed_obs_m_max": max(r["fixed_obs_m"] for r in rs),
            "qpos_equal_all": all(r["qpos_equal"] for r in rs),
            "agent_pos_diff_m_max": max(r["agent_pos_diff_m"] for r in rs),
            "image_changed_frac_max": max(r["image_changed_frac"] for r in rs),
            "rollouts": len(rollouts),
            "rollout_state_diff_m_max": max(
                (r["rollout_state_diff_m"] for r in rollouts), default=0.0
            ),
            "rollout_image_changed_frac_max": max(
                (r["rollout_image_changed_frac"] for r in rollouts), default=0.0
            ),
        }
    ok = all(
        t["fixed_shift_m_max"] <= TOL_M
        and t["fixed_obs_m_max"] <= TOL_M
        and t["qpos_equal_all"]
        and t["rollout_state_diff_m_max"] <= ROLLOUT_TOL_M
        for t in per_task.values()
    )
    return {
        "ok": ok,
        "tolerance_m": TOL_M,
        "rollout_tolerance_m": ROLLOUT_TOL_M,
        "affected_tasks": [t for t, s in per_task.items() if s["stale_episodes"] > 0],
        "per_task": per_task,
    }


def main() -> int:
    """Run the check over the protocol's tasks and evaluation seeds."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="output path without extension"
    )
    parser.add_argument("--rollout-seeds", type=int, default=3)
    parser.add_argument("--rollout-steps", type=int, default=30)
    args = parser.parse_args()

    set_offline_env()
    protocol = load_protocol()
    ev = protocol["eval"]
    seeds = list(range(ev["seed"], ev["seed"] + ev["episodes_per_task"]))
    rows: list[dict[str, Any]] = []
    for task in protocol["tasks"]:
        task_rows = check_task(task, seeds, args.rollout_seeds, args.rollout_steps)
        rows.extend(task_rows)
        worst = max(r["stale_shift_m"] for r in task_rows)
        fixed = max(r["fixed_shift_m"] for r in task_rows)
        print(
            f"{task:16s} stale frame-0 shift up to {100 * worst:6.2f} cm, after fix {fixed:.1e} m"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarise(rows)
    summary["seeds"] = seeds
    summary["rollout_seeds_per_task"] = args.rollout_seeds
    summary["rollout_steps"] = args.rollout_steps
    args.out.with_suffix(".json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"affected: {summary['affected_tasks']}; fix verified: {summary['ok']}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
