"""Evaluate a trained checkpoint under the protocol and write its results file.

    python training/metaworld/evaluate.py --run runs/metaworld/act_n50_s1000
    python training/metaworld/evaluate.py --run ... --original     # without the frame-0 fix

Runs LeRobot's ``lerobot-eval`` in this process with the protocol's settings:
every task, ``episodes_per_task`` episodes each, reset seeds ``eval.seed`` +
episode index (the same start positions for every model), at most 500 steps.
Before it starts:

- the frame-0 fix is installed (``frame0_fix.py``) unless ``--original``; the
  number of resets that went through it is recorded;
- environments are stepped in this process (``--eval.use_async_envs=false``):
  LeRobot's worker processes need fork/forkserver, which Windows lacks, and
  workers would not see the patched reset anyway;
- X-VLA's LIBERO-only environment processors are applied on LIBERO only, as in
  LeRobot 0.7.0 (0.6.1 applies them everywhere and crashes on a 4-D action);
- for a model with ``cast_actions_float32`` (X-VLA, trained in bfloat16) the
  policy's actions are cast to float32 before LeRobot converts them to NumPy;
  the model itself still runs in bfloat16.

``--episodes-per-task`` and ``--tasks`` shorten an evaluation for a smoke test;
the result is then marked ``smoke``. Output: ``<run>/eval[_original]/``
(LeRobot's ``eval_info.json`` and videos) and ``<run>/result[_original].json``
in the ``results_schema`` format.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frame0_fix
from protocol import (
    REPO,
    git_state,
    load_protocol,
    protocol_hash,
    set_offline_env,
    software_versions,
)
from results_schema import SCHEMA, check_rows, wilson


def _env_processors_libero_only() -> None:
    """Apply X-VLA's LIBERO environment processors only on LIBERO, as LeRobot 0.7.0 does.

    LeRobot 0.6.1's ``make_env_pre_post_processors`` returns X-VLA's LIBERO
    pipeline for every environment. Its postprocessor converts a 6-D rotation
    in the action to axis-angle, which fails on Meta-World's 4-D action
    ("incompatible dimensions for cross product"). Its preprocessor's image
    normalisation and domain id are already steps of the policy's own
    preprocessor, so Meta-World gets the environment's own (identity) processors.
    """
    from lerobot.envs.configs import LiberoEnv
    from lerobot.envs.factory import make_env_pre_post_processors as original
    from lerobot.scripts import lerobot_eval

    def make(env_cfg: Any, policy_cfg: Any) -> tuple[Any, Any]:
        if isinstance(env_cfg, LiberoEnv):
            return original(env_cfg=env_cfg, policy_cfg=policy_cfg)
        return env_cfg.get_env_processors()

    lerobot_eval.make_env_pre_post_processors = make


def _cast_actions_float32(model: str) -> None:
    """Make the policy class return float32 actions (NumPy has no bfloat16)."""
    import torch
    from lerobot.policies.factory import get_policy_class

    cls = get_policy_class(model)
    original = cls.select_action
    if getattr(original, "_carma_float32", False):
        return

    def select_action(self: Any, *args: Any, **kwargs: Any) -> Any:
        action = original(self, *args, **kwargs)
        return action.to(torch.float32) if isinstance(action, torch.Tensor) else action

    select_action._carma_float32 = True  # type: ignore[attr-defined]
    cls.select_action = select_action


def build_result(
    info: dict[str, Any],
    protocol: dict[str, Any],
    record: dict[str, Any],
    *,
    tasks: list[str],
    episodes: int,
    fixed: bool,
    smoke: bool,
    eval_wall_s: float,
    fixed_resets: int,
) -> dict[str, Any]:
    """The results file for one evaluation, from LeRobot's ``eval_info.json``."""
    ev = protocol["eval"]
    by_task = {entry["task_group"]: entry["metrics"] for entry in info["per_task"]}
    rows: list[dict[str, Any]] = []
    for task in tasks:
        successes = [bool(s) for s in by_task[task]["successes"]]
        rows.append(
            {
                "lab": "obuda",
                "setting": "simulation",
                "task": task,
                "model": record["model"],
                "n_demos": record["n_demos"],
                "train_seed": record["train_seed"],
                "eval_seed": ev["seed"],
                "successes": sum(successes),
                "episodes": len(successes),
                "success_rate": sum(successes) / len(successes),
                "train_wall_s": record.get("train_wall_s"),
                "eval_wall_s": round(eval_wall_s, 1),
                "protocol_hash": protocol_hash(protocol),
                "smoke": smoke,
                "episode_success": successes,
                "reset_seeds": [ev["seed"] + i for i in range(len(successes))],
            }
        )
    check_rows(rows)
    total_s = sum(r["successes"] for r in rows)
    total_n = sum(r["episodes"] for r in rows)
    lo, hi = wilson(total_s, total_n)
    return {
        "schema": SCHEMA,
        "protocol_hash": protocol_hash(protocol),
        "protocol_file": "training/metaworld/protocol.yaml",
        "run": record["run"],
        "smoke": smoke,
        "eval": {
            "frame0_fix": fixed,
            "fixed_resets": fixed_resets,
            "seed": ev["seed"],
            "episodes_per_task": episodes,
            "tasks": tasks,
            "max_steps": ev["max_steps"],
            "batch_size": ev["batch_size"],
            "use_async_envs": False,
        },
        "train": {
            k: record.get(k)
            for k in (
                "steps",
                "batch_size",
                "steps_per_s",
                "train_wall_s",
                "peak_vram_reserved_gib",
                "loss_last",
                "smoke",
            )
        },
        "total": {
            "successes": total_s,
            "episodes": total_n,
            "success_rate": total_s / total_n,
            "ci95_wilson": [lo, hi],
        },
        "rows": rows,
        "software": software_versions(),
        **git_state(),
    }


def main() -> int:
    """Evaluate one run's last checkpoint."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help="runs/metaworld/<run> written by train.py",
    )
    parser.add_argument(
        "--original", action="store_true", help="evaluate without the frame-0 fix"
    )
    parser.add_argument("--episodes-per-task", type=int, help="smoke-test override")
    parser.add_argument(
        "--tasks", help="comma-separated smoke-test subset of the protocol's tasks"
    )
    args = parser.parse_args()

    protocol = load_protocol()
    ev = protocol["eval"]
    run = args.run if args.run.is_absolute() else REPO / args.run
    record = json.loads((run / "train_record.json").read_text(encoding="utf-8"))
    spec = protocol["models"][record["model"]]
    tasks = args.tasks.split(",") if args.tasks else list(protocol["tasks"])
    unknown = set(tasks) - set(protocol["tasks"])
    if unknown:
        raise SystemExit(f"not protocol tasks: {sorted(unknown)}")
    episodes = args.episodes_per_task or ev["episodes_per_task"]
    smoke = (
        bool(record.get("smoke"))
        or episodes != ev["episodes_per_task"]
        or tasks != protocol["tasks"]
    )
    fixed = ev["frame0_fix"] and not args.original
    suffix = "_original" if args.original else ""
    out = run / f"eval{suffix}"
    checkpoint = REPO / record["checkpoint"]

    set_offline_env()
    from lerobot.scripts import lerobot_eval

    if fixed:
        frame0_fix.install()
    else:
        frame0_fix.uninstall()
    if spec.get("cast_actions_float32"):
        _cast_actions_float32(record["model"])
    _env_processors_libero_only()
    argv = [
        "lerobot-eval",
        f"--policy.path={checkpoint.relative_to(REPO).as_posix()}",
        f"--env.type={ev['env_type']}",
        f"--env.task={','.join(tasks)}",
        f"--eval.n_episodes={episodes}",
        f"--eval.batch_size={min(ev['batch_size'], episodes)}",
        f"--eval.use_async_envs={str(ev['use_async_envs']).lower()}",
        f"--seed={ev['seed']}",
        "--policy.device=cuda",
        f"--output_dir={out.relative_to(REPO).as_posix()}",
    ]
    if spec.get("rename_map"):
        argv.append(f"--rename_map={json.dumps(spec['rename_map'])}")
    print(" ".join(argv), flush=True)
    sys.argv = argv
    t0 = time.perf_counter()
    lerobot_eval.main()
    eval_wall_s = time.perf_counter() - t0
    if fixed and frame0_fix.FIXED_RESETS["count"] == 0:
        raise SystemExit("frame-0 fix was installed but no reset went through it")

    info = json.loads((out / "eval_info.json").read_text(encoding="utf-8"))
    result = build_result(
        info,
        protocol,
        record,
        tasks=tasks,
        episodes=episodes,
        fixed=fixed,
        smoke=smoke,
        eval_wall_s=eval_wall_s,
        fixed_resets=frame0_fix.FIXED_RESETS["count"],
    )
    (run / f"result{suffix}.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    t = result["total"]
    print(
        f"{record['run']}{suffix}: {t['successes']}/{t['episodes']} = "
        f"{100 * t['success_rate']:.1f}% (95% {100 * t['ci95_wilson'][0]:.1f}-"
        f"{100 * t['ci95_wilson'][1]:.1f}), eval {eval_wall_s:.0f} s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
