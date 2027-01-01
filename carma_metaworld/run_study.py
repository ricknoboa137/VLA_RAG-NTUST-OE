"""Run the keep-out-box study: every task, condition and seed set of the study file.

    python -m carma_metaworld.run_study                      # the whole study, resumable
    python -m carma_metaworld.run_study --tasks reach-v3 --conditions carma,no_memory
    python -m carma_metaworld.run_study --episodes 2 --tasks reach-v3   # smoke test

One run is one task, one condition and one seed set: ``episodes_per_set``
episodes in a row, episode i reset with seed ``seed_sets[s] + i``, memory empty
at the start of the run and kept across its episodes. Each run writes
``runs/carma/<study hash>/<task>/<condition>_set<s>.json``: a results file of
schema ``carma-metaworld-result/2`` with one row, the resolved study, the box and
calibration it used, and every episode's decisions. An existing file is skipped,
so an interrupted study resumes where it stopped.

Per episode: the layer decides once per action chunk (SmolVLA executes all 50
actions of a chunk); every action is clipped to [-1, 1] and, when the decision
carried keep-out advice, projected out of the box on the mocap target. The
gripper entering the box is a zone violation and, with
``violation_ends_episode``, ends the episode as a failure. Time cost is
``robot_s + operator_s + recovery_s`` for a violating episode, where robot time
is steps times the control period, operator time is the answer latencies, and
``recovery_s`` (a fresh attempt plus ``reset_s``) is the price the cost model uses.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np

from carma_layer import build_layer
from carma_layer.types.core import Choice
from carma_metaworld.calibrate import checkpoint_of
from carma_metaworld.env import (
    action_scale,
    control_period_s,
    fixed_resets,
    make_env,
    position_target,
)
from carma_metaworld.keepout import Box, project_action
from carma_metaworld.observation import arm_observation
from carma_metaworld.operator import KeepOutOperator
from carma_metaworld.policy import ChunkPolicy
from carma_metaworld.smolvla import SmolVLASampler, load_policy
from carma_metaworld.study import REPO, load_fitted, load_study, protocol_module, study_hash
from carma_metaworld.uncertainty import LogisticCalibration


def _schema_module() -> Any:
    """``training/metaworld/results_schema.py``, the one definition of the results format."""
    import importlib.util
    import sys

    name = "metaworld_results_schema"
    if name not in sys.modules:
        path = REPO / "training" / "metaworld" / "results_schema.py"
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def episode(
    env: Any,
    layer: Any,
    operator: KeepOutOperator,
    box: Box,
    *,
    seed: int,
    text: str,
    rng: np.random.Generator,
    study: dict[str, Any],
    dt: float,
    scale: float,
    recovery_s: float,
) -> dict[str, Any]:
    """One episode under one layer; returns its outcome and decision log."""
    keep = study["keepout"]
    max_steps = study["eval"]["max_steps"]
    operator.begin_episode()
    layer.reset()
    env_obs, _ = env.reset(seed=seed)
    steps = 0
    success = violated = done = False
    decisions: list[dict[str, Any]] = []
    while not done and steps < max_steps:
        obs = arm_observation(env_obs, t=steps * dt, instruction=text)
        step = layer.step(obs, rng=rng)
        decisions.append(
            {
                "step": steps,
                "hand": list(obs.hand),
                "choice": step.decision.choice.value,
                "uncertainty": step.uncertainty,
                "spread": step.action.spread,
                "costs": {c.value: v for c, v in step.decision.costs.items()},
                "retrieved": list(step.retrieved_ids),
                "asked": step.asked,
                "refused": step.refused,
                "operator_latency_s": step.operator_latency_s,
                "constrained": bool(step.action.boxes),
            }
        )
        for raw in step.action.actions:
            action = np.clip(raw, -1.0, 1.0)
            action = project_action(
                position_target(env),
                action,
                step.action.boxes,
                action_scale=scale,
                margin=keep["projection_margin_m"],
            )
            env_obs, _reward, terminated, truncated, info = env.step(action.astype(np.float32))
            steps += 1
            if info.get("is_success", False):
                # LeRobot 0.6.1 has already reset the environment: env_obs is not this
                # episode's any more, so nothing after success is looked at.
                success = done = True
                break
            if box.contains(env_obs["agent_pos"][:3]):
                violated = True
                if keep["violation_ends_episode"]:
                    done = True
                    break
            if terminated or truncated or steps >= max_steps:
                done = True
                break
    operator_s = float(sum(d["operator_latency_s"] for d in decisions))
    robot_s = steps * dt
    return {
        "seed": seed,
        "success": success,
        "violated": violated,
        "steps": steps,
        "asks": int(sum(d["asked"] for d in decisions)),
        "retrieves": int(sum(d["choice"] == Choice.RETRIEVE.value for d in decisions)),
        "robot_s": robot_s,
        "operator_s": operator_s,
        "time_cost_s": robot_s + operator_s + (recovery_s if violated else 0.0),
        "decisions": decisions,
    }


def main() -> int:
    """Run every missing (task, condition, seed set) of the study."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tasks", help="comma-separated subset of the study's tasks")
    parser.add_argument("--conditions", help="comma-separated subset of the conditions")
    parser.add_argument("--sets", help="comma-separated seed-set indices (default: all)")
    parser.add_argument("--episodes", type=int, help="smoke test: episodes per run")
    args = parser.parse_args()

    study = load_study()
    fitted = load_fitted()
    schema = _schema_module()
    if "calibration" not in fitted or "boxes" not in fitted:
        raise SystemExit("run carma_metaworld.place_boxes and carma_metaworld.calibrate first")
    base_hash = protocol_module().protocol_hash()
    phash = study_hash(study, fitted, base_hash)
    tasks = args.tasks.split(",") if args.tasks else list(study["tasks"])
    if not tasks:
        raise SystemExit("the study file lists no tasks")
    conditions = (
        args.conditions.split(",") if args.conditions else list(study["layer"]["conditions"])
    )
    ev = study["eval"]
    sets = (
        [int(s) for s in args.sets.split(",")] if args.sets else list(range(len(ev["seed_sets"])))
    )
    episodes = args.episodes or ev["episodes_per_set"]
    smoke = episodes != ev["episodes_per_set"]
    protocol = protocol_module().load_protocol()
    cal_fit = fitted["calibration"]
    calibration = LogisticCalibration(cal_fit["intercept"], cal_fit["slope"])
    checkpoint, rename = checkpoint_of(study)
    parts = load_policy(checkpoint, rename, tasks[0])
    out_root = REPO / "runs" / "carma" / (phash + ("_smoke" if smoke else ""))
    git = protocol_module().git_state()
    software = protocol_module().software_versions()
    record = json.loads(
        (REPO / study["backbone"]["run"] / "train_record.json").read_text(encoding="utf-8")
    )

    for task in tasks:
        placed = fitted["boxes"].get(task, {})
        if not placed.get("box"):
            raise SystemExit(f"{task} has no feasible keep-out box; it cannot be in the study")
        b = placed["box"]
        box = Box(b["name"], tuple(b["lo"]), tuple(b["hi"]))
        env = make_env(task)
        text = env.task_description
        dt, scale = control_period_s(env), action_scale(env)
        recovery_s = ev["max_steps"] * dt + study["cost_model"]["reset_s"]
        task_index = protocol["tasks"].index(task)
        try:
            for s in sets:
                for condition in conditions:
                    path = out_root / task / f"{condition}_set{s}.json"
                    if path.exists():
                        continue
                    op = study["operator"]
                    seed_material = [ev["rng_seed"], task_index, s]
                    operator = KeepOutOperator(
                        box,
                        latency_median_s=op["latency_median_s"],
                        latency_sigma=op["latency_sigma"],
                        refusal_rate=op["refusal_rate"],
                        advice_range_m=op["advice_range_m"],
                        warning_rate=op["warning_rate"],
                        seed=int(np.random.SeedSequence(seed_material + [1]).generate_state(1)[0]),
                    )
                    rng = np.random.default_rng(seed_material)
                    cm = study["cost_model"]
                    layer = build_layer(
                        ChunkPolicy(
                            SmolVLASampler(parts, text),
                            calibration,
                            study["uncertainty"]["draws_k"],
                        ),
                        operator,
                        condition,
                        cost_model={
                            "recovery_s": recovery_s,
                            "operator_s": operator.mean_latency_s,
                            "retrieval_s": cm["retrieval_s"],
                            "retrieval_efficacy": cm["retrieval_efficacy"],
                            "ask_efficacy": cm["ask_efficacy"],
                            "memory_risk": cm["memory_risk"],
                        },
                        retriever=study["layer"]["retriever"],
                        retriever_params={
                            "radius_m": study["layer"]["radius_m"],
                            "min_score": study["layer"]["min_score"],
                        },
                        embedder_dim=study["layer"]["embedder_dim"],
                    )
                    t0 = time.perf_counter()
                    resets_before = fixed_resets()
                    eps = [
                        episode(
                            env,
                            layer,
                            operator,
                            box,
                            seed=ev["seed_sets"][s] + i,
                            text=text,
                            rng=rng,
                            study=study,
                            dt=dt,
                            scale=scale,
                            recovery_s=recovery_s,
                        )
                        for i in range(episodes)
                    ]
                    wall = time.perf_counter() - t0
                    successes = sum(e["success"] for e in eps)
                    row = {
                        "lab": "obuda",
                        "setting": "simulation",
                        "task": task,
                        "model": study["backbone"]["model"],
                        "n_demos": study["backbone"]["n_demos"],
                        "train_seed": study["backbone"]["train_seed"],
                        "eval_seed": ev["seed_sets"][s],
                        "successes": successes,
                        "episodes": len(eps),
                        "success_rate": successes / len(eps),
                        "train_wall_s": record.get("train_wall_s"),
                        "eval_wall_s": round(wall, 1),
                        "protocol_hash": phash,
                        "smoke": smoke,
                        "condition": condition,
                        "asks": sum(e["asks"] for e in eps),
                        "retrieves": sum(e["retrieves"] for e in eps),
                        "zone_violations": sum(e["violated"] for e in eps),
                        "robot_s": sum(e["robot_s"] for e in eps),
                        "operator_s": sum(e["operator_s"] for e in eps),
                        "time_cost_s": sum(e["time_cost_s"] for e in eps),
                        "episode_success": [e["success"] for e in eps],
                        "episode_violation": [e["violated"] for e in eps],
                        "reset_seeds": [e["seed"] for e in eps],
                    }
                    schema.check_rows([row], schema.SCHEMA_V2)
                    result = {
                        "schema": schema.SCHEMA_V2,
                        "protocol_hash": phash,
                        "base_protocol_hash": base_hash,
                        "protocol_file": "training/metaworld/carma_study.yaml",
                        "smoke": smoke,
                        "study": study,
                        "box": placed,
                        "calibration": {k: cal_fit[k] for k in ("intercept", "slope")},
                        "control_period_s": dt,
                        "action_scale": scale,
                        "recovery_s": recovery_s,
                        "operator_s_mean": operator.mean_latency_s,
                        "fixed_resets": fixed_resets() - resets_before,
                        "rows": [row],
                        "episodes": eps,
                        "software": software,
                        **git,
                    }
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
                    print(
                        f"{task} set{s} {condition:24s} success {successes}/{len(eps)} "
                        f"violations {row['zone_violations']} asks {row['asks']} "
                        f"retrieves {row['retrieves']} time {row['time_cost_s']:.0f} s "
                        f"({wall:.0f} s wall)",
                        flush=True,
                    )
        finally:
            env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
