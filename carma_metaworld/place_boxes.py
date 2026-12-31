"""Place one keep-out box per task by the study's rule, and check the task stays solvable.

    python -m carma_metaworld.place_boxes                 # every protocol task
    python -m carma_metaworld.place_boxes --tasks push-v3,reach-v3

The rule (``keepout`` in the study file), from the demonstrations the backbone
never saw (``uncertainty.fit_demos`` to ``test_demos``):

1. On each demonstration take the gripper position at ``center_fraction`` of its
   length, and the direction of travel there (from 10% of the length before to
   10% after). The path point is the per-axis median over demonstrations; the
   direction is the median direction, flattened to the table plane.
2. The box has ``half_size_m`` and is centred on the path point moved sideways
   (perpendicular to the direction, in the table plane) by an offset.
3. The offset is the smallest of ``offset_candidates_m`` at which Meta-World's
   scripted expert, with its actions projected out of the box, still succeeds
   on the study's start positions (every seed of ``eval.seed_sets``) within
   ``max_expert_success_drop`` of its success without the box. A task with no
   such offset gets no box and cannot be in the study.

The scripted expert is the policy that generated the dataset, so the box sits
where the demonstrations go, without being tuned on the backbone's behaviour.
How often the unconstrained expert would enter the box is recorded too.
Output: the ``boxes`` section of ``training/metaworld/carma_fitted.json``.
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from carma_metaworld.env import (
    action_scale,
    make_env,
    position_target,
    raw_observation,
    read_demos,
    task_demos,
)
from carma_metaworld.keepout import Box, project_action
from carma_metaworld.study import demo_positions, load_study, protocol_module, write_fitted


def path_point(states: list[np.ndarray], fraction: float) -> tuple[np.ndarray, np.ndarray]:
    """Median gripper position at ``fraction`` of the demonstrations, and the unit normal.

    Returns the point (metres) and the horizontal unit vector perpendicular to the
    median direction of travel there.
    """
    points, directions = [], []
    for s in states:
        hand = s[:, :3]
        last = len(hand) - 1
        i = round(fraction * last)
        d = max(1, round(0.1 * last))
        points.append(hand[i])
        step = hand[min(i + d, last)] - hand[max(i - d, 0)]
        norm = np.linalg.norm(step[:2])
        if norm > 1e-9:
            directions.append(step[:2] / norm)
    point = np.median(np.asarray(points), axis=0)
    if not directions:
        return point, np.array([1.0, 0.0, 0.0])
    direction = np.median(np.asarray(directions), axis=0)
    direction /= np.linalg.norm(direction)
    return point, np.array([-direction[1], direction[0], 0.0])


def expert_episode(
    env: Any,
    seed: int,
    boxes: tuple[Box, ...],
    *,
    project: bool,
    margin: float,
    max_steps: int,
) -> tuple[bool, bool]:
    """Run the scripted expert from reset seed ``seed``; returns (success, entered a box).

    With ``project`` its actions are projected out of ``boxes``; without, the boxes
    are only watched.
    """
    env.reset(seed=seed)
    raw = raw_observation(env)
    scale = action_scale(env)
    entered = False
    for _ in range(max_steps):
        action = np.clip(env.expert_policy.get_action(raw), -1.0, 1.0)
        if project:
            action = project_action(
                position_target(env), action, boxes, action_scale=scale, margin=margin
            )
        raw, _reward, _terminated, truncated, info = env._env.step(action.astype(np.float32))
        entered = entered or any(b.contains(raw[:3]) for b in boxes)
        if info.get("success", 0):
            return True, entered
        if truncated:
            break
    return False, entered


def place(task: str, study: dict[str, Any], seeds: list[int]) -> dict[str, Any]:
    """The box for one task, with the expert's success with and without it."""
    keep = study["keepout"]
    unc = study["uncertainty"]
    positions = demo_positions(unc["fit_demos"][0], unc["test_demos"][1])
    demos = read_demos(task_demos(task, positions))
    point, normal = path_point([d["state"] for d in demos.values()], keep["center_fraction"])
    env = make_env(task)
    max_steps = study["eval"]["max_steps"]
    margin = keep["projection_margin_m"]

    def run(boxes: tuple[Box, ...], project: bool) -> list[tuple[bool, bool]]:
        return [
            expert_episode(env, s, boxes, project=project, margin=margin, max_steps=max_steps)
            for s in seeds
        ]

    try:
        free_rate = float(np.mean([ok for ok, _ in run((), False)]))
        tried = []
        for offset in keep["offset_candidates_m"]:
            center = point + offset * normal
            box = Box.around("B", (center[0], center[1], center[2]), tuple(keep["half_size_m"]))
            on_path = int(sum(e for _, e in run((box,), False)))
            projected = run((box,), True)
            rate = float(np.mean([ok for ok, _ in projected]))
            entered = int(sum(e for _, e in projected))
            tried.append(
                {
                    "offset_m": offset,
                    "expert_success": rate,
                    "expert_entered_projected": entered,
                    "expert_entered_unprojected": on_path,
                }
            )
            if rate >= free_rate - keep["max_expert_success_drop"]:
                return {
                    "box": {"name": box.name, "lo": list(box.lo), "hi": list(box.hi)},
                    "advice": box.advice(),
                    "path_point_m": point.tolist(),
                    "normal": normal.tolist(),
                    "offset_m": offset,
                    "expert_success_free": free_rate,
                    "expert_success_with_box": rate,
                    "expert_entered_projected": entered,
                    "expert_entered_unprojected": on_path,
                    "seeds": len(seeds),
                    "tried": tried,
                    "demos": len(demos),
                }
        return {"box": None, "expert_success_free": free_rate, "tried": tried}
    finally:
        env.close()


def main() -> int:
    """Place the boxes and write them to the fitted file."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tasks", help="comma-separated subset (default: every protocol task)")
    args = parser.parse_args()
    study = load_study()
    protocol = protocol_module().load_protocol()
    tasks = args.tasks.split(",") if args.tasks else list(protocol["tasks"])
    ev = study["eval"]
    seeds = [s + i for s in ev["seed_sets"] for i in range(ev["episodes_per_set"])]
    boxes: dict[str, Any] = {}
    for task in tasks:
        boxes[task] = place(task, study, seeds)
        b = boxes[task]
        if b["box"] is None:
            print(f"{task:16s} no feasible box (expert free {b['expert_success_free']:.2f})")
        else:
            print(
                f"{task:16s} offset {b['offset_m']:.4f} m  expert success "
                f"{b['expert_success_free']:.2f} free, {b['expert_success_with_box']:.2f} "
                f"with box; unconstrained expert enters it in "
                f"{b['expert_entered_unprojected']}/{len(seeds)}",
                flush=True,
            )
    write_fitted("boxes", boxes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
