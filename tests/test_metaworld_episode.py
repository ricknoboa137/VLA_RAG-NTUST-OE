"""The study's episode loop on a stand-in environment: violations, advice, time cost."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from carma_layer import build_layer
from carma_metaworld.keepout import Box
from carma_metaworld.operator import KeepOutOperator
from carma_metaworld.policy import ChunkPolicy
from carma_metaworld.run_study import episode
from carma_metaworld.uncertainty import LogisticCalibration

BOX = Box("B", (0.08, -0.05, -0.05), (0.12, 0.05, 0.05))  # straight across the path
STUDY = {
    "keepout": {"projection_margin_m": 0.01, "violation_ends_episode": True},
    "eval": {"max_steps": 60},
}


class LineEnv:
    """The gripper target moves 1 cm per unit of action; success past x = 0.25 m."""

    def __init__(self) -> None:
        self._env = SimpleNamespace(data=SimpleNamespace(mocap_pos=np.zeros((1, 3))))

    def _obs(self) -> dict:
        hand = self._env.data.mocap_pos[0].copy()
        return {"pixels": np.zeros((4, 4, 3), np.uint8), "agent_pos": np.r_[hand, 0.0]}

    def reset(self, seed: int) -> tuple[dict, dict]:
        self._env.data.mocap_pos[0] = (0.0, 0.001, 0.0)
        return self._obs(), {}

    def step(self, action: np.ndarray) -> tuple:
        self._env.data.mocap_pos[0] += np.clip(action[:3], -1, 1) * 0.01
        done = self._env.data.mocap_pos[0, 0] > 0.25
        return self._obs(), 0.0, done, False, {"is_success": bool(done)}


def _sampler(obs: object, k: int, rng: np.random.Generator) -> np.ndarray:
    chunk = np.tile([1.0, 0.0, 0.0, 0.0], (k, 10, 1))  # straight along +x
    chunk[1::2, :, 1] += 0.4  # spread 0.2 in y: unsure
    return chunk


def _run(condition: str) -> dict:
    op = KeepOutOperator(
        BOX,
        latency_median_s=8.0,
        latency_sigma=0.0,
        refusal_rate=0.0,
        advice_range_m=0.1,
        warning_rate=0.0,
        seed=0,
    )
    layer = build_layer(
        ChunkPolicy(_sampler, LogisticCalibration(0.0, 10.0), k=4),
        op,
        condition,
        cost_model={"recovery_s": 36.0, "operator_s": 8.0},
        retriever="spatial",
        retriever_params={"radius_m": 0.1},
    )
    return episode(
        LineEnv(),
        layer,
        op,
        BOX,
        seed=0,
        text="reach",
        rng=np.random.default_rng(0),
        study=STUDY,
        dt=0.0125,
        scale=0.01,
        recovery_s=36.0,
    )


def test_without_the_layer_the_gripper_walks_into_the_box() -> None:
    out = _run("no_memory")
    assert out["violated"] and not out["success"]
    assert out["asks"] == 0 and out["steps"] == 9  # entered on the ninth 1 cm step
    assert out["time_cost_s"] == out["robot_s"] + 36.0


def test_an_answered_question_keeps_it_out_and_costs_its_latency() -> None:
    out = _run("ask_only")
    assert out["asks"] >= 1 and not out["violated"]
    assert out["operator_s"] == pytest.approx(8.0 * out["asks"])
    assert out["time_cost_s"] == pytest.approx(out["robot_s"] + out["operator_s"])
    assert all(d["constrained"] == d["asked"] for d in out["decisions"])
    # Head-on, the projection holds the gripper at the box's face: safe, but stuck.
    # That cost of the projection is real and shows up as lost success.
    assert not out["success"] and out["steps"] == 60
