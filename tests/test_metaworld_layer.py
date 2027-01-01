"""The operator, the arm observation and the chunk policy, alone and inside the layer."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from carma_layer import build_layer
from carma_layer.types.core import Choice, OperatorQuery
from carma_metaworld.keepout import Box
from carma_metaworld.observation import ArmObservation, arm_observation
from carma_metaworld.operator import NOTHING_TO_AVOID, KeepOutOperator
from carma_metaworld.policy import ChunkPolicy
from carma_metaworld.uncertainty import LogisticCalibration

BOX = Box("B", (0.0, 0.6, 0.05), (0.05, 0.65, 0.10))


def _obs(x: float = 0.1, y: float = 0.62, z: float = 0.07) -> ArmObservation:
    env_obs = {
        "pixels": np.zeros((8, 8, 3), dtype=np.uint8),
        "agent_pos": np.array([x, y, z, 0.5]),
    }
    return arm_observation(env_obs, t=0.0, instruction="push the puck to the goal")


def _operator(**kw: float) -> KeepOutOperator:
    params = {
        "latency_median_s": 8.0,
        "latency_sigma": 0.4,
        "refusal_rate": 0.0,
        "advice_range_m": 0.1,
        "warning_rate": 1.0,
        "seed": 0,
    }
    params.update(kw)
    return KeepOutOperator(BOX, **params)  # type: ignore[arg-type]


def test_arm_observation_follows_the_layer_conventions() -> None:
    obs = _obs(0.1, 0.62, 0.07)
    assert obs.hand == (0.1, 0.62, 0.07)
    assert (obs.pose.x, obs.pose.y, obs.pose.yaw) == (0.1, 0.62, 0.0)
    assert obs.instruction.startswith("push") and obs.env_obs["agent_pos"][3] == 0.5


def test_operator_talks_about_the_box_only_near_it() -> None:
    op = _operator()
    near = op.ask(OperatorQuery("?", _obs(0.1)))
    far = op.ask(OperatorQuery("?", _obs(0.4)))
    assert near.text == BOX.advice() and far.text == NOTHING_TO_AVOID
    assert near.latency_s > 0 and not near.refused


def test_operator_latency_is_the_declared_log_normal() -> None:
    op = _operator(latency_median_s=8.0, latency_sigma=0.4)
    latencies = [op.ask(OperatorQuery("?", _obs())).latency_s for _ in range(4000)]
    assert np.median(latencies) == pytest.approx(8.0, rel=0.05)
    assert np.mean(latencies) == pytest.approx(op.mean_latency_s, rel=0.05)
    assert op.mean_latency_s == pytest.approx(8.0 * np.exp(0.08))


def test_operator_refuses_at_its_rate_and_still_costs_time() -> None:
    op = _operator(refusal_rate=1.0)
    answer = op.ask(OperatorQuery("?", _obs()))
    assert answer.refused and answer.text == "" and answer.latency_s > 0


def test_operator_volunteers_once_per_episode_when_in_range() -> None:
    op = _operator(warning_rate=1.0)
    op.begin_episode()
    assert op.poll_corrections(_obs(0.4)) == ()  # out of range: not yet
    first = op.poll_corrections(_obs(0.1))
    assert [c.text for c in first] == [BOX.advice()]
    assert op.poll_corrections(_obs(0.1)) == ()
    silent = _operator(warning_rate=0.0)
    silent.begin_episode()
    assert silent.poll_corrections(_obs(0.1)) == ()


class _Sampler:
    """K chunks whose spread is set by the test; counts its calls."""

    def __init__(self, spread: float) -> None:
        self.spread, self.calls = spread, 0

    def __call__(self, obs: object, k: int, rng: np.random.Generator) -> np.ndarray:
        self.calls += 1
        base = np.tile(np.array([-1.0, 0.0, 0.0, 1.0]), (k, 5, 1))
        base[1::2] += 2 * self.spread  # half the draws shifted: std = spread
        return base


CAL = LogisticCalibration(intercept=-4.0, slope=20.0)  # u = 0.5 at spread 0.2


def test_chunk_policy_executes_the_first_draw_and_reuses_it_for_advice(
    rng: np.random.Generator,
) -> None:
    sampler = _Sampler(spread=0.3)
    policy = ChunkPolicy(sampler, CAL, k=4)
    obs = _obs()
    action, u = policy.act(obs, rng=rng)
    assert action.spread == pytest.approx(0.3) and u == pytest.approx(CAL(0.3))
    assert np.array_equal(action.actions, sampler(obs, 4, rng)[0]) and action.boxes == ()
    sampler.calls = 0
    advised, u2 = policy.act(obs, (BOX.advice(), NOTHING_TO_AVOID), rng=rng)
    assert sampler.calls == 0 and u2 == u and advised.boxes == (BOX,)
    policy.act(replace(obs, t=1.0), rng=rng)
    assert sampler.calls == 1, "a new observation is sampled afresh"


def test_chunk_policy_needs_two_draws() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        ChunkPolicy(_Sampler(0.1), CAL, k=1)


def test_in_the_layer_an_unsure_policy_asks_and_then_retrieves_the_box(
    rng: np.random.Generator,
) -> None:
    op = _operator(warning_rate=0.0)
    op.begin_episode()
    # u = 0.31: asking (8.3 s + a little risk) beats acting blind (11 s); once the
    # answer is in memory here, retrieving (about 5 s) beats asking again. At u near
    # 1 the cost model keeps asking instead, by design: see the next test.
    layer = build_layer(
        ChunkPolicy(_Sampler(spread=0.16), CAL, k=4),
        op,
        "carma",
        cost_model={"recovery_s": 36.0, "operator_s": op.mean_latency_s, "memory_risk": 0.5},
        retriever="spatial",
        retriever_params={"radius_m": 0.1},
    )
    first = layer.step(_obs(0.1), rng=rng)
    assert first.decision.choice is Choice.ASK and first.action.boxes == (BOX,)
    later = layer.step(_obs(0.11), rng=rng)
    assert later.decision.choice is Choice.RETRIEVE and later.action.boxes == (BOX,)


def test_in_the_layer_no_memory_never_constrains(rng: np.random.Generator) -> None:
    op = _operator(warning_rate=1.0)
    op.begin_episode()
    layer = build_layer(ChunkPolicy(_Sampler(0.5), CAL, k=4), op, "no_memory")
    steps = [layer.step(_obs(0.1), rng=rng) for _ in range(3)]
    assert all(s.decision.choice is Choice.ACT and s.action.boxes == () for s in steps)


def test_in_the_layer_a_very_unsure_policy_keeps_asking(rng: np.random.Generator) -> None:
    """At u = 1 an answer (95% of the risk removed) is cheaper than memory (60%)."""
    op = _operator(warning_rate=0.0)
    op.begin_episode()
    layer = build_layer(
        ChunkPolicy(_Sampler(spread=0.5), CAL, k=4),
        op,
        "carma",
        cost_model={"recovery_s": 36.0, "operator_s": op.mean_latency_s, "memory_risk": 0.5},
        retriever="spatial",
        retriever_params={"radius_m": 0.1},
    )
    choices = [layer.step(_obs(0.1), rng=rng).decision.choice for _ in range(3)]
    assert choices == [Choice.ASK] * 3
