"""The decision layer around a stand-in policy and a stand-in operator."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from carma_layer import CONDITIONS, build_layer
from carma_layer.types.core import Choice, Observation, OperatorQuery, OperatorResponse, Pose


class UnsurePolicy:
    """Reports high uncertainty until told something; then it is sure."""

    def act(
        self, obs: Observation, context: tuple[str, ...] = (), *, rng: np.random.Generator
    ) -> tuple[str, float]:
        return ("with-advice", 0.0) if context else ("blind", 0.8)


class Operator:
    """Answers every question the same way after a fixed latency."""

    operator_id = "test"

    def __init__(self, answer: str = "go left", latency_s: float = 5.0, refuse: bool = False):
        self.answer, self.latency_s, self.refuse = answer, latency_s, refuse
        self.questions: list[OperatorQuery] = []

    def ask(self, query: OperatorQuery) -> OperatorResponse:
        self.questions.append(query)
        if self.refuse:
            return OperatorResponse("", self.latency_s, refused=True)
        return OperatorResponse(self.answer, self.latency_s)

    def poll_corrections(self, obs: Observation) -> tuple:
        return ()


COSTS = {"operator_s": 30.0, "recovery_s": 45.0}


def test_a_confident_policy_just_acts(observation: Observation, rng: np.random.Generator) -> None:
    class Sure:
        def act(self, obs, context=(), *, rng):  # noqa: ANN001, ANN202
            return "go", 0.0

    step = build_layer(Sure(), Operator(), cost_model=COSTS).step(observation, rng=rng)
    assert step.decision.choice is Choice.ACT and not step.asked and step.action == "go"


def test_an_unsure_policy_asks_once_and_keeps_the_answer(
    observation: Observation, rng: np.random.Generator
) -> None:
    """The answer is stored, used now, and found again; the review never retires it."""
    operator = Operator()
    layer = build_layer(
        UnsurePolicy(),
        operator,
        cost_model=COSTS,
        retriever="spatial",
        retriever_params={"radius_m": 8.0},
    )
    first = layer.step(observation, rng=rng)
    assert first.decision.choice is Choice.ASK and first.asked
    assert first.action == "with-advice" and first.operator_latency_s == 5.0
    assert [e.text for e in layer.store.all() if not e.invalidated] == ["go left"]

    later = layer.step(replace(observation, pose=Pose(0.5, 0.0, 0.0)), rng=rng)
    assert later.decision.choice is Choice.RETRIEVE and len(operator.questions) == 1
    assert later.retrieved_ids and later.action == "with-advice"


def test_a_refusal_costs_time_and_stores_nothing(
    observation: Observation, rng: np.random.Generator
) -> None:
    layer = build_layer(UnsurePolicy(), Operator(refuse=True), cost_model=COSTS)
    step = layer.step(observation, rng=rng)
    assert step.asked and step.refused and step.operator_latency_s == 5.0
    assert step.action == "blind" and layer.store.all() == ()


def test_the_ask_budget_is_respected(observation: Observation, rng: np.random.Generator) -> None:
    operator = Operator(refuse=True)
    layer = build_layer(UnsurePolicy(), operator, cost_model=COSTS)
    steps = [layer.step(observation, rng=rng) for _ in range(12)]
    assert sum(s.asked for s in steps) == 10, "ask_budget is 10 per episode"
    layer.reset()
    assert layer.step(observation, rng=rng).asked, "reset clears the budget"


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        ("no_memory", Choice.ACT),
        ("unconditional_retrieval", Choice.RETRIEVE),
        ("ask_only", Choice.ASK),
    ],
)
def test_each_baseline_is_the_same_loop_under_its_own_arbiter(
    condition: str, expected: Choice, observation: Observation, rng: np.random.Generator
) -> None:
    step = build_layer(UnsurePolicy(), Operator(), condition).step(observation, rng=rng)
    assert step.decision.choice is expected


def test_conditions_and_bad_names() -> None:
    assert set(CONDITIONS) == {
        "no_memory",
        "unconditional_retrieval",
        "ask_only",
        "carma",
        "carma_no_hygiene",
        "gain_threshold",
    }
    with pytest.raises(ValueError, match="unknown condition"):
        build_layer(UnsurePolicy(), Operator(), "nonsense")
