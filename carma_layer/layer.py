"""The decision layer around any policy: one step of act, retrieve or ask.

:class:`DecisionLayer` is the loop of the original study with the simulator,
scoring and logging taken out, so it can sit around a manipulation policy:

    layer = build_layer(policy, operator)            # the cost-aware condition
    for obs in observations:
        step = layer.step(obs, rng=rng)
        env.step(step.action)

The policy needs one method, ``act(obs, context, *, rng) -> (action, uncertainty)``
with ``uncertainty`` in ``[0, 1]``; ``action`` can be anything the environment takes.
The five experimental conditions are the same policy and loop under different
arbiters (:func:`build_layer`), never a branch inside the policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from carma_layer.arbiter.cost_model import COST_MODELS
from carma_layer.arbiter.policies import ARBITERS
from carma_layer.memory.embedders.registry import EMBEDDERS
from carma_layer.memory.hygiene import HYGIENE
from carma_layer.memory.retriever import RETRIEVERS
from carma_layer.memory.stores.registry import STORES
from carma_layer.types.core import (
    Choice,
    Correction,
    Decision,
    Observation,
    OperatorQuery,
)

RETRIEVE_K = 3
REVIEW_BUDGET = 1
STALENESS_LIMIT = 0.75


class Policy(Protocol):
    """What the layer needs from a policy."""

    def act(
        self, obs: Observation, context: tuple[str, ...] = (), *, rng: np.random.Generator
    ) -> tuple[Any, float]:
        """Return an action and an uncertainty in ``[0, 1]``."""
        ...


@dataclass(frozen=True)
class LayerStep:
    """What one step decided and what it cost the operator.

    Attributes:
        action: The action to take.
        uncertainty: The policy's uncertainty behind that action, in ``[0, 1]``.
        decision: The arbiter's choice with all three prices (the decision log).
        retrieved_ids: Memory entries used as context, if the choice was RETRIEVE.
        asked: True when the operator was queried.
        operator_latency_s: Seconds from question to answer; the quantity the
            interaction-economy metrics are built on. 0.0 when nobody was asked.
        refused: True when the operator declined or timed out.
    """

    action: Any
    uncertainty: float
    decision: Decision
    retrieved_ids: tuple[str, ...]
    asked: bool
    operator_latency_s: float
    refused: bool


class DecisionLayer:
    """Chooses between acting, retrieving advice and asking, once per step.

    Construct with :func:`build_layer`, which wires the collaborators the way the
    study does.
    """

    def __init__(
        self,
        policy: Policy,
        arbiter: Any,
        retriever: Any,
        store: Any,
        hygiene: Any,
        operator: Any,
        question: str = "what should I do here?",
    ) -> None:
        self.policy = policy
        self.arbiter = arbiter
        self.retriever = retriever
        self.store = store
        self.hygiene = hygiene
        self.operator = operator
        self.question = question

    def reset(self) -> None:
        """Start an episode: clear per-episode state in the policy and the arbiter."""
        for part in (self.policy, self.arbiter):
            reset = getattr(part, "reset", None)
            if callable(reset):
                reset()

    def step(self, obs: Observation, *, rng: np.random.Generator) -> LayerStep:
        """Observe, take volunteered advice, decide, act on the choice."""
        for correction in self.operator.poll_corrections(obs):
            self.retriever.ingest(correction)

        action, uncertainty = self.policy.act(obs, (), rng=rng)
        decision = self.arbiter.decide(obs, uncertainty)

        retrieved_ids: tuple[str, ...] = ()
        asked = False
        refused = False
        latency = 0.0

        if decision.choice is Choice.RETRIEVE:
            result = self.retriever.retrieve(obs, RETRIEVE_K)
            live = tuple(
                e for e in result.entries if self.hygiene.staleness(e, obs) < STALENESS_LIMIT
            )
            retrieved_ids = tuple(e.entry_id for e in live)
            if live:
                action, uncertainty = self.policy.act(obs, tuple(e.text for e in live), rng=rng)

        elif decision.choice is Choice.ASK:
            response = self.operator.ask(OperatorQuery(question=self.question, observation=obs))
            asked = True
            latency = response.latency_s
            refused = response.refused
            note_ask = getattr(self.arbiter, "note_ask", None)
            if callable(note_ask):
                note_ask()
            if not response.refused:
                # An answer is operator knowledge like volunteered advice: it goes
                # into memory, so the robot need not ask twice about the same spot.
                answer = self.retriever.ingest(
                    Correction(
                        text=response.text,
                        observation=obs,
                        operator_id=getattr(self.operator, "operator_id", "operator"),
                    )
                )
                action, uncertainty = self.policy.act(obs, (response.text,), rng=rng)
                # The ask doubles as a chance to retire one stale entry. The answer
                # just given is the operator's current word, so it is never the one
                # reviewed.
                others = tuple(e for e in self.store.all() if e.entry_id != answer.entry_id)
                for entry in self.hygiene.select_for_review(others, obs, REVIEW_BUDGET):
                    self.store.invalidate(entry.entry_id)

        return LayerStep(
            action=action,
            uncertainty=uncertainty,
            decision=decision,
            retrieved_ids=retrieved_ids,
            asked=asked,
            operator_latency_s=latency,
            refused=refused,
        )


#: The five experimental conditions and the threshold baseline: arbiter kind, its
#: parameters, and the hygiene kind.
CONDITIONS: dict[str, tuple[str, dict[str, Any], str]] = {
    "no_memory": ("always_act", {}, "stage_decay"),
    "unconditional_retrieval": ("always_retrieve", {}, "stage_decay"),
    "ask_only": ("uncertainty_ask", {"threshold": 0.5}, "stage_decay"),
    "carma": ("cost_aware", {"probe_k": 3, "ask_budget": 10}, "stage_decay"),
    "carma_no_hygiene": ("cost_aware", {"probe_k": 3, "ask_budget": 10}, "none"),
    # Not one of the five: a threshold baseline seeing what carma sees, without prices.
    "gain_threshold": (
        "gain_threshold",
        {"gain_threshold": 0.5, "ask_threshold": 0.5, "probe_k": 3, "ask_budget": 10},
        "stage_decay",
    ),
}


def build_layer(
    policy: Policy,
    operator: Any,
    condition: str = "carma",
    *,
    cost_model: dict[str, Any] | None = None,
    retriever: str = "similarity",
    retriever_params: dict[str, Any] | None = None,
    embedder_dim: int = 256,
    question: str = "what should I do here?",
) -> DecisionLayer:
    """Wire a layer for one experimental condition.

    Args:
        policy: Anything with ``act(obs, context, *, rng) -> (action, uncertainty)``.
        operator: Anything with ``ask(query)``, ``poll_corrections(obs)``.
        condition: A key of :data:`CONDITIONS`.
        cost_model: Parameters of the linear cost model (seconds): ``recovery_s``,
            ``retrieval_s``, ``operator_s``, ``retrieval_efficacy``, ``ask_efficacy``,
            ``memory_risk``. Defaults are the study's; measure ``recovery_s`` and
            ``operator_s`` for your own setting.
        retriever: ``"similarity"`` (text similarity) or ``"spatial"`` (nearer
            advice scores higher, using ``obs.pose``).
        retriever_params: Parameters of the retriever (``min_score``, ``radius_m``).
        embedder_dim: Dimension of the offline hashing embedder.
        question: What the robot says when it asks.
    """
    if condition not in CONDITIONS:
        msg = f"unknown condition {condition!r}; expected one of {sorted(CONDITIONS)}"
        raise ValueError(msg)
    arbiter_kind, arbiter_params, hygiene_kind = CONDITIONS[condition]
    embedder = EMBEDDERS.create("hashing", dim=embedder_dim)
    store = STORES.create("in_memory")
    found = RETRIEVERS.create(retriever, **(retriever_params or {}))
    found.bind(embedder, store)
    arbiter = ARBITERS.create(arbiter_kind, **arbiter_params)
    bind = getattr(arbiter, "bind", None)
    if callable(bind):
        bind(COST_MODELS.create("linear", **(cost_model or {})), found)
    hygiene = HYGIENE.create(hygiene_kind)
    return DecisionLayer(policy, arbiter, found, store, hygiene, operator, question)
