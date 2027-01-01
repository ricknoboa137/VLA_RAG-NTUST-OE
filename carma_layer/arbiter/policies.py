"""The arbiters that define the experimental conditions.

Each experimental condition names one of these.
"""

from __future__ import annotations

from carma_layer.registry import Registry
from carma_layer.types import Arbiter
from carma_layer.types.core import Choice, Decision, Observation
from carma_layer.types.protocols import CostModel, Retriever

ARBITERS: Registry[Arbiter] = Registry("arbiter")


@ARBITERS.register("always_act")
class AlwaysAct:
    """Baseline floor: never retrieves, never asks."""

    def decide(self, obs: Observation, uncertainty: float) -> Decision:
        """Always choose ACT."""
        return Decision(
            choice=Choice.ACT,
            costs={Choice.ACT: 0.0, Choice.RETRIEVE: float("inf"), Choice.ASK: float("inf")},
            rationale="no-memory baseline",
        )


@ARBITERS.register("always_retrieve")
class AlwaysRetrieve:
    """The published retrieval-augmented pattern: retrieve on every step."""

    def decide(self, obs: Observation, uncertainty: float) -> Decision:
        """Always choose RETRIEVE."""
        return Decision(
            choice=Choice.RETRIEVE,
            costs={Choice.ACT: float("inf"), Choice.RETRIEVE: 0.0, Choice.ASK: float("inf")},
            rationale="unconditional retrieval baseline",
        )


@ARBITERS.register("uncertainty_ask")
class UncertaintyAsk:
    """Ask when uncertain, otherwise act. No memory is consulted.

    Args:
        threshold: Uncertainty above which the operator is queried.
    """

    def __init__(self, threshold: float = 0.5) -> None:
        self._threshold = threshold

    def decide(self, obs: Observation, uncertainty: float) -> Decision:
        """Choose ASK above the threshold, otherwise ACT."""
        ask = uncertainty >= self._threshold
        return Decision(
            choice=Choice.ASK if ask else Choice.ACT,
            costs={
                Choice.ACT: 0.0 if not ask else float("inf"),
                Choice.RETRIEVE: float("inf"),
                Choice.ASK: 0.0 if ask else float("inf"),
            },
            rationale=f"uncertainty {uncertainty:.2f} vs threshold {self._threshold:.2f}",
        )


@ARBITERS.register("cost_aware")
class CostAwareArbiter:
    """The proposed policy: price all three options and take the cheapest.

    Retrieval's expected gain is estimated by a cheap probe against the store,
    so the arbiter knows whether memory holds anything relevant *before* paying
    for a full retrieval. That probe is what separates this from unconditional
    retrieval; without it the comparison would be unfair to the baseline.

    Args:
        probe_k: How many entries the gain probe looks at.
        ask_budget: Maximum queries per episode. Exceeding it makes ASK
            infinitely expensive, which models an operator's finite patience.
    """

    def __init__(self, probe_k: int = 3, ask_budget: int = 10) -> None:
        self._probe_k = probe_k
        self._ask_budget = ask_budget
        self._asks_used = 0
        self._cost_model: CostModel | None = None
        self._retriever: Retriever | None = None

    def bind(self, cost_model: CostModel, retriever: Retriever) -> None:
        """Attach collaborators. Called once by ``carma.config.build``."""
        self._cost_model = cost_model
        self._retriever = retriever

    def reset(self) -> None:
        """Clear the per-episode ask budget."""
        self._asks_used = 0

    def note_ask(self) -> None:
        """Record that a query was actually issued."""
        self._asks_used += 1

    def decide(self, obs: Observation, uncertainty: float) -> Decision:
        """Price ACT, RETRIEVE and ASK, and return the cheapest."""
        if self._cost_model is None or self._retriever is None:
            msg = "arbiter used before bind()"
            raise RuntimeError(msg)

        probe = self._retriever.retrieve(obs, self._probe_k)
        expected_gain = probe.best_score
        risk = self._cost_model.risk(uncertainty, expected_gain)

        costs = {
            Choice.ACT: self._cost_model.cost_act(risk),
            Choice.RETRIEVE: self._cost_model.cost_retrieve(risk, expected_gain),
            Choice.ASK: (
                self._cost_model.cost_ask(risk)
                if self._asks_used < self._ask_budget
                else float("inf")
            ),
        }
        # Ties resolve toward the cheaper-for-the-human option by enumeration
        # order: ACT, then RETRIEVE, then ASK.
        choice = min(costs, key=lambda c: (costs[c], list(Choice).index(c)))
        return Decision(
            choice=choice,
            costs=costs,
            rationale=(
                f"u={uncertainty:.2f} gain={expected_gain:.2f} risk={risk:.2f} "
                f"asks={self._asks_used}/{self._ask_budget}"
            ),
        )


@ARBITERS.register("gain_threshold")
class GainThresholdArbiter:
    """A plain threshold baseline: retrieve where memory matches, ask when unsure.

    No prices: RETRIEVE when the memory probe's best score reaches
    ``gain_threshold``, otherwise ASK when the uncertainty reaches
    ``ask_threshold`` (within ``ask_budget``), otherwise ACT. It sees exactly
    what the cost-aware arbiter sees, so the difference between the two is the
    pricing, not the information.

    Args:
        gain_threshold: Probe score in ``[0, 1]`` from which memory is used.
        ask_threshold: Uncertainty in ``[0, 1]`` from which the operator is asked.
        probe_k: How many entries the probe looks at.
        ask_budget: Maximum queries per episode.
    """

    def __init__(
        self,
        gain_threshold: float = 0.5,
        ask_threshold: float = 0.5,
        probe_k: int = 3,
        ask_budget: int = 10,
    ) -> None:
        self._gain_threshold = gain_threshold
        self._ask_threshold = ask_threshold
        self._probe_k = probe_k
        self._ask_budget = ask_budget
        self._asks_used = 0
        self._retriever: Retriever | None = None

    def bind(self, cost_model: CostModel, retriever: Retriever) -> None:
        """Attach the retriever. The cost model is accepted and not used."""
        self._retriever = retriever

    def reset(self) -> None:
        """Clear the per-episode ask budget."""
        self._asks_used = 0

    def note_ask(self) -> None:
        """Record that a query was actually issued."""
        self._asks_used += 1

    def decide(self, obs: Observation, uncertainty: float) -> Decision:
        """Retrieve on a strong memory match, else ask when unsure, else act."""
        if self._retriever is None:
            msg = "arbiter used before bind()"
            raise RuntimeError(msg)
        gain = self._retriever.retrieve(obs, self._probe_k).best_score
        if gain >= self._gain_threshold:
            choice = Choice.RETRIEVE
        elif uncertainty >= self._ask_threshold and self._asks_used < self._ask_budget:
            choice = Choice.ASK
        else:
            choice = Choice.ACT
        costs = {c: (0.0 if c is choice else float("inf")) for c in Choice}
        return Decision(
            choice=choice,
            costs=costs,
            rationale=(
                f"gain={gain:.2f} vs {self._gain_threshold:.2f}, u={uncertainty:.2f} vs "
                f"{self._ask_threshold:.2f}, asks={self._asks_used}/{self._ask_budget}"
            ),
        )
