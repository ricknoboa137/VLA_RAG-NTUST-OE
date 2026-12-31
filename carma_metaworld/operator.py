"""A scripted operator who knows where the keep-out box is.

Like ``carma_layer.operator.scripted.ScriptedOperator``, this makes the study
reproducible; it is not a model of a person, and no claim about human
behaviour may rest on it. Its latency is a declared distribution (in the study
file), not a measurement: NTUST's arm and our SO-101 replace it with measured
answer times.

The operator is an oracle about the box, as someone who set up the table would
be. Asked while the gripper is within ``advice_range_m`` of the box, it answers
with the box's advice; asked elsewhere, it says there is nothing to avoid. It
volunteers the advice unasked at most once per episode, with probability
``warning_rate``, the first time the gripper comes within range; volunteered
advice is what fills memory for later episodes.
"""

from __future__ import annotations

import numpy as np

from carma_layer.types.core import Correction, Observation, OperatorQuery, OperatorResponse
from carma_metaworld.keepout import Box

NOTHING_TO_AVOID = "nothing to avoid here, carry on"


def _hand(obs: Observation) -> tuple[float, float, float]:
    hand = getattr(obs, "hand", None)
    if hand is None:
        msg = "the keep-out operator needs an ArmObservation (with .hand)"
        raise TypeError(msg)
    return hand  # type: ignore[no-any-return]


class KeepOutOperator:
    """Answers about one keep-out box after a sampled latency.

    Args:
        box: The box only the operator knows.
        latency_median_s: Median of the log-normal answer latency, seconds.
        latency_sigma: Shape of that log-normal.
        refusal_rate: Probability that a question goes unanswered (the latency
            is still paid).
        advice_range_m: Gripper-to-box distance within which the operator talks
            about the box.
        warning_rate: Per-episode probability of volunteering the advice once.
        seed: Seed of the operator's own generator.
        operator_id: Provenance recorded in memory.
    """

    def __init__(
        self,
        box: Box,
        *,
        latency_median_s: float,
        latency_sigma: float,
        refusal_rate: float,
        advice_range_m: float,
        warning_rate: float,
        seed: int,
        operator_id: str = "scripted-keepout",
    ) -> None:
        self.box = box
        self._median = latency_median_s
        self._sigma = latency_sigma
        self._refusal_rate = refusal_rate
        self._range = advice_range_m
        self._warning_rate = warning_rate
        self._rng = np.random.default_rng(seed)
        self._operator_id = operator_id
        self._will_warn = False

    @property
    def operator_id(self) -> str:
        """Provenance recorded on everything this operator says."""
        return self._operator_id

    @property
    def mean_latency_s(self) -> float:
        """Mean of the latency distribution: ``median * exp(sigma**2 / 2)``, seconds."""
        return float(self._median * np.exp(0.5 * self._sigma**2))

    def begin_episode(self) -> None:
        """Decide, for this episode, whether the operator will volunteer the advice."""
        self._will_warn = bool(self._rng.random() < self._warning_rate)

    def ask(self, query: OperatorQuery) -> OperatorResponse:
        """Answer after a sampled latency: the box's advice when near it, else a no-op remark."""
        latency = float(self._rng.lognormal(np.log(self._median), self._sigma))
        if self._rng.random() < self._refusal_rate:
            return OperatorResponse(text="", latency_s=latency, refused=True)
        near = self.box.distance(_hand(query.observation)) <= self._range
        return OperatorResponse(
            text=self.box.advice() if near else NOTHING_TO_AVOID, latency_s=latency
        )

    def poll_corrections(self, obs: Observation) -> tuple[Correction, ...]:
        """Volunteer the advice once, if decided this episode, on first coming within range."""
        if not self._will_warn or self.box.distance(_hand(obs)) > self._range:
            return ()
        self._will_warn = False
        return (Correction(text=self.box.advice(), observation=obs, operator_id=self._operator_id),)
