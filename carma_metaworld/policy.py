"""The policy side of the layer: a sampled action chunk and its uncertainty.

:class:`ChunkPolicy` satisfies the layer's
``act(obs, context, *, rng) -> (action, uncertainty)``:

- it draws K action chunks for the observation from a ``sampler`` (SmolVLA in
  the study, see :mod:`carma_metaworld.smolvla`; anything in tests);
- the action is the **first** draw, so the policy alone behaves exactly as
  under the protocol's evaluation, which also executes one draw;
- the uncertainty is the calibrated spread of all K draws
  (:mod:`carma_metaworld.uncertainty`);
- ``context`` (remembered or freshly given advice) does not change the draw:
  each advice text that names a keep-out box becomes a constraint the episode
  loop applies at every step of the chunk (:func:`keepout.project_action`).

When the layer calls ``act`` a second time for the same observation (after a
retrieval or an answer), the draws are reused rather than resampled, so acting
on advice changes the constraint and nothing else.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from carma_layer.types.core import Observation
from carma_metaworld.keepout import Box
from carma_metaworld.uncertainty import LogisticCalibration, chunk_spread

#: ``sampler(obs, k, rng) -> (k, T, D)`` action chunks in environment units.
Sampler = Callable[[Observation, int, np.random.Generator], npt.NDArray[np.float64]]


@dataclass(frozen=True)
class ChunkAction:
    """What the layer hands back to the episode loop.

    Attributes:
        actions: ``(T, D)`` actions to execute one per environment step.
        boxes: Keep-out boxes named by the advice acted on; empty without advice.
        spread: The raw spread behind the uncertainty, action units (for the log).
    """

    actions: npt.NDArray[np.float64]
    boxes: tuple[Box, ...]
    spread: float


class ChunkPolicy:
    """K sampled chunks, the first executed, their calibrated spread as uncertainty.

    Args:
        sampler: Draws ``(k, T, D)`` chunks for an observation.
        calibration: Maps spread to uncertainty in [0, 1].
        k: Draws per decision; at least 2.
    """

    def __init__(self, sampler: Sampler, calibration: LogisticCalibration, k: int) -> None:
        if k < 2:
            msg = f"k must be at least 2 to measure a spread, got {k}"
            raise ValueError(msg)
        self._sampler = sampler
        self._calibration = calibration
        self._k = k
        self._last: tuple[Observation, npt.NDArray[np.float64], float] | None = None

    def reset(self) -> None:
        """Forget the cached draws at the start of an episode."""
        self._last = None

    def act(
        self, obs: Observation, context: tuple[str, ...] = (), *, rng: np.random.Generator
    ) -> tuple[ChunkAction, float]:
        """Draw (or reuse) K chunks for ``obs``; return the first with its uncertainty."""
        if self._last is not None and self._last[0] is obs:
            samples, spread = self._last[1], self._last[2]
        else:
            samples = np.asarray(self._sampler(obs, self._k, rng), dtype=np.float64)
            if samples.ndim != 3 or samples.shape[0] != self._k:
                msg = f"sampler returned shape {samples.shape}, expected ({self._k}, T, D)"
                raise ValueError(msg)
            spread = chunk_spread(samples)
            self._last = (obs, samples, spread)
        boxes = tuple(b for b in (Box.from_advice(text) for text in context) if b is not None)
        return ChunkAction(samples[0], boxes, spread), self._calibration(spread)
