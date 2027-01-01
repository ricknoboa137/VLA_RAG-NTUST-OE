"""The layer's :class:`Observation`, carrying what an arm policy needs.

The decision layer's types come from a navigation study. Following the
conventions in ``docs/decision-layer.md``: ``pose`` holds the gripper's (x, y)
with heading 0 (what the spatial retriever and hygiene measure distance on),
``instruction`` holds the task sentence, and ``stage`` is held constant. The
gripper's full position and the environment's own observation ride along in
two extra fields, which the layer passes through to the policy untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from carma_layer.types.core import Observation, PhenologyStage, Pose

#: Held constant: Meta-World has no crop stage, so hygiene reduces to age and distance.
STAGE = PhenologyStage.VEGETATIVE


@dataclass(frozen=True, slots=True)
class ArmObservation(Observation):
    """An :class:`Observation` with the gripper position and the raw environment observation.

    Attributes:
        hand: Gripper position (x, y, z) in metres, Meta-World world frame.
        env_obs: The environment's observation dict (``pixels``, ``agent_pos``),
            for the policy; the layer never reads it.
    """

    hand: tuple[float, float, float] = (0.0, 0.0, 0.0)
    env_obs: Any = None


def arm_observation(env_obs: dict[str, Any], *, t: float, instruction: str) -> ArmObservation:
    """Wrap one Meta-World observation (``pixels`` HWC RGB uint8, ``agent_pos`` 4-D).

    ``rgb`` is converted to BGR, the layer's image convention; the policy reads
    ``env_obs`` instead, unchanged.
    """
    pos = np.asarray(env_obs["agent_pos"], dtype=np.float64)
    hand = (float(pos[0]), float(pos[1]), float(pos[2]))
    pixels = np.asarray(env_obs["pixels"])
    return ArmObservation(
        rgb=np.ascontiguousarray(pixels[..., ::-1]),
        depth=None,
        pose=Pose(hand[0], hand[1], 0.0),
        t=t,
        instruction=instruction,
        stage=STAGE,
        hand=hand,
        env_obs=env_obs,
    )
