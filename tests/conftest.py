"""Shared fixtures. No network, no GPU, no simulator."""

from __future__ import annotations

import numpy as np
import pytest

from carma_layer.types.core import Observation, PhenologyStage, Pose


@pytest.fixture
def rng() -> np.random.Generator:
    """A seeded generator. Nothing in the suite uses global randomness."""
    return np.random.default_rng(1234)


@pytest.fixture
def observation() -> Observation:
    """A small synthetic observation."""
    img = np.zeros((60, 80, 3), dtype=np.uint8)
    img[:30] = (200, 190, 175)
    img[30:] = (40, 130, 60)
    return Observation(
        rgb=img,
        depth=None,
        pose=Pose(0.0, 0.0, 0.0),
        t=0.0,
        instruction="follow the row and stop at the headland",
        stage=PhenologyStage.VEGETATIVE,
    )
