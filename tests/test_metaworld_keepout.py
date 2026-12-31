"""Keep-out box geometry, advice text and action projection."""

from __future__ import annotations

import numpy as np
import pytest

from carma_metaworld.keepout import Box, project_action

BOX = Box("B", (0.0, 0.6, 0.05), (0.05, 0.65, 0.10))
SCALE = 0.01


def test_advice_round_trips_to_millimetres() -> None:
    back = Box.from_advice("operator: " + BOX.advice() + ". thanks")
    assert back == BOX
    assert Box.from_advice("nothing to avoid here, carry on") is None


def test_contains_distance_and_margin() -> None:
    assert BOX.contains((0.025, 0.625, 0.075))
    assert not BOX.contains((0.06, 0.625, 0.075))
    assert BOX.contains((0.055, 0.625, 0.075), margin=0.01)
    assert BOX.distance((0.025, 0.625, 0.075)) == 0.0
    assert BOX.distance((0.08, 0.625, 0.075)) == pytest.approx(0.03)
    assert BOX.distance((0.08, 0.69, 0.075)) == pytest.approx(0.05)


def test_a_bad_box_is_refused() -> None:
    with pytest.raises(ValueError, match="must exceed"):
        Box("bad", (0.0, 0.0, 0.0), (0.1, 0.0, 0.1))


def test_around_builds_the_centred_box() -> None:
    box = Box.around("C", (0.1, 0.5, 0.2), (0.02, 0.03, 0.04))
    assert np.allclose(box.lo, (0.08, 0.47, 0.16)) and np.allclose(box.hi, (0.12, 0.53, 0.24))


def test_no_boxes_or_a_safe_target_leaves_the_action_alone() -> None:
    a = np.array([0.5, -0.2, 0.1, 1.0])
    assert np.array_equal(project_action((0.3, 0.3, 0.3), a, (), action_scale=SCALE, margin=0.0), a)
    assert np.array_equal(
        project_action((0.3, 0.3, 0.3), a, (BOX,), action_scale=SCALE, margin=0.01), a
    )


def test_a_step_into_the_box_stops_at_its_grown_face_and_keeps_sliding() -> None:
    hand = np.array([0.065, 0.62, 0.07])  # 1.5 cm outside the +x face
    a = np.array([-1.0, 0.5, 0.0, -1.0])  # would move 1 cm into x, 0.5 cm along y
    out = project_action(hand, a, (BOX,), action_scale=SCALE, margin=0.01)
    target = hand + out[:3] * SCALE
    assert target[0] == pytest.approx(0.06)  # the face grown by the margin
    assert target[1] == pytest.approx(0.625)  # the sliding component survives
    assert out[3] == -1.0  # gripper untouched
    assert not BOX.contains(target, margin=0.01 - 1e-9)


def test_projection_is_clipped_to_the_action_range() -> None:
    hand = np.array([0.025, 0.625, 0.09])  # already inside: nearest exit is the top face
    out = project_action(hand, np.zeros(4), (BOX,), action_scale=SCALE, margin=0.02)
    assert out[2] == 1.0  # 3 cm needed, 1 cm allowed this step
