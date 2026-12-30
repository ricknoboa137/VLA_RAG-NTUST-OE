"""SO-101 forward and inverse kinematics (gripper facing down)."""

from __future__ import annotations

import numpy as np
import pytest

from kinematics import so101
from kinematics.so101 import KinematicsError

# A grid of gripper-down targets in front of the arm, all inside the measured
# gripper-down workspace (docs/so101-kinematics.md).
_TARGETS = [
    (x, y, z)
    for x in (0.16, 0.21, 0.26)
    for y in (-0.10, 0.0, 0.10)
    for z in (-0.04, 0.0, 0.04)
]


def test_urdf_angles_differ_only_in_wrist_roll() -> None:
    q = np.array([0.1, -0.2, 0.3, -0.4, 0.5])
    urdf = so101.to_urdf(q)
    assert urdf == pytest.approx([0.1, -0.2, 0.3, -0.4, 0.5 + np.pi / 2])
    assert so101.from_urdf(urdf) == pytest.approx(q)


def test_at_zero_the_arm_points_ahead_with_the_jaws_opening_sideways() -> None:
    """The follower's calibrated zero: arm level and forward, jaws opening horizontally."""
    grasp = so101.forward([0.0] * 5)
    assert grasp[:3, 3] == pytest.approx((0.3914, -0.0081, 0.2342), abs=5e-4)
    assert so101.tilt_from_down(grasp) == pytest.approx(np.pi / 2, abs=1e-3)
    assert abs(grasp[2, 0]) < 0.06, "the jaw-opening axis is horizontal"


@pytest.mark.parametrize("target", _TARGETS)
def test_inverse_kinematics_reaches_each_target_facing_down(
    target: tuple[float, ...],
) -> None:
    solution = so101.solve_down(target)
    assert so101.within_limits(solution.joints_rad)
    grasp = so101.forward(solution.joints_rad)
    assert np.linalg.norm(grasp[:3, 3] - np.array(target)) < 5e-4
    assert so101.tilt_from_down(grasp) < np.radians(0.5)
    wanted = so101.default_yaw(target)
    assert abs(np.sin(so101.grasp_yaw(grasp) - wanted)) < np.sin(np.radians(1.0))


@pytest.mark.parametrize("yaw_deg", [0.0, 30.0, 90.0, -60.0])
def test_the_jaws_can_take_any_yaw(yaw_deg: float) -> None:
    """Unlike NTUST's arm, the jaws' direction is free: wrist_roll sets it."""
    solution = so101.solve_down((0.22, 0.05, 0.0), np.radians(yaw_deg))
    grasp = so101.forward(solution.joints_rad)
    assert abs(np.sin(so101.grasp_yaw(grasp) - np.radians(yaw_deg))) < np.sin(
        np.radians(1.0)
    )


def test_an_out_of_reach_target_raises() -> None:
    with pytest.raises(KinematicsError, match="out of reach"):
        so101.solve_down((0.60, 0.0, 0.0))
    assert not so101.reachable_down((0.60, 0.0, 0.0))


def test_a_seed_picks_the_nearest_solution_and_the_answer_is_deterministic() -> None:
    first = so101.solve_down((0.22, 0.0, 0.0))
    near = so101.solve_down((0.225, 0.0, 0.0), seed_rad=first.joints_rad)
    assert np.abs(np.subtract(near.joints_rad, first.joints_rad)).max() < 0.1
    assert so101.solve_down((0.22, 0.0, 0.0)) == first


def test_bad_inputs_raise() -> None:
    with pytest.raises(KinematicsError):
        so101.forward([0.0] * 4)
    with pytest.raises(KinematicsError):
        so101.solve_down((0.2, 0.0))
