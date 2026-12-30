# SO-101 kinematics for gripper-position control

NTUST's actions are a gripper position (x, y, z) plus a gripper command, with the
gripper always facing down. The SO-101 is commanded in joint angles. This module
(`kinematics/so101.py`, numpy only) is the bridge, so the protocol's SO-101
setting can use the same action format as simulation and the NTUST arm.

```python
from kinematics import so101

grasp = so101.forward(q)                              # 4x4 grasp frame, arm base frame
sol = so101.solve_down((0.22, 0.0, 0.03))             # gripper facing down at x, y, z (m)
sol = so101.solve_down((0.22, 0.0, 0.03), yaw_rad=0)  # choose the jaws' direction
sol = so101.solve_down(next_xyz, seed_rad=sol.joints_rad)  # per-step control
sol.joints_rad                                        # the five arm joints
```

- **Frames.** Base frame: the arm's `base_link` (origin on the base's mounting
  face, z up, x forward). Grasp frame: between the jaw tips, z out along the jaws,
  x across them (the jaw-opening direction).
- **Joint convention.** The built follower's: LeRobot's calibrated zero. It
  equals the official URDF's on every joint except `wrist_roll`, where follower
  angle = URDF angle + pi/2 (`so101.to_urdf`, `so101.from_urdf`). The chain is the
  official URDF's (`TheRobotStudio/SO-ARM100`, Apache-2.0), copied verbatim.
- **Facing down.** `solve_down` returns joints that put the grasp at the target
  within 0.5 mm with the jaws pointing straight down within 0.5 degrees, inside
  the URDF's joint limits, or raises `KinematicsError`. `reachable_down` asks
  without raising.
- **Jaw direction.** NTUST's arm cannot choose it (it turns with the base); the
  SO-101 can, through `wrist_roll`. By default the jaws open across the line from
  the base to the target, NTUST's arrangement; `yaw_rad` sets any other.
- **Speed.** About 22 ms cold; about 2 ms when seeded with the previous solution,
  which returns the nearest solution (a 5 mm step moves no joint more than about
  5 degrees). Deterministic.

## Workspace, gripper facing down

Heights are relative to the arm base; 1 cm grid; default jaw direction.

| Height | Area | Distance straight ahead |
|---|---|---|
| z -0.188 (ground, 20 mm cube, arm on a 198 mm deck) | 0.050 m2 | x 0.09-0.26 m |
| z -0.10 | 0.078 m2 | x 0.04-0.31 m |
| z -0.05 | 0.092 m2 | x 0.10-0.32 m |
| z +0.010 (bench, 20 mm cube) | 0.094 m2 | x 0.10-0.31 m |
| z +0.05 | 0.074 m2 | x 0.12-0.29 m |
| z +0.10 | none | |

Facing down, objects are reachable in a band about 17 cm deep, widest around the
arm's own height: Meta-World-style tabletop tasks fit, floor-level ones are tight.

## Checks

`tests/test_so101_kinematics.py`: the zero pose, the URDF/follower angle
conversion, 27 gripper-down targets reached, any jaw yaw reachable, out-of-reach
targets raise, seeded answers are nearest and deterministic. Run with
`python -m pytest tests/test_so101_kinematics.py` (numpy and pytest only).
In the originating simulation, joint angles solved here and commanded to a
simulated SO-101 gave a gripper pose that matched forward kinematics to 0.011 mm.
The follower's calibrated zero is what the mapping assumes: verify a few poses on
your arm before trusting a grasp to the millimetre.
