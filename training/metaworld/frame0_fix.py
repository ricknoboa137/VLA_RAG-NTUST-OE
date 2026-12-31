"""Make the first frame of a Meta-World episode show where the objects really are.

The bug (metaworld 3.0.0). ``SawyerXYZEnv.reset`` calls ``reset_model()``, then
gymnasium's ``MujocoEnv.reset``, which resets the MuJoCo data and calls
``reset_model()`` a second time. That second call draws the episode's object and
goal positions and writes them into the model (joint positions, body and site
positions) without running ``mujoco.mj_forward``. The world-frame positions the
renderer and the observation read are therefore still those of the state before
the draw: frame 0 shows stale objects or goals, and the scene jumps to the true
positions on the first step. In the protocol's ten tasks it moves by up to
27 cm in reach, push, pick-place, drawer-open and assembly
(``check_frame0.py`` measures it). The demonstrations are not affected; every
policy computes its first action chunk from the stale frame.

The fix, as NTUST describe it and reimplemented here: LeRobot's
``MetaworldEnv.reset`` is replaced at run time (LeRobot and Meta-World are not
modified) by one that

1. calls the original reset, so every episode starts from the same draw as before;
2. calls ``mujoco.mj_forward``, which recomputes world positions from the state
   without advancing time;
3. rebuilds the 39-D observation exactly as ``SawyerXYZEnv.reset`` does
   (current observation, previous-observation slot equal to it, goal);
4. formats it through LeRobot, which renders frame 0 again.

Nothing after frame 0 changes: ``step`` already runs ``mj_forward`` before
building its observation.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mujoco
import numpy as np

_ORIGINAL: dict[str, Callable[..., Any]] = {}
# Resets that went through the fix in this process; an evaluation records it as
# evidence that its environments really used the fixed reset.
FIXED_RESETS = {"count": 0}


def forward_observation(sawyer: Any) -> np.ndarray:
    """``mj_forward`` the Sawyer env, then its reset observation rebuilt from the true state.

    Mirrors the tail of ``SawyerXYZEnv.reset``: the first 18 entries (hand,
    gripper, objects) are repeated in the previous-observation slot 18:36, and
    ``_prev_obs`` is set to them, so the next ``step`` frame-stacks correctly.

    Args:
        sawyer: The underlying ``SawyerXYZEnv`` (``MetaworldEnv._env``).

    Returns:
        The 39-D observation, float64, positions in metres.
    """
    mujoco.mj_forward(sawyer.model, sawyer.data)
    obs = np.asarray(sawyer._get_obs(), dtype=np.float64)
    sawyer._prev_obs = obs[:18].copy()
    obs[18:36] = sawyer._prev_obs
    return obs


def _fixed_reset(
    self: Any, seed: int | None = None, **kwargs: Any
) -> tuple[Any, dict[str, Any]]:
    _observation, info = _ORIGINAL["reset"](self, seed=seed, **kwargs)
    raw = forward_observation(self._env)
    FIXED_RESETS["count"] += 1
    return self._format_raw_obs(raw), info


def install() -> None:
    """Replace ``lerobot.envs.metaworld.MetaworldEnv.reset`` with the fixed reset.

    Idempotent. Applies to environments in this process only: LeRobot's
    asynchronous vector envs would build theirs in fresh worker processes, which
    is one reason the protocol evaluates with ``use_async_envs: false``.
    """
    from lerobot.envs import metaworld

    if "reset" not in _ORIGINAL:
        _ORIGINAL["reset"] = metaworld.MetaworldEnv.reset
    metaworld.MetaworldEnv.reset = _fixed_reset  # type: ignore[method-assign]


def uninstall() -> None:
    """Restore LeRobot's own reset (used by the check, to compare both)."""
    from lerobot.envs import metaworld

    if "reset" in _ORIGINAL:
        metaworld.MetaworldEnv.reset = _ORIGINAL["reset"]  # type: ignore[method-assign]


def is_installed() -> bool:
    """Whether ``MetaworldEnv.reset`` is currently the fixed one."""
    from lerobot.envs import metaworld

    return metaworld.MetaworldEnv.reset is _fixed_reset
