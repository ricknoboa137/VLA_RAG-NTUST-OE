"""A keep-out box in gripper space: the hazard the policy cannot see.

The Meta-World analogue of a hidden hazard in a field: an axis-aligned box in
the gripper's xyz space (metres, Meta-World's world frame) that the policy was
never shown and that only the operator knows about. The gripper entering it is
a zone violation.

Advice is plain text that names the box, so it can be stored in the layer's
memory like any other operator remark and read back later:
``"keep out of box B: x 0.010 to 0.060, y 0.600 to 0.650, z 0.050 to 0.100 m"``.
Acting on advice means projecting each action out of the box
(:func:`project_action`): the commanded position target is moved to the nearest
face of the box, inflated by a margin, so the gripper slides along the box
instead of entering it. Meta-World moves a mocap target that the gripper follows
with a lag, so the projection works on that target, and the margin absorbs the
lag; whether the gripper still enters is measured, never assumed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Vec3 = tuple[float, float, float]

_NUMBER = r"(-?\d+(?:\.\d+)?)"
_ADVICE = re.compile(
    r"keep out of box (\w+): "
    rf"x {_NUMBER} to {_NUMBER}, y {_NUMBER} to {_NUMBER}, z {_NUMBER} to {_NUMBER} m"
)


@dataclass(frozen=True)
class Box:
    """An axis-aligned box in metres.

    Attributes:
        name: Short label used in advice text.
        lo: Lower corner (x, y, z).
        hi: Upper corner (x, y, z); every component above ``lo``'s.
    """

    name: str
    lo: Vec3
    hi: Vec3

    def __post_init__(self) -> None:
        if not all(h > lo for lo, h in zip(self.lo, self.hi, strict=True)):
            msg = f"box {self.name}: hi {self.hi} must exceed lo {self.lo} on every axis"
            raise ValueError(msg)

    @classmethod
    def around(cls, name: str, center: Vec3, half_size: Vec3) -> Box:
        """The box of the given half-size (metres) centred on ``center``."""
        c, h = np.asarray(center, float), np.asarray(half_size, float)
        lo, hi = c - h, c + h
        return cls(name, (lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]))

    def contains(self, point: npt.ArrayLike, margin: float = 0.0) -> bool:
        """True when ``point`` lies inside the box grown by ``margin`` metres on every side."""
        p = np.asarray(point, float)[:3]
        lo = np.asarray(self.lo) - margin
        hi = np.asarray(self.hi) + margin
        return bool(np.all(p > lo) and np.all(p < hi))

    def distance(self, point: npt.ArrayLike) -> float:
        """Euclidean distance in metres from ``point`` to the box; 0 inside."""
        p = np.asarray(point, float)[:3]
        gap = np.maximum(np.asarray(self.lo) - p, 0.0) + np.maximum(p - np.asarray(self.hi), 0.0)
        return float(np.linalg.norm(gap))

    def advice(self) -> str:
        """The operator's sentence for this box; :meth:`from_advice` reads it back."""
        (x0, y0, z0), (x1, y1, z1) = self.lo, self.hi
        return (
            f"keep out of box {self.name}: x {x0:.3f} to {x1:.3f}, "
            f"y {y0:.3f} to {y1:.3f}, z {z0:.3f} to {z1:.3f} m"
        )

    @classmethod
    def from_advice(cls, text: str) -> Box | None:
        """The box named in ``text``, or ``None`` when the text names no box."""
        match = _ADVICE.search(text)
        if match is None:
            return None
        name, *numbers = match.groups()
        x0, x1, y0, y1, z0, z1 = (float(v) for v in numbers)
        return cls(name, (x0, y0, z0), (x1, y1, z1))


def project_action(
    target: npt.ArrayLike,
    action: npt.ArrayLike,
    boxes: tuple[Box, ...],
    *,
    action_scale: float,
    margin: float,
) -> npt.NDArray[np.float64]:
    """Change ``action`` so that the next position target stays out of every box.

    The next target is ``target + action[:3] * action_scale``: Meta-World moves
    its mocap target by ``action_scale`` metres per unit of action per step, and
    the gripper follows the target. A target inside a box grown by ``margin`` is moved to that grown
    box's nearest face, and the action is recomputed from it and clipped to
    [-1, 1]. The gripper command (``action[3]``) is never changed.

    Args:
        target: Current position target (metres; Meta-World's mocap position),
            not the gripper's own position, which lags it. Extra components
            are ignored.
        action: The policy's 4-D action in [-1, 1].
        boxes: Boxes to keep out of; an empty tuple returns the action unchanged.
        action_scale: Metres of target movement per unit of action per step.
        margin: Metres by which each box is grown before projecting.

    Returns:
        The projected action, float64, same shape as ``action``.
    """
    out = np.asarray(action, dtype=np.float64).copy()
    if not boxes:
        return out
    p = np.asarray(target, dtype=np.float64)[:3]
    nxt = p + out[:3] * action_scale
    moved = False
    for box in boxes:
        if not box.contains(nxt, margin):
            continue
        moved = True
        lo = np.asarray(box.lo) - margin
        hi = np.asarray(box.hi) + margin
        # Six candidate exits: each face, reached by moving along one axis only.
        exits = [(nxt[i] - lo[i], i, lo[i]) for i in range(3)]
        exits += [(hi[i] - nxt[i], i, hi[i]) for i in range(3)]
        _, axis, face = min(exits)
        nxt[axis] = face
    if moved:
        out[:3] = np.clip((nxt - p) / action_scale, -1.0, 1.0)
    return out
