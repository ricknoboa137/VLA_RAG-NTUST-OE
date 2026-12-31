"""From sampled action chunks to an uncertainty in [0, 1], and how well it is calibrated.

SmolVLA draws its action chunk by integrating noise through a flow-matching
head, so K draws with different noise give K chunks. Where the demonstrations
agree the K chunks agree; where the policy is unsure they spread.
:func:`chunk_spread` measures that spread. A logistic curve
(:class:`LogisticCalibration`), fitted on demonstrations the policy never saw,
turns it into the probability that the executed chunk is "wrong": that its
mean absolute error against the demonstration's own actions exceeds a declared
threshold. The cost model reads that probability as the risk of acting.

Calibration is only claimed where it holds on data not used for the fit:
:func:`brier` and :func:`reliability` are reported on a fit half and a
held-out half separately.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def chunk_spread(samples: npt.ArrayLike) -> float:
    """Mean over chunk steps and action dimensions of the standard deviation across draws.

    Args:
        samples: Array ``(K, T, D)``: K sampled chunks of T steps of D-dimensional
            actions, in the environment's action units.

    Returns:
        The spread in action units; 0 when all K draws are identical.
    """
    s = np.asarray(samples, dtype=np.float64)
    if s.ndim != 3 or s.shape[0] < 2:
        msg = f"expected (K >= 2, T, D) samples, got shape {s.shape}"
        raise ValueError(msg)
    return float(s.std(axis=0).mean())


def chunk_error(executed: npt.ArrayLike, reference: npt.ArrayLike) -> float:
    """Mean absolute difference between an executed chunk and the reference actions.

    Compared over the steps both have (a demonstration may end before the
    chunk does), in action units.
    """
    a = np.asarray(executed, dtype=np.float64)
    b = np.asarray(reference, dtype=np.float64)
    n = min(len(a), len(b))
    if n == 0:
        msg = "nothing to compare: an empty chunk or reference"
        raise ValueError(msg)
    return float(np.abs(a[:n] - b[:n]).mean())


@dataclass(frozen=True)
class LogisticCalibration:
    """``u = 1 / (1 + exp(-(intercept + slope * spread)))``.

    Attributes:
        intercept: Log-odds at zero spread.
        slope: Change in log-odds per action unit of spread.
    """

    intercept: float
    slope: float

    def predict(self, spread: npt.ArrayLike) -> FloatArray:
        """Uncertainty in [0, 1] for each spread."""
        z = self.intercept + self.slope * np.asarray(spread, dtype=np.float64)
        return np.asarray(0.5 * (1.0 + np.tanh(0.5 * z)), dtype=np.float64)

    def __call__(self, spread: float) -> float:
        """Uncertainty in [0, 1] for one spread."""
        return float(self.predict(spread))


def fit_logistic(
    spread: npt.ArrayLike, wrong: npt.ArrayLike, *, l2: float = 1e-6, iterations: int = 100
) -> LogisticCalibration:
    """Fit :class:`LogisticCalibration` by Newton's method (deterministic).

    Args:
        spread: One spread per sample.
        wrong: 1 where the executed chunk was wrong, else 0.
        l2: Ridge penalty on both coefficients; keeps the fit finite when the
            two classes separate.
        iterations: Upper bound on Newton steps.
    """
    x = np.asarray(spread, dtype=np.float64)
    y = np.asarray(wrong, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1 or len(x) < 2:
        msg = "spread and wrong must be equal-length 1-D arrays of at least two samples"
        raise ValueError(msg)
    if not np.all((y == 0) | (y == 1)):
        msg = "wrong must hold only 0 and 1"
        raise ValueError(msg)
    design = np.column_stack([np.ones_like(x), x])
    w = np.zeros(2)
    for _ in range(iterations):
        p = 0.5 * (1.0 + np.tanh(0.5 * design @ w))
        grad = design.T @ (p - y) + l2 * w
        hess = design.T @ (design * (p * (1.0 - p))[:, None]) + l2 * np.eye(2)
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    return LogisticCalibration(intercept=float(w[0]), slope=float(w[1]))


def brier(predicted: npt.ArrayLike, wrong: npt.ArrayLike) -> float:
    """Mean squared difference between predicted probability and outcome (lower is better)."""
    p = np.asarray(predicted, dtype=np.float64)
    y = np.asarray(wrong, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def reliability(
    predicted: npt.ArrayLike, wrong: npt.ArrayLike, bins: int = 10
) -> list[dict[str, float]]:
    """Per equal-width probability bin: count, mean prediction and observed rate.

    Empty bins are left out. The expected calibration error is the
    count-weighted mean of ``abs(mean_predicted - observed)`` over these rows.
    """
    p = np.asarray(predicted, dtype=np.float64)
    y = np.asarray(wrong, dtype=np.float64)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    rows = []
    for b in range(bins):
        sel = idx == b
        if sel.any():
            rows.append(
                {
                    "bin_lo": b / bins,
                    "bin_hi": (b + 1) / bins,
                    "count": int(sel.sum()),
                    "mean_predicted": float(p[sel].mean()),
                    "observed": float(y[sel].mean()),
                }
            )
    return rows


def expected_calibration_error(predicted: npt.ArrayLike, wrong: npt.ArrayLike) -> float:
    """Count-weighted mean gap between prediction and outcome over :func:`reliability` bins."""
    rows = reliability(predicted, wrong)
    total = sum(r["count"] for r in rows)
    return float(sum(r["count"] * abs(r["mean_predicted"] - r["observed"]) for r in rows) / total)
