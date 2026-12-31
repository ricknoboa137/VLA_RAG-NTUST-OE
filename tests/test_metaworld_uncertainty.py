"""Spread, error, the logistic fit and its scores, against hand-computed values."""

from __future__ import annotations

import numpy as np
import pytest

from carma_metaworld.uncertainty import (
    LogisticCalibration,
    brier,
    chunk_error,
    chunk_spread,
    expected_calibration_error,
    fit_logistic,
    reliability,
)


def test_spread_is_the_mean_std_across_draws() -> None:
    samples = np.zeros((2, 3, 2))
    samples[1] += 2.0  # std of {0, 2} is 1 everywhere
    assert chunk_spread(samples) == pytest.approx(1.0)
    assert chunk_spread(np.ones((4, 5, 4))) == 0.0
    with pytest.raises(ValueError, match="K >= 2"):
        chunk_spread(np.zeros((1, 3, 2)))


def test_error_uses_the_overlap() -> None:
    executed = np.zeros((5, 2))
    reference = np.ones((3, 2))
    assert chunk_error(executed, reference) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="empty"):
        chunk_error(np.zeros((0, 2)), reference)


def test_logistic_prediction_matches_the_formula() -> None:
    cal = LogisticCalibration(intercept=-1.0, slope=2.0)
    assert cal(0.5) == pytest.approx(0.5)
    assert cal(0.0) == pytest.approx(1.0 / (1.0 + np.e))


def test_fit_recovers_known_coefficients() -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 1.0, 20000)
    y = (rng.random(20000) < LogisticCalibration(-3.0, 6.0).predict(x)).astype(float)
    fit = fit_logistic(x, y)
    assert fit.intercept == pytest.approx(-3.0, abs=0.15)
    assert fit.slope == pytest.approx(6.0, abs=0.3)
    assert fit_logistic(x, y) == fit  # deterministic


def test_fit_stays_finite_when_the_classes_separate() -> None:
    fit = fit_logistic(np.array([0.0, 0.1, 0.9, 1.0]), np.array([0.0, 0.0, 1.0, 1.0]))
    assert np.isfinite(fit.slope) and fit.slope > 0


def test_fit_refuses_bad_labels() -> None:
    with pytest.raises(ValueError, match="only 0 and 1"):
        fit_logistic(np.array([0.0, 1.0]), np.array([0.0, 0.5]))


def test_brier_and_reliability_by_hand() -> None:
    p = np.array([0.1, 0.1, 0.9, 0.9])
    y = np.array([0.0, 1.0, 1.0, 1.0])
    assert brier(p, y) == pytest.approx((0.01 + 0.81 + 0.01 + 0.01) / 4)
    rows = reliability(p, y)
    assert [(r["count"], r["observed"]) for r in rows] == [(2, 0.5), (2, 1.0)]
    assert expected_calibration_error(p, y) == pytest.approx((2 * 0.4 + 2 * 0.1) / 4)
