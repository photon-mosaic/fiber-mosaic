"""Tests for the robust fitting helpers."""

import numpy as np
import pytest

pytest.importorskip("statsmodels")
from statsmodels.robust.norms import TukeyBiweight  # noqa: E402

from fiber_mosaic.processing.fit_utils import (  # noqa: E402
    AsymmetricTukeyBiweight,
    noise_std,
    nonlinear_fit,
    sum_of_exps,
)

T = np.arange(6000) / 20.0
TRUE = np.array([100.0, 60.0, 80.0, 20.0, 600.0])  # b_inf, 2 x (b, tau)
START = np.array([90.0, 50.0, 50.0, 10.0, 300.0])
BOUNDS = [(0, 300), (0, 300), (1, 5000), (0, 300), (1, 5000)]


def _trace():
    """Return the true baseline and a noisy trace with transients."""
    f0 = sum_of_exps(TRUE, T)
    events = np.zeros(T.size)
    events[300::300] = 30.0
    transients = np.convolve(events, np.exp(-np.arange(100) / 20.0))[: T.size]
    return f0, f0 + transients + np.random.default_rng(0).normal(0, 1, T.size)


def test_sum_of_exps_value_and_jacobian():
    """With or without b_inf, the Jacobian matches finite differences."""
    for params in (TRUE, TRUE[1:]):
        y, jac = sum_of_exps(params, T, return_jac=True)
        np.testing.assert_array_equal(y, sum_of_exps(params, T))
        for k in range(params.size):
            step = np.zeros(params.size)
            step[k] = 1e-6 * params[k]
            numeric = (sum_of_exps(params + step, T) - y) / step[k]
            np.testing.assert_allclose(
                jac[:, k], numeric, rtol=1e-3, atol=1e-6
            )
    assert sum_of_exps(TRUE, np.array([0.0]))[0] == TRUE[0] + TRUE[1] + TRUE[3]


def test_asymmetric_tukey_biweight():
    """It reduces to the symmetric norm and cuts each side at its own c."""
    z = np.linspace(-6, 6, 241)
    norm, symmetric = AsymmetricTukeyBiweight(3, 4), TukeyBiweight(c=4)
    same = AsymmetricTukeyBiweight(4, 4)
    for name in ("rho", "psi", "weights", "psi_deriv"):
        np.testing.assert_allclose(
            getattr(same, name)(z), getattr(symmetric, name)(z)
        )
    assert (
        norm.weights(np.array([2.9, 3.1, -3.1, -3.9, -4.1])) > 0
    ).tolist() == [True, False, True, True, False]
    np.testing.assert_allclose(norm.rho(z[z <= 0]), symmetric.rho(z[z <= 0]))
    one_sided = AsymmetricTukeyBiweight(3, np.inf)  # quadratic below zero
    np.testing.assert_allclose(one_sided.rho(-z[z > 0]), z[z > 0] ** 2 / 2)
    assert (one_sided.weights(-z[z > 0]) == 1).all()

    # the loss is continuous across zero and its slope is psi, also at the
    # cutoffs and for an infinite one
    grid, h = np.linspace(-5, 5, 101), 1e-6
    for cutoffs in ((3, 4), (3, np.inf)):
        smooth = AsymmetricTukeyBiweight(*cutoffs)
        slope = (smooth.rho(grid + h) - smooth.rho(grid - h)) / (2 * h)
        np.testing.assert_allclose(slope, smooth.psi(grid), atol=1e-4)


def test_robust_fit_ignores_transients():
    """The Tukey fit stays on the baseline; least squares is pulled up."""
    f0, y = _trace()
    ols, _ = nonlinear_fit(y, T, sum_of_exps, START, BOUNDS)
    norm = TukeyBiweight(c=4.685)
    robust, res = nonlinear_fit(
        y, T, sum_of_exps, START, BOUNDS, M=norm, fixed_sigma=1.0
    )

    assert np.abs(robust - f0).mean() < 0.5 * np.abs(ols - f0).mean()
    assert res.sigma == 1.0
    assert (res.weights[300::300] == 0).all()  # the transient peaks

    # a single-step schedule, a scale estimated from the residuals, a model
    # without analytic Jacobian and another optimizer reach the same baseline
    variants = (
        dict(fixed_sigma=1.0, sigma_anneal_steps=1),
        dict(),
        dict(fixed_sigma=1.0, model=lambda params, t: sum_of_exps(params, t)),
        dict(fixed_sigma=1.0, optimizer="SLSQP", optimizer_options={}),
    )
    for options in variants:
        model = options.pop("model", sum_of_exps)
        other, res = nonlinear_fit(
            y, T, model, START, BOUNDS, M=norm, **options
        )
        assert np.abs(other - f0).mean() < 2 * np.abs(robust - f0).mean()
    assert 0.5 < res.sigma < 2


def test_nonlinear_fit_weights_and_non_finite_samples():
    """Zero weights ignore a block; non-finite samples are left out."""
    f0, y = _trace()
    y[2000:2500] += 100.0  # a corrupted block
    weights = np.ones(T.size)
    weights[2000:2500] = 0.0
    fitted, _ = nonlinear_fit(
        y, T, sum_of_exps, START, BOUNDS, weights=weights
    )
    assert np.abs(fitted - f0).mean() < 2.0

    y, t = y.copy(), T.copy()
    y[10], t[20], weights[30] = np.nan, np.nan, np.nan
    with pytest.warns(UserWarning, match="dropping 3 non-finite"):
        fitted, _ = nonlinear_fit(
            y, t, sum_of_exps, START, BOUNDS, weights=weights
        )
    assert np.isnan(fitted[20]) and np.isfinite(np.delete(fitted, 20)).all()
    with pytest.raises(ValueError, match="every sample is non-finite"):
        nonlinear_fit(np.full(T.size, np.nan), T, sum_of_exps, START)

    # an exact fit has no residual scale: it is kept, with weights of 1
    exact, res = nonlinear_fit(
        np.full(T.size, 5.0),
        T,
        sum_of_exps,
        [5.0, 0.0, 1.0],
        M=TukeyBiweight(),
    )
    assert (exact == 5.0).all() and res.sigma == 0
    assert (res.weights == 1).all()


def test_noise_std():
    """Both methods recover the noise despite drift and transients."""
    noise = np.random.default_rng(1).normal(0.0, 2.0, 5000)
    spiky = noise.copy()
    spiky[::50] += 40.0
    slow = noise + 20 * np.sin(np.arange(5000) / 200.0)

    for method in ("median_filter", "diff"):
        for x in (noise, slow, spiky):
            assert noise_std(x, method) == pytest.approx(2.0, rel=0.1)
        # one value per signal along the axis; NaN only with skipna=False
        stacked = np.stack([noise, 3 * noise], axis=1)  # (samples, signals)
        both = noise_std(stacked, method, axis=0)
        assert both[1] == pytest.approx(3 * both[0])
        stacked[100, 0] = np.nan
        assert np.isnan(noise_std(stacked, method, axis=0)[0])
        skipped = noise_std(stacked, method, axis=0, skipna=True)
        assert skipped[0] == pytest.approx(both[0], rel=0.05)
    assert noise_std(noise, filter_length=3) < noise_std(noise)  # keeps less
    short = np.array([1.0, 2.0, np.nan, 4.0, 3.0])  # a filter longer than it
    assert np.isfinite(noise_std(short, filter_length=31, skipna=True))
    assert np.isnan(noise_std(np.ones(100)))  # no variation to measure
    assert np.isnan(noise_std(np.ones(1), "diff"))  # too short
    assert noise_std(np.ones(100), "diff") == 0
    with pytest.raises(ValueError, match="unknown noise method"):
        noise_std(noise, "welch")
