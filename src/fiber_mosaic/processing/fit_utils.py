# The code adapted from aind-ophys-utils is used under its license:
#
# MIT License
#
# Copyright (c) 2022 Allen Institute for Neural Dynamics
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Robust fitting helpers behind the dF/F baseline.

Adapted from aind-ophys-utils (commit 91fbd63, license above):
``sum_of_exps`` and ``nonlinear_fit`` from ``baseline_fitting`` and
``noise_std`` from ``signal_utils``, without the JAX backend, parallelism and
the ``fft`` and ``welch`` noise methods; the ``diff`` noise method is new.
"""

import inspect
import warnings

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import OptimizeResult, minimize
from statsmodels.robust import scale
from statsmodels.robust.norms import (
    LeastSquares,
    RobustNorm,
    TukeyBiweight,
)


def sum_of_exps(
    params: np.ndarray, t: np.ndarray, return_jac: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate ``b_inf + sum_i b_i exp(-t / tau_i)``, the offset optional.

    Parameters
    ----------
    params : np.ndarray
        Interleaved amplitude and time-constant pairs
        ``(b_1, tau_1, b_2, tau_2, ...)``. With an odd number of parameters
        the first one is the offset: ``[b_inf, b_1, tau_1, ...]``. Negative
        amplitudes are allowed, e.g. for a brightening term.
    t : np.ndarray
        Sample times.
    return_jac : bool, default: False
        Also return the analytic Jacobian.

    Returns
    -------
    y : np.ndarray
        The model at ``t``.
    jac : np.ndarray
        Jacobian with respect to ``params``, shape ``(len(t), len(params))``.
        Only returned if ``return_jac`` is True.
    """
    first = len(params) % 2
    y = params[0] if first else 0.0
    if return_jac:
        jac = np.empty((t.size, len(params)))
        if first:
            jac[:, 0] = 1.0
    for j in range(first, len(params), 2):
        amplitude, tau = params[j], params[j + 1]
        decay = np.exp(-t / tau)
        y = y + amplitude * decay
        if return_jac:
            jac[:, j] = decay
            jac[:, j + 1] = amplitude / tau**2 * (t * decay)
    return (y, jac) if return_jac else y


class AsymmetricTukeyBiweight(RobustNorm):
    """Tukey biweight with a cutoff per sign of the residual.

    Parameters
    ----------
    c_pos, c_neg : float, default: 4.685
        Tuning constants for positive and negative residuals; the smaller
        one rejects that side sooner. ``np.inf`` leaves that side quadratic.
    """

    def __init__(self, c_pos: float = 4.685, c_neg: float = 4.685):
        self._pos, self._neg = (
            LeastSquares() if np.isinf(c) else TukeyBiweight(c=c)
            for c in (c_pos, c_neg)
        )

    def _by_sign(self, name, z):
        """Apply the method ``name`` of the norm for the sign of each ``z``."""
        z = np.asarray(z, dtype=float)
        return np.where(
            z > 0, getattr(self._pos, name)(z), getattr(self._neg, name)(z)
        )

    def rho(self, z):
        """Return the loss."""
        return self._by_sign("rho", z)

    def psi(self, z):
        """Return the derivative of the loss."""
        return self._by_sign("psi", z)

    def weights(self, z):
        """Return the re-weighting factors ``psi(z) / z``."""
        return self._by_sign("weights", z)

    def psi_deriv(self, z):
        """Return the derivative of ``psi``."""
        return self._by_sign("psi_deriv", z)


def _loss(model, y, t, M, sigma, has_jac, weights):
    """Return the least-squares (``sigma=None``) or robust loss function.

    The least-squares loss is weighted by ``weights``. The function returns
    the loss, and its gradient if the model has a Jacobian.
    """
    w = 1.0 if weights is None else weights

    def loss(theta):
        if has_jac:
            prediction, jac = model(theta, t, return_jac=True)
        else:
            prediction = model(theta, t)
        u = y - prediction
        if sigma is None:
            value, grad = np.sum(w * u**2), -2.0 * w * u
        else:
            u = u / sigma
            value, grad = np.sum(M.rho(u)), -M.psi(u) / sigma
        return (value, jac.T @ grad) if has_jac else value

    return loss


def _finite_samples(trace, t, weights):
    """Return the finite samples of trace, time and weight, and their mask."""
    trace = np.asarray(trace)
    valid = np.isfinite(trace) & np.isfinite(t)
    if weights is not None:
        weights = np.asarray(weights)
        valid &= np.isfinite(weights)
    if not valid.any():
        raise ValueError("every sample is non-finite -- nothing to fit")
    if not valid.all():
        warnings.warn(
            f"dropping {(~valid).sum()} non-finite sample(s) before fitting",
            stacklevel=3,
        )
    weights = None if weights is None else weights[valid]
    return trace[valid], t[valid], weights, valid


def nonlinear_fit(
    trace: np.ndarray,
    t: np.ndarray,
    model,
    x0: np.ndarray,
    bounds=None,
    M: RobustNorm | None = None,
    weights: np.ndarray | None = None,
    fixed_sigma: float | None = None,
    maxiter: int = 5,
    tol: float = 1e-3,
    sigma_anneal_steps: int = 4,
    optimizer: str = "L-BFGS-B",
    optimizer_options: dict | None = None,
) -> tuple[np.ndarray, OptimizeResult]:
    """Fit a nonlinear model to a 1-D trace.

    Without ``M`` this is least squares. With a robust norm ``M`` it is
    iteratively re-weighted: the least-squares fit warm-starts fits of
    ``sum(M.rho(residual / sigma))``. ``sigma`` is the MAD of the residuals,
    re-estimated every iteration, or, with ``fixed_sigma``, a geometric ramp
    from ``max(fixed_sigma, MAD)`` down to ``fixed_sigma`` over
    ``sigma_anneal_steps`` iterations, then held there. Starting loose keeps
    the fit out of the local minimum it finds when the trend must pass below
    heavy one-sided activity.

    Samples where the trace, the time or the weight is not finite are left
    out of the fit, with a warning.

    Parameters
    ----------
    trace : np.ndarray
        Observed signal, shape ``(N,)``.
    t : np.ndarray
        Times passed to ``model``, shape ``(N,)``.
    model : callable
        ``model(params, t)``. If it also accepts ``return_jac=True`` and then
        returns ``(prediction, jacobian)``, the analytic Jacobian is used,
        otherwise scipy estimates the gradient.
    x0 : np.ndarray
        Initial parameters.
    bounds : sequence of (min, max), optional
        Parameter bounds.
    M : RobustNorm, optional
        Robust norm, e.g. statsmodels' ``TukeyBiweight``. ``None`` fits by
        least squares.
    weights : np.ndarray, optional
        Per-sample weights of the least-squares loss, shape ``(N,)``; with
        ``M`` they only weight the warm-start fit, e.g. to continue from a
        previous fit's ``res.weights``. Default: uniform.
    fixed_sigma : float, optional
        Target scale of the robust fit.
    maxiter : int, default: 5
        Maximum number of re-weighting iterations, raised to
        ``sigma_anneal_steps`` if that is larger.
    tol : float, default: 1e-3
        The iterations stop when the relative parameter change is below this.
    sigma_anneal_steps : int, default: 4
        Number of scales in the ramp to ``fixed_sigma``, endpoints included;
        1 uses ``fixed_sigma`` throughout.
    optimizer : str, default: "L-BFGS-B"
        Method of :func:`scipy.optimize.minimize`.
    optimizer_options : dict, optional
        Options of :func:`scipy.optimize.minimize`. Default: those of the
        optimizer.

    Returns
    -------
    fitted : np.ndarray
        The model at the fitted parameters, shape ``(N,)``; NaN where ``t``
        is not finite.
    res : OptimizeResult
        Result of the last scipy fit. With ``M`` it also has ``res.sigma``,
        the final scale, and ``res.weights``, the robust weight of each
        sample used in the fit.

    Raises
    ------
    ValueError
        If no sample is finite.
    """
    t_all = np.asarray(t)
    y, t, weights, valid = _finite_samples(trace, t_all, weights)
    has_jac = "return_jac" in inspect.signature(model).parameters

    def fit(x, sigma=None):
        loss = _loss(model, y, t, M, sigma, has_jac, weights)
        return minimize(
            loss,
            x,
            bounds=bounds,
            method=optimizer,
            jac=has_jac,
            options=optimizer_options,
        )

    def residual_scale(x):
        """Return the MAD of the residuals, or their std if that is zero."""
        resid = y - model(x, t)
        return scale.mad(resid, center=0) or float(np.std(resid))

    res = fit(np.asarray(x0, dtype=float))
    x = res.x
    schedule = []
    if M is not None and fixed_sigma is not None:
        # from the residual scale down to the target, never starting below it
        start = max(fixed_sigma, residual_scale(x))
        schedule = (
            [fixed_sigma]
            if sigma_anneal_steps <= 1
            else np.geomspace(start, fixed_sigma, sigma_anneal_steps)
        )
    for i in range(max(maxiter, len(schedule), 1) if M is not None else 0):
        if fixed_sigma is None:
            sigma = residual_scale(x)
            if sigma == 0:  # an exact fit: nothing to re-weight
                break
        else:
            sigma = float(schedule[i]) if i < len(schedule) else fixed_sigma
        res = fit(x, sigma)
        step = np.linalg.norm(res.x - x) / (np.linalg.norm(x) + 1e-12)
        x = res.x
        at_target = fixed_sigma is None or sigma <= fixed_sigma * (1 + 1e-9)
        if at_target and step < tol:
            break

    fitted = np.array(model(x, t_all), dtype=float)
    fitted[~np.isfinite(t_all)] = np.nan
    if M is not None:
        res.sigma = float(sigma)
        resid = (y - fitted[valid]) / (res.sigma or 1.0)  # 0 for an exact fit
        res.weights = np.asarray(M.weights(resid))
    return fitted, res


def _noise_std_1d(x, method, filter_length, skipna):
    """Return the noise std of one 1-D signal."""
    finite = np.isfinite(x)
    if not (skipna or finite.all()):
        return np.nan
    x = x[finite]
    if x.size < 2:
        return np.nan
    if method == "diff":
        return scale.mad(np.diff(x), center=np.median) / np.sqrt(2)
    noise = x - median_filter(x, size=filter_length, mode="reflect")
    # drop positive outlier peaks first, then peaks of either sign
    noise = noise[noise <= 1.5 * np.abs(noise.min())]
    noise = noise[np.abs(noise) < 2.5 * scale.mad(noise, center=np.median)]
    return scale.mad(noise, center=np.median) if noise.size else np.nan


def noise_std(
    x: np.ndarray,
    method: str = "median_filter",
    filter_length: int = 31,
    axis: int = -1,
    skipna: bool = False,
) -> float | np.ndarray:
    """Estimate the noise standard deviation of one or more signals.

    Both methods are robust to sparse transients and assume white noise.

    Parameters
    ----------
    x : np.ndarray
        The signal(s), e.g. ``(n_samples, n_fibers)`` with ``axis=0``.
    method : {"median_filter", "diff"}, default: "median_filter"
        ``"median_filter"``: robust std of the residual after a rolling
        median, with outliers removed in two passes. ``"diff"``: robust std
        of the first difference, which drops slow changes, divided by
        sqrt(2).
    filter_length : int, default: 31
        Length of the rolling median (``"median_filter"``).
    axis : int, default: -1
        Axis along which the noise is computed.
    skipna : bool, default: False
        Leave NaN samples out, closing the gaps; scattered NaNs raise the
        estimate by a few percent. Otherwise a signal with a NaN gives NaN.

    Returns
    -------
    float or np.ndarray
        The noise standard deviation of each signal, ``x`` without ``axis``;
        for a constant signal NaN (``"median_filter"``) or 0 (``"diff"``).

    Raises
    ------
    ValueError
        If ``method`` is unknown.
    """
    if method not in ("median_filter", "diff"):
        raise ValueError(
            f"unknown noise method {method!r}: 'median_filter' or 'diff'"
        )
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        return _noise_std_1d(x, method, filter_length, skipna)
    return np.apply_along_axis(
        _noise_std_1d, axis, x, method, filter_length, skipna
    )
