"""Causal two-state Kalman hedge for a cointegrated pair.

The state is the intercept and hedge ratio of the log-price measurement

    y_t = alpha_t + beta_t x_t + epsilon_t.

Both coefficients follow a random walk. The filter is strictly forward:
the filtered state at date t is a function of observations 0, ..., t only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class KalmanResult:
    """Filtered hedge path and the one-step-ahead innovation.

    Attributes
    ----------
    alpha, beta : np.ndarray
        Filtered state ``theta_{t|t}`` after observing date ``t``. Shape ``(n,)``.
    forecast_error : np.ndarray
        One-step-ahead error ``e_t = y_t - H_t theta_{t|t-1}``. Shape ``(n,)``.
    innovation_variance : np.ndarray
        Innovation variance ``Q_t``. Shape ``(n,)``. This is not the state-noise
        covariance, which is the constant matrix ``Q``.
    zscore : np.ndarray
        Standardized innovation ``z_t = e_t / sqrt(Q_t)``. Shape ``(n,)``.
    """

    alpha: np.ndarray
    beta: np.ndarray
    forecast_error: np.ndarray
    innovation_variance: np.ndarray
    zscore: np.ndarray


def kalman_filter(
    log_y: np.ndarray,
    log_x: np.ndarray,
    delta: float,
    obs_noise_var: float,
    initial_state_covariance: float,
    initial_alpha: float,
    initial_beta: float,
) -> KalmanResult:
    """Run the random-walk Kalman hedge.

    State transition and measurement, with ``theta_t = (alpha_t, beta_t)``:

    .. math::

        theta_t = theta_{t-1} + omega_t,
        \\quad omega_t \\sim N(0, Q),
        \\quad Q = \\frac{\\delta}{1-\\delta} I_2

        y_t = H_t theta_t + \\varepsilon_t,
        \\quad H_t = (1, x_t),
        \\quad \\varepsilon_t \\sim N(0, V_e)

    The returned error is the prediction error formed with ``theta_{t|t-1}``
    before ``y_t`` updates the state. ``z_t`` is therefore known at the close
    of bar ``t`` and is not a function of any later price.

    Parameters
    ----------
    log_y, log_x : np.ndarray
        Aligned log prices. Shape ``(n,)``.
    delta : float
        State-noise parameter in ``[0, 1)``. ``Q = delta / (1 - delta) * I_2``.
    obs_noise_var : float
        Observation variance ``V_e``. Must be positive.
    initial_state_covariance : float
        Scale of ``P_0 = scale * I_2``. Must be positive.
    initial_alpha, initial_beta : float
        Prior mean ``theta_{0|-1}`` used before the first observation.

    Returns
    -------
    KalmanResult
        Filtered states, forecast errors, innovation variances, and z-scores.
    """
    y = _as_float_vector("log_y", log_y)
    x = _as_float_vector("log_x", log_x)
    if y.shape[0] != x.shape[0]:
        raise ValueError("log_y and log_x must have the same length.")
    if y.shape[0] == 0:
        raise ValueError("log_y and log_x are empty.")
    if not np.isfinite(delta) or delta < 0.0 or delta >= 1.0:
        raise ValueError("delta must lie in [0, 1).")
    if not np.isfinite(obs_noise_var) or obs_noise_var <= 0.0:
        raise ValueError("obs_noise_var must be positive and finite.")
    if (
        not np.isfinite(initial_state_covariance)
        or initial_state_covariance <= 0.0
    ):
        raise ValueError("initial_state_covariance must be positive and finite.")
    if not np.isfinite(initial_alpha) or not np.isfinite(initial_beta):
        raise ValueError("Initial alpha and beta must be finite.")

    n_obs = y.shape[0]
    state_cov_scale = delta / (1.0 - delta)
    state_cov = state_cov_scale * np.eye(2, dtype=np.float64)
    identity = np.eye(2, dtype=np.float64)

    alpha = np.empty(n_obs, dtype=np.float64)
    beta = np.empty(n_obs, dtype=np.float64)
    forecast_error = np.empty(n_obs, dtype=np.float64)
    innovation_variance = np.empty(n_obs, dtype=np.float64)
    zscore = np.empty(n_obs, dtype=np.float64)

    theta = np.array([initial_alpha, initial_beta], dtype=np.float64)
    covariance = identity * float(initial_state_covariance)

    for t in range(n_obs):
        theta_pred = theta
        cov_pred = covariance + state_cov
        design = np.array([1.0, x[t]], dtype=np.float64)
        error = float(y[t] - design @ theta_pred)
        variance = float(design @ cov_pred @ design + obs_noise_var)
        if variance <= 0.0 or not np.isfinite(variance):
            raise RuntimeError(f"Non-positive innovation variance at index {t}.")
        gain = (cov_pred @ design) / variance
        theta = theta_pred + gain * error
        eye_minus_kh = identity - np.outer(gain, design)
        covariance = (
            eye_minus_kh @ cov_pred @ eye_minus_kh.T
            + obs_noise_var * np.outer(gain, gain)
        )
        covariance = 0.5 * (covariance + covariance.T)

        alpha[t] = theta[0]
        beta[t] = theta[1]
        forecast_error[t] = error
        innovation_variance[t] = variance
        zscore[t] = error / np.sqrt(variance)

    return KalmanResult(
        alpha=alpha,
        beta=beta,
        forecast_error=forecast_error,
        innovation_variance=innovation_variance,
        zscore=zscore,
    )


def _as_float_vector(name: str, values: np.ndarray) -> np.ndarray:
    """Return a finite one-dimensional float64 copy."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    if np.any(~np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values.")
    return array
