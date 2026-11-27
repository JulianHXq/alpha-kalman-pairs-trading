"""Kalman algebra, parameter recovery, and the no-look-ahead contract.

The one-step check locks the state-noise formula ``Q = delta / (1 - delta) I``.
A wrong scale ``Q = delta I`` moves the first filtered beta from 0.4 to 0.375.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.backtester import run_backtest  # noqa: E402
from core.kalman_filter import kalman_filter  # noqa: E402
from core.signal_generator import generate_signals  # noqa: E402


def test_kalman_two_steps_match_closed_form() -> None:
    """Hand-computed predict-update for a two-observation measurement."""
    result = kalman_filter(
        log_y=np.array([1.0, 1.0]),
        log_x=np.array([1.0, 1.0]),
        delta=0.5,
        obs_noise_var=1.0,
        initial_state_covariance=1.0,
        initial_alpha=0.0,
        initial_beta=0.0,
    )
    np.testing.assert_allclose(result.forecast_error, [1.0, 0.2], atol=1e-12)
    np.testing.assert_allclose(result.innovation_variance, [5.0, 3.8], atol=1e-12)
    np.testing.assert_allclose(result.alpha, [0.4, 0.4 + 0.28 / 3.8], atol=1e-12)
    np.testing.assert_allclose(result.beta, [0.4, 0.4 + 0.28 / 3.8], atol=1e-12)
    np.testing.assert_allclose(
        result.zscore,
        result.forecast_error / np.sqrt(result.innovation_variance),
        atol=1e-12,
    )


def test_kalman_recovers_true_parameters_on_cointegrated_series() -> None:
    """A near-constant state recovers the cointegrating intercept and slope.

    The data-generating process is ``y = alpha + beta x + e`` with ``x`` a
    random walk and ``e`` white noise. That is cointegration with an I(0)
    equilibrium error, and it matches the filter measurement when ``V_e``
    equals the residual variance.
    """
    alpha = 0.35
    beta = -0.80
    n_obs = 2500
    sigma_e = 0.02
    y, x = _cointegrated_sample(
        n_obs=n_obs,
        alpha=alpha,
        beta=beta,
        sigma_x=1.0,
        sigma_e=sigma_e,
        phi=0.0,
        seed=11,
    )
    result = kalman_filter(
        y,
        x,
        delta=1e-6,
        obs_noise_var=sigma_e**2,
        initial_state_covariance=1e3,
        initial_alpha=0.0,
        initial_beta=0.0,
    )
    tail = slice(-400, None)
    mae_alpha = float(np.mean(np.abs(result.alpha[tail] - alpha)))
    mae_beta = float(np.mean(np.abs(result.beta[tail] - beta)))
    assert mae_alpha < 0.05, f"alpha MAE {mae_alpha:.4f}, last {result.alpha[-1]:.4f}"
    assert mae_beta < 0.05, f"beta MAE {mae_beta:.4f}, last {result.beta[-1]:.4f}"


def test_future_prices_do_not_change_current_state_or_signal() -> None:
    """Mutating prices after t leaves the filter and the signal at t unchanged."""
    y, x = _cointegrated_sample(
        n_obs=600,
        alpha=0.1,
        beta=1.25,
        sigma_x=0.5,
        sigma_e=0.05,
        phi=0.5,
        seed=3,
    )
    kwargs = dict(
        delta=1e-4,
        obs_noise_var=1e-3,
        initial_state_covariance=1.0,
        initial_alpha=0.0,
        initial_beta=0.0,
    )
    original = kalman_filter(y, x, **kwargs)
    original_signal = generate_signals(original.zscore, entry_z=2.0, exit_z=0.5, stop_loss_z=3.5)

    t = 250
    y_future = y.copy()
    x_future = x.copy()
    y_future[t + 1 :] += 40.0
    x_future[t + 1 :] = x_future[t + 1 :] * 1.7 + 25.0
    mutated = kalman_filter(y_future, x_future, **kwargs)
    mutated_signal = generate_signals(mutated.zscore, entry_z=2.0, exit_z=0.5, stop_loss_z=3.5)

    np.testing.assert_allclose(original.alpha[: t + 1], mutated.alpha[: t + 1])
    np.testing.assert_allclose(original.beta[: t + 1], mutated.beta[: t + 1])
    np.testing.assert_allclose(
        original.forecast_error[: t + 1],
        mutated.forecast_error[: t + 1],
    )
    np.testing.assert_allclose(original.zscore[: t + 1], mutated.zscore[: t + 1])
    np.testing.assert_array_equal(original_signal[: t + 1], mutated_signal[: t + 1])
    assert not np.allclose(original.beta[t + 1 :], mutated.beta[t + 1 :])


def test_positions_and_pnl_ignore_future_signals() -> None:
    """The book that earns the return at t was chosen at t-1."""
    n_obs = 50
    prices_y = np.linspace(100.0, 110.0, n_obs)
    prices_x = np.linspace(40.0, 46.0, n_obs)
    beta = np.linspace(0.8, 1.1, n_obs)
    signals = np.zeros(n_obs)
    signals[10:30] = 1.0
    dates = np.arange(
        np.datetime64("2020-01-01"),
        np.datetime64("2020-01-01") + np.timedelta64(n_obs, "D"),
    )
    base = run_backtest(
        prices_y,
        prices_x,
        beta,
        signals,
        commission_bps=2.0,
        slippage_bps=3.0,
        short_borrow_annual_bps=50.0,
        periods_per_year=252,
        dates=dates,
    )
    t = 20
    leaked = signals.copy()
    leaked[t + 1 :] = -1.0
    contaminated = run_backtest(
        prices_y,
        prices_x,
        beta,
        leaked,
        commission_bps=2.0,
        slippage_bps=3.0,
        short_borrow_annual_bps=50.0,
        periods_per_year=252,
        dates=dates,
    )
    # weight[k] depends on signal[k - 1], so edits from t+1 onward first
    # show up in the weight dated t+2.
    np.testing.assert_allclose(base.weight_y[: t + 2], contaminated.weight_y[: t + 2])
    np.testing.assert_allclose(base.weight_x[: t + 2], contaminated.weight_x[: t + 2])
    np.testing.assert_allclose(base.net_returns[: t + 2], contaminated.net_returns[: t + 2])
    assert not np.allclose(base.weight_y[t + 2 :], contaminated.weight_y[t + 2 :])
    np.testing.assert_allclose(base.weight_y[0], 0.0)
    np.testing.assert_array_equal(np.sign(base.weight_y[1:]), np.sign(signals[:-1]))


def test_hysteresis_holds_and_stop_blocks_reentry() -> None:
    """Exit only inside the inner band. A stop stays flat until the band resets."""
    held = np.zeros(6)
    held[1] = 2.5
    held[2] = 1.2
    held[3] = 0.6
    held[4] = 0.4
    position = generate_signals(held, entry_z=2.0, exit_z=0.5, stop_loss_z=3.5)
    np.testing.assert_array_equal(position, [0.0, -1.0, -1.0, -1.0, 0.0, 0.0])

    stopped = np.zeros(10)
    stopped[3] = -2.5
    stopped[4] = -2.2
    stopped[5] = -4.0
    stopped[6] = -3.8
    stopped[7] = -2.4
    stopped[8] = 0.1
    stopped[9] = -2.5
    position = generate_signals(stopped, entry_z=2.0, exit_z=0.5, stop_loss_z=3.5)
    np.testing.assert_array_equal(
        position,
        [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    )


def test_net_returns_are_strictly_below_gross_when_turnover_is_positive() -> None:
    """Commission, slippage, and borrow are a one-way debit."""
    n_obs = 40
    prices_y = np.full(n_obs, 100.0)
    prices_x = np.full(n_obs, 50.0)
    prices_y[10:] = 101.0
    prices_x[10:] = 50.5
    zscore = np.zeros(n_obs)
    zscore[5:15] = 2.5
    signals = generate_signals(zscore, entry_z=2.0, exit_z=0.5, stop_loss_z=3.5)
    dates = np.arange(
        np.datetime64("2021-01-01"),
        np.datetime64("2021-01-01") + np.timedelta64(n_obs, "D"),
    )
    result = run_backtest(
        prices_y,
        prices_x,
        beta=np.ones(n_obs),
        signals=signals,
        commission_bps=2.0,
        slippage_bps=3.0,
        short_borrow_annual_bps=50.0,
        periods_per_year=252,
        dates=dates,
    )
    traded = result.turnover > 0.0
    assert np.any(traded)
    assert np.all(result.net_returns[traded] < result.gross_returns[traded])
    held = (np.abs(result.weight_y) + np.abs(result.weight_x) > 0.0) & (result.turnover == 0.0)
    assert np.any(held)
    assert np.all(result.net_returns[held] < result.gross_returns[held])
    flat = (np.abs(result.weight_y) + np.abs(result.weight_x) == 0.0) & (result.turnover == 0.0)
    assert np.any(flat)
    np.testing.assert_allclose(result.net_returns[flat], result.gross_returns[flat])


def _cointegrated_sample(
    n_obs: int,
    alpha: float,
    beta: float,
    sigma_x: float,
    sigma_e: float,
    phi: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Random-walk regressor plus a stationary equilibrium error."""
    rng = np.random.default_rng(seed)
    x = np.empty(n_obs, dtype=np.float64)
    error = np.empty(n_obs, dtype=np.float64)
    x[0] = rng.normal()
    error[0] = rng.normal(scale=sigma_e)
    for t in range(1, n_obs):
        x[t] = x[t - 1] + rng.normal(scale=sigma_x)
        error[t] = phi * error[t - 1] + rng.normal(scale=sigma_e)
    y = alpha + beta * x + error
    return y, x
