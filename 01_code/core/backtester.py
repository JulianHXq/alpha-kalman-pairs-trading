"""Vectorized beta-neutral backtest with next-bar execution.

The weight that earns the simple return ending at date ``t`` is built from
the signal and the filtered hedge known at date ``t-1``. Costs are charged
on that same execution bar.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestResult:
    """Daily weights, turnover, and gross versus net simple returns.

    Attributes
    ----------
    dates : pd.DatetimeIndex
        Bar dates, aligned with every array. Shape ``(n,)``.
    weight_y, weight_x : np.ndarray
        Portfolio weights in force during the bar. Gross exposure is
        ``|s|`` and the hedge satisfies ``weight_x / weight_y = -beta``
        whenever the book is open and ``weight_y != 0``.
    gross_returns, net_returns : np.ndarray
        Simple portfolio returns before and after costs.
    turnover : np.ndarray
        One-day L1 weight change, ``|dw_y| + |dw_x|``.
    trading_cost, borrow_cost : np.ndarray
        Commission plus slippage, and the daily short-borrow debit.
    """

    dates: pd.DatetimeIndex
    weight_y: np.ndarray
    weight_x: np.ndarray
    gross_returns: np.ndarray
    net_returns: np.ndarray
    turnover: np.ndarray
    trading_cost: np.ndarray
    borrow_cost: np.ndarray


def run_backtest(
    prices_y: np.ndarray,
    prices_x: np.ndarray,
    beta: np.ndarray,
    signals: np.ndarray,
    commission_bps: float,
    slippage_bps: float,
    short_borrow_annual_bps: float,
    periods_per_year: int,
    dates: pd.DatetimeIndex,
) -> BacktestResult:
    """Backtest a unit-gross, beta-neutral pair with lagged execution.

    On bar ``t >= 1`` the book uses ``s_{t-1}`` and ``beta_{t-1}``:

    .. math::

        w^y_t = \\frac{s_{t-1}}{1+|\\beta_{t-1}|}, \\qquad
        w^x_t = \\frac{-s_{t-1}\\beta_{t-1}}{1+|\\beta_{t-1}|}.

    Absolute weights sum to ``|s_{t-1}|``, so a unit of capital is split
    between the two legs in the cointegrating ratio. Bar 0 is flat because
    no lagged signal exists yet.

    Trading cost is ``turnover * (commission_bps + slippage_bps) / 10000``.
    Short borrow accrues each day on the negative weights at
    ``short_borrow_annual_bps / 10000 / periods_per_year``.

    Parameters
    ----------
    prices_y, prices_x : np.ndarray
        Adjusted price levels, not log prices. Shape ``(n,)``.
    beta, signals : np.ndarray
        Filtered hedge and close-of-bar signal. Shape ``(n,)``.
    commission_bps, slippage_bps, short_borrow_annual_bps : float
        Non-negative cost inputs. Basis points, not decimals.
    periods_per_year : int
        Day-count used to turn the annual borrow into a daily debit.
    dates : pd.DatetimeIndex
        Bar dates. Length ``n``.

    Returns
    -------
    BacktestResult
        Lagged weights and gross versus net returns.
    """
    level_y = _as_float_vector("prices_y", prices_y)
    level_x = _as_float_vector("prices_x", prices_x)
    hedge = _as_float_vector("beta", beta)
    position = _as_float_vector("signals", signals)
    n_obs = level_y.shape[0]
    arrays = (level_x, hedge, position)
    if any(array.shape[0] != n_obs for array in arrays):
        raise ValueError("Prices, beta, and signals must share one length.")
    if np.any(level_y <= 0.0) or np.any(level_x <= 0.0):
        raise ValueError("Prices must be strictly positive.")
    _validate_costs(commission_bps, slippage_bps, short_borrow_annual_bps)
    if periods_per_year < 1:
        raise ValueError("periods_per_year must be a positive integer.")
    index = pd.DatetimeIndex(dates)
    if index.shape[0] != n_obs:
        raise ValueError("dates must have the same length as prices.")

    signal_lag = np.zeros(n_obs, dtype=np.float64)
    beta_lag = np.zeros(n_obs, dtype=np.float64)
    signal_lag[1:] = position[:-1]
    beta_lag[1:] = hedge[:-1]
    scale = 1.0 + np.abs(beta_lag)
    weight_y = signal_lag / scale
    weight_x = -signal_lag * beta_lag / scale

    simple_y = np.zeros(n_obs, dtype=np.float64)
    simple_x = np.zeros(n_obs, dtype=np.float64)
    simple_y[1:] = level_y[1:] / level_y[:-1] - 1.0
    simple_x[1:] = level_x[1:] / level_x[:-1] - 1.0
    gross = weight_y * simple_y + weight_x * simple_x

    turnover = np.zeros(n_obs, dtype=np.float64)
    turnover[1:] = np.abs(np.diff(weight_y)) + np.abs(np.diff(weight_x))
    cost_per_unit = (commission_bps + slippage_bps) / 10_000.0
    trading_cost = turnover * cost_per_unit

    short_weight = np.maximum(-weight_y, 0.0) + np.maximum(-weight_x, 0.0)
    daily_borrow = (short_borrow_annual_bps / 10_000.0) / float(periods_per_year)
    borrow_cost = short_weight * daily_borrow
    net = gross - trading_cost - borrow_cost

    return BacktestResult(
        dates=index,
        weight_y=weight_y,
        weight_x=weight_x,
        gross_returns=gross,
        net_returns=net,
        turnover=turnover,
        trading_cost=trading_cost,
        borrow_cost=borrow_cost,
    )


def _as_float_vector(name: str, values: np.ndarray) -> np.ndarray:
    """Return a finite one-dimensional float64 copy."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    if np.any(~np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values.")
    return array


def _validate_costs(
    commission_bps: float,
    slippage_bps: float,
    short_borrow_annual_bps: float,
) -> None:
    """Reject negative or non-finite trading frictions."""
    costs = {
        "commission_bps": commission_bps,
        "slippage_bps": slippage_bps,
        "short_borrow_annual_bps": short_borrow_annual_bps,
    }
    for name, value in costs.items():
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative.")
