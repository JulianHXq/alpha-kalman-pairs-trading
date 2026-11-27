"""Causal Kalman pairs strategy.

Importing submodules does not download data. :func:`fit_strategy` is the
single place that turns a price panel and a config into a backtest, so the
orchestrator and the plot script cannot drift apart.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from core.backtester import BacktestResult, run_backtest
from core.data_loader import PriceDataset, ProjectConfig
from core.kalman_filter import KalmanResult, kalman_filter
from core.signal_generator import generate_signals


@dataclass(frozen=True)
class StrategyFit:
    """Kalman path, close-of-bar signals, and the lagged backtest."""

    kalman: KalmanResult
    signals: np.ndarray
    backtest: BacktestResult


def configure_logging() -> None:
    """Send a single timestamped stream to stderr if nothing else is configured."""
    root = logging.getLogger()
    if root.handlers:
        return
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    logging.getLogger("matplotlib").setLevel(logging.ERROR)


def fit_strategy(dataset: PriceDataset, config: ProjectConfig) -> StrategyFit:
    """Filter the full sample, build signals, and backtest with a one-bar lag.

    Cointegration is intentionally not called here. The hedge at each date
    depends only on prices up to that date. The backtest then trades the
    signal from the previous close.

    Parameters
    ----------
    dataset : PriceDataset
        Aligned adjusted closes and log prices.
    config : ProjectConfig
        Kalman, signal, and cost parameters.

    Returns
    -------
    StrategyFit
        Filtered state, signals, and gross versus net returns.
    """
    y_name = config.y_ticker
    x_name = config.x_ticker
    kalman = kalman_filter(
        dataset.log_prices[y_name].to_numpy(dtype=np.float64),
        dataset.log_prices[x_name].to_numpy(dtype=np.float64),
        delta=config.delta,
        obs_noise_var=config.obs_noise_var,
        initial_state_covariance=config.initial_state_covariance,
        initial_alpha=config.initial_alpha,
        initial_beta=config.initial_beta,
    )
    signals = generate_signals(
        kalman.zscore,
        entry_z=config.entry_z,
        exit_z=config.exit_z,
        stop_loss_z=config.stop_loss_z,
    )
    backtest = run_backtest(
        prices_y=dataset.prices[y_name].to_numpy(dtype=np.float64),
        prices_x=dataset.prices[x_name].to_numpy(dtype=np.float64),
        beta=kalman.beta,
        signals=signals,
        commission_bps=config.commission_bps,
        slippage_bps=config.slippage_bps,
        short_borrow_annual_bps=config.short_borrow_annual_bps,
        periods_per_year=config.periods_per_year,
        dates=dataset.prices.index,
    )
    return StrategyFit(kalman=kalman, signals=signals, backtest=backtest)


__all__ = [
    "StrategyFit",
    "configure_logging",
    "fit_strategy",
]
