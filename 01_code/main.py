"""End-to-end Kalman pairs study.

Run from the repository root::

    python 01_code/main.py

The pipeline downloads adjusted closes, runs in-sample cointegration, filters
the hedge causally through the full window, backtests the lagged signal, and
writes tables and figures under ``02_output``.
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

from core import StrategyFit, configure_logging, fit_strategy
from core.cointegration import run_cointegration_analysis
from core.data_loader import load_config, prepare_price_dataset, repo_root
from core.metrics import build_performance_table

LOGGER = logging.getLogger("pairs")


def main() -> None:
    """Run data, validation, filtering, backtest, tables, and figures."""
    configure_logging()
    config = load_config()
    dataset = prepare_price_dataset(config)
    LOGGER.info(
        "Prices %s to %s (%d bars). In-sample %d, out-of-sample %d.",
        dataset.prices.index.min().date(),
        dataset.prices.index.max().date(),
        len(dataset.prices),
        len(dataset.in_sample_prices),
        len(dataset.out_of_sample_prices),
    )
    report = run_cointegration_analysis(
        dataset.in_sample_log_prices[config.y_ticker].to_numpy(dtype=np.float64),
        dataset.in_sample_log_prices[config.x_ticker].to_numpy(dtype=np.float64),
        y_name=config.y_ticker,
        x_name=config.x_ticker,
        adf_regression=config.adf_regression,
        adf_autolag=config.adf_autolag,
        johansen_det_order=config.johansen_det_order,
        johansen_k_ar_diff=config.johansen_k_ar_diff,
        significance=config.significance,
    )
    fit = fit_strategy(dataset, config)
    active = np.abs(fit.backtest.weight_y) + np.abs(fit.backtest.weight_x) > 0.0
    performance = build_performance_table(
        dates=fit.backtest.dates,
        gross_returns=fit.backtest.gross_returns,
        net_returns=fit.backtest.net_returns,
        turnover=fit.backtest.turnover,
        active=active,
        windows={
            "in_sample": (config.in_sample_start, config.in_sample_end),
            "out_of_sample": (config.out_of_sample_start, config.out_of_sample_end),
        },
        periods_per_year=config.periods_per_year,
        risk_free_rate_annual=config.risk_free_rate_annual,
    )

    tables = repo_root() / "02_output" / "tables"
    figures = repo_root() / "02_output" / "figures"
    exporter = _load_script("01_run_cointegration.py")
    plotter = _load_script("02_generate_plots.py")
    exporter.export_parameter_table(config, tables)
    exporter.export_cointegration_tables(report, tables)
    exporter.export_performance_table(performance, tables)
    _write_daily(dataset.prices, dataset.log_prices, fit, tables / "backtest_daily.csv")
    plotter.export_figures(
        dates=fit.backtest.dates,
        beta=fit.kalman.beta,
        zscore=fit.kalman.zscore,
        gross_returns=fit.backtest.gross_returns,
        net_returns=fit.backtest.net_returns,
        entry_z=config.entry_z,
        exit_z=config.exit_z,
        stop_loss_z=config.stop_loss_z,
        out_of_sample_start=config.out_of_sample_start,
        y_ticker=config.y_ticker,
        x_ticker=config.x_ticker,
        output_dir=figures,
    )
    for _, row in performance.iterrows():
        LOGGER.info(
            "%s %s  ann=%.4f  sharpe=%.3f  maxDD=%.4f  turnover=%.4f",
            row["sample"],
            row["book"],
            row["annualized_return"],
            row["sharpe"],
            row["max_drawdown"],
            row["avg_daily_turnover"],
        )
    LOGGER.info("Tables: %s", tables)
    LOGGER.info("Figures: %s", figures)


def _write_daily(
    prices: pd.DataFrame,
    log_prices: pd.DataFrame,
    fit: StrategyFit,
    path: Path,
) -> None:
    """Persist the causal state and the lagged book for audit."""
    y_name = prices.columns[0]
    x_name = prices.columns[1]
    frame = pd.DataFrame(
        {
            "date": pd.DatetimeIndex(fit.backtest.dates).strftime("%Y-%m-%d"),
            "price_y": prices[y_name].to_numpy(dtype=float),
            "price_x": prices[x_name].to_numpy(dtype=float),
            "log_y": log_prices[y_name].to_numpy(dtype=float),
            "log_x": log_prices[x_name].to_numpy(dtype=float),
            "alpha": fit.kalman.alpha,
            "beta": fit.kalman.beta,
            "forecast_error": fit.kalman.forecast_error,
            "innovation_variance": fit.kalman.innovation_variance,
            "zscore": fit.kalman.zscore,
            "signal": fit.signals,
            "weight_y": fit.backtest.weight_y,
            "weight_x": fit.backtest.weight_x,
            "gross_return": fit.backtest.gross_returns,
            "net_return": fit.backtest.net_returns,
            "turnover": fit.backtest.turnover,
            "trading_cost": fit.backtest.trading_cost,
            "borrow_cost": fit.backtest.borrow_cost,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8")


def _load_script(filename: str) -> ModuleType:
    """Load a numbered script by path. The file name is not a valid identifier."""
    path = Path(__file__).resolve().parent / "scripts" / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    main()
