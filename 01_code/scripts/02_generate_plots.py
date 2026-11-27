"""Publication figures for the hedge, the innovation, and cumulative wealth.

Run from the repository root::

    python 01_code/scripts/02_generate_plots.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core import fit_strategy  # noqa: E402
from core.data_loader import load_config, prepare_price_dataset, repo_root  # noqa: E402

NAVY = "#12355B"
BRICK = "#8B3A3A"
GREEN = "#2E6B4E"
GOLD = "#A86B24"
SHADE = "#D9E2EC"


def export_figures(
    dates: pd.DatetimeIndex,
    beta: np.ndarray,
    zscore: np.ndarray,
    gross_returns: np.ndarray,
    net_returns: np.ndarray,
    entry_z: float,
    exit_z: float,
    stop_loss_z: float,
    out_of_sample_start: str,
    y_ticker: str,
    x_ticker: str,
    output_dir: Path,
) -> None:
    """Write the three research figures as PDF and PNG.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        Bar dates.
    beta, zscore : np.ndarray
        Filtered hedge and standardized innovation.
    gross_returns, net_returns : np.ndarray
        Simple daily returns. Wealth is the cumulative product of ``1 + r``.
    entry_z, exit_z, stop_loss_z : float
        Horizontal guides on the innovation chart.
    out_of_sample_start : str
        First out-of-sample calendar date. The shaded region starts here.
    y_ticker, x_ticker : str
        Used in the titles.
    output_dir : Path
        ``02_output/figures``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    _apply_style()
    index = pd.DatetimeIndex(dates)
    pair = f"{y_ticker} / {x_ticker}"
    _save(
        _beta_figure(index, beta, out_of_sample_start, pair),
        output_dir / "dynamic_beta",
    )
    _save(
        _zscore_figure(
            index,
            zscore,
            entry_z,
            exit_z,
            stop_loss_z,
            out_of_sample_start,
            pair,
        ),
        output_dir / "standardized_spread",
    )
    _save(
        _pnl_figure(index, gross_returns, net_returns, out_of_sample_start, pair),
        output_dir / "cumulative_pnl",
    )


def _beta_figure(
    dates: pd.DatetimeIndex,
    beta: np.ndarray,
    out_of_sample_start: str,
    pair: str,
) -> plt.Figure:
    """Time-varying hedge ratio."""
    fig, ax = plt.subplots(figsize=(10.0, 4.6))
    _shade(ax, dates, out_of_sample_start)
    ax.plot(dates, beta, color=NAVY, lw=1.15, label=r"Filtered $\beta_t$")
    ax.set_title(f"{pair} dynamic hedge ratio")
    ax.set_ylabel(r"$\beta_t$")
    ax.set_xlabel("Date")
    _finish(ax)
    return fig


def _zscore_figure(
    dates: pd.DatetimeIndex,
    zscore: np.ndarray,
    entry_z: float,
    exit_z: float,
    stop_loss_z: float,
    out_of_sample_start: str,
    pair: str,
) -> plt.Figure:
    """Standardized innovation with entry, exit, and stop bands."""
    fig, ax = plt.subplots(figsize=(10.0, 4.6))
    _shade(ax, dates, out_of_sample_start)
    ax.plot(dates, zscore, color=NAVY, lw=0.8, label=r"$z_t$")
    ax.axhline(entry_z, color=BRICK, ls="--", lw=0.9, label=fr"Entry $\pm${entry_z:g}")
    ax.axhline(-entry_z, color=BRICK, ls="--", lw=0.9)
    ax.axhline(exit_z, color=GREEN, ls=":", lw=1.0, label=fr"Exit $\pm${exit_z:g}")
    ax.axhline(-exit_z, color=GREEN, ls=":", lw=1.0)
    ax.axhline(stop_loss_z, color=GOLD, ls="-.", lw=0.9, label=fr"Stop $\pm${stop_loss_z:g}")
    ax.axhline(-stop_loss_z, color=GOLD, ls="-.", lw=0.9)
    ax.axhline(0.0, color="#9AA0A6", lw=0.6)
    ax.set_title(f"{pair} standardized Kalman innovation")
    ax.set_ylabel(r"$z_t = e_t / \sqrt{Q_t}$")
    ax.set_xlabel("Date")
    _finish(ax, loc="upper right")
    return fig


def _pnl_figure(
    dates: pd.DatetimeIndex,
    gross_returns: np.ndarray,
    net_returns: np.ndarray,
    out_of_sample_start: str,
    pair: str,
) -> plt.Figure:
    """Growth of one dollar before and after costs."""
    fig, ax = plt.subplots(figsize=(10.0, 4.6))
    _shade(ax, dates, out_of_sample_start)
    gross_wealth = np.cumprod(1.0 + gross_returns)
    net_wealth = np.cumprod(1.0 + net_returns)
    ax.plot(dates, gross_wealth, color="#7A7A7A", lw=1.2, label="Gross")
    ax.plot(dates, net_wealth, color=NAVY, lw=1.3, label="Net of costs")
    span = float(max(gross_wealth.max(), net_wealth.max()) - min(gross_wealth.min(), net_wealth.min()))
    if span < 1e-8:
        ax.set_ylim(0.95, 1.05)
    ax.set_title(f"{pair} growth of $1")
    ax.set_ylabel("Wealth")
    ax.set_xlabel("Date")
    _finish(ax)
    return fig


def _shade(ax: plt.Axes, dates: pd.DatetimeIndex, out_of_sample_start: str) -> None:
    """Mark the out-of-sample window."""
    start = pd.Timestamp(out_of_sample_start)
    if dates.shape[0] == 0 or start > dates[-1] or start < dates[0]:
        return
    ax.axvspan(start, dates[-1], color=SHADE, alpha=0.85, zorder=0, label="Out of sample")


def _finish(ax: plt.Axes, loc: str = "best") -> None:
    """Year ticks, legend, and a tight layout."""
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.legend(frameon=False, ncol=2, loc=loc)
    ax.figure.tight_layout()


def _save(fig: plt.Figure, stem: Path) -> None:
    """Write PDF and 300 dpi PNG, then close the figure."""
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)


def _apply_style() -> None:
    """Serif, sparse spines, and editable PDF text."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    """Refit the strategy and write the three figures."""
    config = load_config()
    dataset = prepare_price_dataset(config)
    fit = fit_strategy(dataset, config)
    export_figures(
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
        output_dir=repo_root() / "02_output" / "figures",
    )


if __name__ == "__main__":
    main()
