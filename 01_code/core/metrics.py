"""Performance statistics for the lagged pair book.

Annualized return is the compounded growth rate. Sharpe and Sortino use the
arithmetic mean, which is the convention that matches a volatility computed
from daily simple returns. The risk-free rate is an input, not a silent zero.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def compute_metrics(
    returns: np.ndarray,
    turnover: np.ndarray,
    active: np.ndarray,
    periods_per_year: int,
    risk_free_rate_annual: float,
) -> dict[str, float]:
    """Summarize one return stream.

    Definitions, with ``N`` equal to ``periods_per_year`` and ``T`` the
    number of bars:

    * annualized return: ``(prod_t (1 + r_t)) ** (N / T) - 1``
    * annualized volatility: ``std(r, ddof=1) * sqrt(N)``
    * Sharpe: ``(mean(r) - r_f / N) / std(r, ddof=1) * sqrt(N)``
    * Sortino: same excess mean, scaled by ``sqrt(N)``, divided by
      ``sqrt(mean(min(r, 0)^2))``
    * max drawdown: minimum of equity over its running peak, minus one
    * Calmar: annualized return / ``|max drawdown|``
    * profit factor: sum of positive daily returns over the absolute sum of
      negative daily returns
    * win rate: fraction of in-market bars with a strictly positive return
    * average daily turnover: mean of the supplied turnover series

    Parameters
    ----------
    returns : np.ndarray
        Simple daily returns. Shape ``(T,)``.
    turnover : np.ndarray
        Daily L1 turnover. Shape ``(T,)``.
    active : np.ndarray
        Boolean mask of bars with a non-zero position. Shape ``(T,)``.
    periods_per_year : int
        Annualization count, typically 252.
    risk_free_rate_annual : float
        Annual risk-free rate in decimal form. Subtracted as ``rf / N``
        inside Sharpe and Sortino.

    Returns
    -------
    dict[str, float]
        The nine performance statistics plus ``n_obs`` and ``n_active``.
    """
    series = np.asarray(returns, dtype=np.float64)
    traded = np.asarray(turnover, dtype=np.float64)
    in_market = np.asarray(active, dtype=bool)
    if series.ndim != 1 or traded.ndim != 1 or in_market.ndim != 1:
        raise ValueError("returns, turnover, and active must be one-dimensional.")
    if not (series.shape[0] == traded.shape[0] == in_market.shape[0]):
        raise ValueError("returns, turnover, and active must share one length.")
    if series.shape[0] == 0:
        raise ValueError("returns is empty.")
    if np.any(~np.isfinite(series)) or np.any(~np.isfinite(traded)):
        raise ValueError("returns and turnover must be finite.")
    if periods_per_year < 1:
        raise ValueError("periods_per_year must be a positive integer.")
    if not np.isfinite(risk_free_rate_annual):
        raise ValueError("risk_free_rate_annual must be finite.")

    n_obs = int(series.shape[0])
    wealth = np.cumprod(1.0 + series)
    if np.any(wealth <= 0.0):
        annualized_return = -1.0
        max_drawdown = -1.0
    else:
        annualized_return = float(wealth[-1] ** (periods_per_year / n_obs) - 1.0)
        peak = np.maximum.accumulate(wealth)
        max_drawdown = float(np.min(wealth / peak - 1.0))

    daily_excess = float(np.mean(series) - risk_free_rate_annual / periods_per_year)
    if n_obs < 2:
        volatility = float("nan")
        sharpe = float("nan")
    else:
        daily_std = float(np.std(series, ddof=1))
        volatility = daily_std * float(np.sqrt(periods_per_year))
        if daily_std == 0.0:
            sharpe = float("inf") if daily_excess > 0.0 else float("nan")
        else:
            sharpe = float((daily_excess * periods_per_year) / volatility)

    downside = np.minimum(series, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside**2)) * np.sqrt(periods_per_year))
    if downside_dev == 0.0:
        sortino = float("inf") if daily_excess > 0.0 else float("nan")
    else:
        sortino = float((daily_excess * periods_per_year) / downside_dev)

    if max_drawdown == 0.0:
        calmar = float("inf") if annualized_return > 0.0 else float("nan")
    else:
        calmar = float(annualized_return / abs(max_drawdown))

    gains = float(np.sum(series[series > 0.0]))
    losses = float(-np.sum(series[series < 0.0]))
    if losses == 0.0:
        profit_factor = float("inf") if gains > 0.0 else float("nan")
    else:
        profit_factor = gains / losses

    n_active = int(np.sum(in_market))
    if n_active == 0:
        win_rate = float("nan")
    else:
        win_rate = float(np.mean(series[in_market] > 0.0))

    return {
        "annualized_return": annualized_return,
        "annualized_volatility": volatility,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_drawdown": max_drawdown,
        "profit_factor": profit_factor,
        "win_rate": win_rate,
        "avg_daily_turnover": float(np.mean(traded)),
        "n_obs": float(n_obs),
        "n_active": float(n_active),
    }


def build_performance_table(
    dates: pd.DatetimeIndex,
    gross_returns: np.ndarray,
    net_returns: np.ndarray,
    turnover: np.ndarray,
    active: np.ndarray,
    windows: dict[str, tuple[str, str]],
    periods_per_year: int,
    risk_free_rate_annual: float,
) -> pd.DataFrame:
    """Stack gross and net metrics for each named date window.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        Bar dates.
    gross_returns, net_returns, turnover, active : np.ndarray
        Full-sample backtest arrays, sliced per window.
    windows : dict[str, tuple[str, str]]
        Inclusive ``(start, end)`` calendar bounds keyed by sample name.
    periods_per_year : int
        Passed through to :func:`compute_metrics`.
    risk_free_rate_annual : float
        Passed through to :func:`compute_metrics`.

    Returns
    -------
    pd.DataFrame
        One row per sample and book (``gross`` or ``net``).
    """
    index = pd.DatetimeIndex(dates)
    rows: list[dict[str, float | str]] = []
    gross = ("gross", np.asarray(gross_returns, dtype=np.float64))
    net = ("net", np.asarray(net_returns, dtype=np.float64))
    books = (gross, net)
    for sample_name, (start, end) in windows.items():
        mask = (index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))
        if not np.any(mask):
            raise ValueError(f"Sample '{sample_name}' contains no bars.")
        for book_name, stream in books:
            stats = compute_metrics(
                stream[mask],
                np.asarray(turnover, dtype=np.float64)[mask],
                np.asarray(active, dtype=bool)[mask],
                periods_per_year,
                risk_free_rate_annual,
            )
            row: dict[str, float | str] = {"sample": sample_name, "book": book_name}
            row.update(stats)
            rows.append(row)
    return pd.DataFrame(rows)


def write_csv_and_tex(
    frame: pd.DataFrame,
    tex: str,
    output_dir: Path,
    stem: str,
) -> None:
    """Write a numeric CSV and a booktabs tabular fragment.

    Parameters
    ----------
    frame : pd.DataFrame
        Values stored in the CSV. Not pre-formatted for LaTeX.
    tex : str
        Complete ``tabular`` environment using ``booktabs`` rules.
    output_dir : Path
        Destination directory. Created if needed.
    stem : str
        File stem. Writes ``stem.csv`` and ``stem.tex``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / f"{stem}.csv", index=False, encoding="utf-8")
    (output_dir / f"{stem}.tex").write_text(tex, encoding="utf-8")
