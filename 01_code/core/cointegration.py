"""In-sample cointegration diagnostics and the static half-life.

These tests describe the estimation window only. They are not recomputed on
the out-of-sample window, and they are not inputs to the Kalman recursion.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CointegrationReport:
    """Tables produced from the in-sample log prices.

    Attributes
    ----------
    adf, engle_granger, johansen, ornstein_uhlenbeck : pd.DataFrame
        One diagnostic table each.
    static_alpha, static_beta : float
        OLS hedge ``y = alpha + beta x + e`` on the in-sample window.
    residuals : np.ndarray
        Those OLS residuals, in the same order as the in-sample rows.
    """

    adf: pd.DataFrame
    engle_granger: pd.DataFrame
    johansen: pd.DataFrame
    ornstein_uhlenbeck: pd.DataFrame
    static_alpha: float
    static_beta: float
    residuals: np.ndarray


def run_cointegration_analysis(
    log_y: np.ndarray,
    log_x: np.ndarray,
    y_name: str,
    x_name: str,
    adf_regression: str,
    adf_autolag: str,
    johansen_det_order: int,
    johansen_k_ar_diff: int,
    significance: float,
) -> CointegrationReport:
    """Run ADF, Engle-Granger, Johansen, and the discrete OU half-life.

    The half-life uses the in-sample Engle-Granger residual. The slope
    ``lambda`` comes from ``Delta e_t = a + lambda e_{t-1} + u_t``, and

    .. math::

        t_{1/2} = -\\ln(2) / \\lambda

    when ``lambda < 0``. A non-negative slope is reported as an infinite
    half-life: the static residual is not mean-reverting.

    Parameters
    ----------
    log_y, log_x : np.ndarray
        In-sample log prices. Shape ``(n,)``.
    y_name, x_name : str
        Labels used in the tables.
    adf_regression, adf_autolag : str
        Passed to ``statsmodels`` ADF. The Engle-Granger trend uses the same
        regression code; its autolag is the lowercase form.
    johansen_det_order, johansen_k_ar_diff : int
        Deterministic term and the number of lagged differences.
    significance : float
        One of ``0.10``, ``0.05``, ``0.01``. Selects the Johansen column and
        the ADF decision threshold.

    Returns
    -------
    CointegrationReport
        Diagnostic tables and the static hedge.
    """
    y = _as_float_vector("log_y", log_y)
    x = _as_float_vector("log_x", log_x)
    if y.shape[0] != x.shape[0]:
        raise ValueError("log_y and log_x must have the same length.")
    if y.shape[0] < 30:
        raise ValueError("Cointegration tests need at least 30 in-sample bars.")

    from statsmodels.tsa.stattools import adfuller, coint
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    adf_rows = [
        _adf_row(f"{y_name} log price", y, adf_regression, adf_autolag, significance, adfuller),
        _adf_row(f"{x_name} log price", x, adf_regression, adf_autolag, significance, adfuller),
        _adf_row(
            f"{y_name} log difference",
            np.diff(y),
            adf_regression,
            adf_autolag,
            significance,
            adfuller,
        ),
        _adf_row(
            f"{x_name} log difference",
            np.diff(x),
            adf_regression,
            adf_autolag,
            significance,
            adfuller,
        ),
    ]
    alpha, beta, residuals = _static_hedge(y, x)
    adf_rows.append(
        _adf_row(
            "Engle-Granger residual",
            residuals,
            adf_regression,
            adf_autolag,
            significance,
            adfuller,
        )
    )

    eg_stat, eg_pvalue, eg_crit = coint(
        y,
        x,
        trend=adf_regression,
        autolag=adf_autolag.lower(),
    )
    engle_granger = pd.DataFrame(
        [
            {
                "statistic": float(eg_stat),
                "p_value": float(eg_pvalue),
                "crit_1pct": float(eg_crit[0]),
                "crit_5pct": float(eg_crit[1]),
                "crit_10pct": float(eg_crit[2]),
                "static_alpha": alpha,
                "static_beta": beta,
                "n_obs": float(y.shape[0]),
            }
        ]
    )

    try:
        import warnings
        from numpy.exceptions import ComplexWarning

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Casting complex values to real",
                category=ComplexWarning,
            )
            johansen = coint_johansen(
                np.column_stack([y, x]),
                det_order=johansen_det_order,
                k_ar_diff=johansen_k_ar_diff,
            )
    except Exception as exc:
        raise RuntimeError("Johansen test failed on the in-sample log prices.") from exc
    johansen_table, loading_y, loading_x = _johansen_table(johansen, significance)
    half_life = _half_life_table(residuals, alpha, beta, loading_y, loading_x)

    return CointegrationReport(
        adf=pd.DataFrame(adf_rows),
        engle_granger=engle_granger,
        johansen=johansen_table,
        ornstein_uhlenbeck=half_life,
        static_alpha=alpha,
        static_beta=beta,
        residuals=residuals,
    )


def _adf_row(
    name: str,
    series: np.ndarray,
    regression: str,
    autolag: str,
    significance: float,
    adfuller,
) -> dict[str, float | str]:
    """One ADF row. ``unit_root`` follows the configured p-value threshold."""
    stat, pvalue, usedlag, nobs, crit, _icbest = adfuller(
        np.asarray(series, dtype=np.float64),
        regression=regression,
        autolag=autolag,
        result_object=False,
    )
    decision = "not rejected" if float(pvalue) > significance else "rejected"
    return {
        "series": name,
        "adf_statistic": float(stat),
        "p_value": float(pvalue),
        "used_lag": float(usedlag),
        "n_obs": float(nobs),
        "crit_1pct": float(crit["1%"]),
        "crit_5pct": float(crit["5%"]),
        "crit_10pct": float(crit["10%"]),
        "unit_root_at_significance": decision,
    }


def _static_hedge(
    log_y: np.ndarray,
    log_x: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    """OLS of ``log_y`` on a constant and ``log_x``."""
    design = np.column_stack([np.ones(log_x.shape[0]), log_x])
    coef, _residuals, _rank, _singular = np.linalg.lstsq(design, log_y, rcond=None)
    fitted = design @ coef
    residuals = log_y - fitted
    return float(coef[0]), float(coef[1]), residuals


def _johansen_table(result, significance: float) -> tuple[pd.DataFrame, float, float]:
    """Trace and maximum-eigenvalue rows, plus the leading cointegrating vector.

    The vector is normalized so the loading on ``y`` equals 1. A relation
    ``y + c x`` corresponds to an Engle-Granger slope near ``-c``.
    """
    crit_column = {0.10: 0, 0.05: 1, 0.01: 2}[significance]
    trace_stats = _as_real(result.lr1, "trace")
    max_stats = _as_real(result.lr2, "max-eigenvalue")
    eigenvalues = _as_real(result.eig, "eigenvalue")
    trace_crits = _as_real(result.cvt, "trace critical value")
    max_crits = _as_real(result.cvm, "max-eigenvalue critical value")
    rows: list[dict[str, float | str]] = []
    for rank in range(trace_stats.shape[0]):
        trace = float(trace_stats[rank])
        max_eig = float(max_stats[rank])
        trace_crit = float(trace_crits[rank, crit_column])
        max_crit = float(max_crits[rank, crit_column])
        rows.append(
            {
                "trace_null": f"r <= {rank}",
                "eigenvalue": float(eigenvalues[rank]),
                "trace_stat": trace,
                "trace_cv_90": float(trace_crits[rank, 0]),
                "trace_cv_95": float(trace_crits[rank, 1]),
                "trace_cv_99": float(trace_crits[rank, 2]),
                "trace_reject": "yes" if trace > trace_crit else "no",
                "max_eig_null": f"r = {rank}",
                "max_eig_stat": max_eig,
                "max_eig_cv_90": float(max_crits[rank, 0]),
                "max_eig_cv_95": float(max_crits[rank, 1]),
                "max_eig_cv_99": float(max_crits[rank, 2]),
                "max_eig_reject": "yes" if max_eig > max_crit else "no",
            }
        )
    loading = _as_real(np.asarray(result.evec)[:, 0], "cointegrating vector")
    if not np.isfinite(loading[0]) or abs(loading[0]) < 1e-12:
        loading_y, loading_x = float("nan"), float("nan")
    else:
        loading = loading / loading[0]
        loading_y, loading_x = float(loading[0]), float(loading[1])
    return pd.DataFrame(rows), loading_y, loading_x


def _half_life_table(
    residuals: np.ndarray,
    alpha: float,
    beta: float,
    loading_y: float,
    loading_x: float,
) -> pd.DataFrame:
    """Discrete OU regression of the static residual and its half-life."""
    lagged = residuals[:-1]
    change = np.diff(residuals)
    design = np.column_stack([np.ones(lagged.shape[0]), lagged])
    coef, _residuals, _rank, _singular = np.linalg.lstsq(design, change, rcond=None)
    fitted = design @ coef
    residual = change - fitted
    dof = change.shape[0] - design.shape[1]
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((change - change.mean()) ** 2))
    r_squared = float("nan") if ss_tot <= 0.0 else 1.0 - ss_res / ss_tot
    if dof <= 0:
        lambda_se = float("nan")
    else:
        sigma2 = ss_res / dof
        xtx_inv = np.linalg.inv(design.T @ design)
        lambda_se = float(np.sqrt(xtx_inv[1, 1] * sigma2))
    lambda_ou = float(coef[1])
    if lambda_ou >= 0.0:
        half_life = float("inf")
    else:
        half_life = float(-np.log(2.0) / lambda_ou)
    t_stat = float("nan") if lambda_se == 0.0 or not np.isfinite(lambda_se) else lambda_ou / lambda_se
    return pd.DataFrame(
        [
            {
                "static_alpha": alpha,
                "static_beta": beta,
                "lambda": lambda_ou,
                "lambda_se": lambda_se,
                "lambda_t": t_stat,
                "ar1_phi": 1.0 + lambda_ou,
                "half_life_bars": half_life,
                "r_squared": r_squared,
                "n_obs": float(change.shape[0]),
                "johansen_loading_y": loading_y,
                "johansen_loading_x": loading_x,
            }
        ]
    )


def _as_real(values: np.ndarray, name: str) -> np.ndarray:
    """Drop a numerical imaginary part left by the Johansen eigenvalue routine."""
    array = np.asarray(values)
    if np.iscomplexobj(array):
        imag = float(np.max(np.abs(np.imag(array))))
        if imag > 1e-8:
            raise RuntimeError(f"Johansen {name} has a material imaginary part ({imag}).")
        array = np.real(array)
    return np.asarray(array, dtype=np.float64)


def _as_float_vector(name: str, values: np.ndarray) -> np.ndarray:
    """Return a finite one-dimensional float64 copy."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    if np.any(~np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values.")
    return array
