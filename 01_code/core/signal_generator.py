"""Stateful hysteresis signals on the standardized Kalman innovation.

The position is decided at the close of bar ``t`` from ``z_0, ..., z_t`` and
is held for the next bar. Nothing in this loop reads a future z-score.
"""

from __future__ import annotations

import numpy as np


def generate_signals(
    zscore: np.ndarray,
    entry_z: float,
    exit_z: float,
    stop_loss_z: float,
) -> np.ndarray:
    """Map standardized innovations to ``{-1, 0, +1}`` positions.

    Sign convention, with ``z_t`` the standardized forecast error of ``y``:

    * ``+1`` long the spread: long ``y``, short ``beta`` units of ``x``.
      Entered when the spread is cheap (``z_t <= -entry_z``).
    * ``-1`` short the spread: short ``y``, long ``beta`` units of ``x``.
      Entered when the spread is rich (``z_t >= entry_z``).
    * ``0`` flat.

    A position is held until ``|z|`` falls back through ``exit_z`` or until
    the adverse tail crosses ``stop_loss_z``. After a stop, the book stays
    flat until ``|z|`` returns inside the entry band, so a stop cannot
    re-enter on the next bar while the dislocation is still open.

    Parameters
    ----------
    zscore : np.ndarray
        Standardized innovations. Shape ``(n,)``.
    entry_z, exit_z, stop_loss_z : float
        Must satisfy ``0 <= exit_z < entry_z < stop_loss_z``.

    Returns
    -------
    np.ndarray
        Position in ``{-1, 0, +1}`` known at the close of each bar.
        Shape ``(n,)``.
    """
    z = np.asarray(zscore, dtype=np.float64)
    if z.ndim != 1:
        raise ValueError("zscore must be one-dimensional.")
    if np.any(~np.isfinite(z)):
        raise ValueError("zscore contains non-finite values.")
    _validate_thresholds(entry_z, exit_z, stop_loss_z)

    signals = np.zeros(z.shape[0], dtype=np.float64)
    state = 0
    armed = True

    for t, zt in enumerate(z):
        level = float(zt)
        if state == 0:
            if abs(level) < entry_z:
                armed = True
            if armed and level >= entry_z:
                state = -1
            elif armed and level <= -entry_z:
                state = 1
        elif state == 1:
            if level <= -stop_loss_z:
                state = 0
                armed = False
            elif level >= -exit_z:
                state = 0
                if level >= entry_z:
                    state = -1
                else:
                    armed = True
        elif state == -1:
            if level >= stop_loss_z:
                state = 0
                armed = False
            elif level <= exit_z:
                state = 0
                if level <= -entry_z:
                    state = 1
                else:
                    armed = True
        else:
            raise RuntimeError(f"Illegal position state {state}.")
        signals[t] = state

    return signals


def _validate_thresholds(entry_z: float, exit_z: float, stop_loss_z: float) -> None:
    """Reject threshold combinations that would make the hysteresis ill-posed."""
    values = (exit_z, entry_z, stop_loss_z)
    if not all(np.isfinite(v) for v in values):
        raise ValueError("Signal thresholds must be finite.")
    if not (0.0 <= exit_z < entry_z < stop_loss_z):
        raise ValueError(
            "Thresholds must satisfy 0 <= exit_z < entry_z < stop_loss_z."
        )
