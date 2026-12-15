"""Volatility forecasts known at the close of day t for day t+1 (annualised). No look-ahead.

realized: 21-day standard deviation (the baseline used so far)
ewma:     RiskMetrics exponentially weighted variance, lambda = 0.94 (fixed)
garch:    GARCH(1,1) by Gaussian quasi-maximum likelihood, re-fitted every 63 days on PAST data only; between refits the
          variance recursion runs forward with the frozen parameters.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter


def realized(ret: pd.Series, n: int = 21) -> pd.Series:
    return ret.rolling(n).std() * np.sqrt(252)


def ewma(ret: pd.Series, lam: float = 0.94) -> pd.Series:
    return np.sqrt((ret ** 2).ewm(alpha=1 - lam, adjust=False).mean()) * np.sqrt(252)


def _variance_path(r2, omega, a, b, var0):
    """y[t+1] = omega + a*r2[t] + b*y[t], y[0] = var0. Returns y with len(r2)+1 entries (y[t+1] uses data up to t)."""
    x = np.empty(len(r2) + 1); x[0] = var0; x[1:] = omega + a * r2
    return lfilter([1.0], [1.0, -b], x)


def _negll(params, r2, var0):
    omega, a, b = params
    y = _variance_path(r2, omega, a, b, var0)[:-1]
    y = np.maximum(y, 1e-12)
    return 0.5 * np.sum(np.log(y) + r2 / y)


def garch_fit(r_pct: np.ndarray):
    r2 = r_pct ** 2; var0 = float(np.var(r_pct))
    x0 = np.array([0.05 * var0, 0.08, 0.90])
    cons = [{"type": "ineq", "fun": lambda p: 0.999 - p[1] - p[2]}]
    res = minimize(_negll, x0, args=(r2, var0), method="SLSQP", constraints=cons,
                   bounds=[(1e-8, None), (0.0, 0.5), (0.0, 0.999)], options={"maxiter": 200})
    return (res.x if res.success else x0), var0


def garch(ret: pd.Series, first: int = 504, refit: int = 63) -> pd.Series:
    r = (ret.fillna(0.0).values * 100.0); n = len(r); out = np.full(n, np.nan)
    for p0 in range(first, n, refit):
        (omega, a, b), var0 = garch_fit(r[:p0])                      # parameters from data BEFORE p0 only
        y = _variance_path(r ** 2, omega, a, b, var0)                # forecast for t+1 uses returns up to t
        hi = min(p0 + refit, n)
        out[p0:hi] = np.sqrt(y[p0 + 1:hi + 1]) / 100.0 * np.sqrt(252)
    return pd.Series(out, index=ret.index)


def forward_realized(ret: pd.Series, h: int = 5) -> pd.Series:
    """Realised vol over the NEXT h trading days (used only to SCORE forecasts, never to trade)."""
    sq = ret ** 2
    return np.sqrt(sum(sq.shift(-k) for k in range(1, h + 1)) / h) * np.sqrt(252)
