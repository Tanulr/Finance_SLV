"""Forecast statistics and a daily, unlevered, long/cash execution ledger."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def forecast_metrics(actual, predicted, reference):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    mse = np.mean((actual - predicted) ** 2)
    denominator = np.mean((actual - reference) ** 2)
    return {"mse": float(mse), "rmse": float(np.sqrt(mse)),
            "mae": float(np.mean(np.abs(actual - predicted))),
            "direction_accuracy": float(np.mean((predicted > 0) == (actual > 0))),
            "r2_vs_training_mean": float(1 - mse / denominator) if denominator > 0 else np.nan,
            "spearman_ic": float(spearmanr(actual, predicted).statistic) if np.std(predicted) > 1e-12 else np.nan}


def backtest(labels, predictions, horizon, cost_bps, threshold=0.0, cash_return=0.0):
    """Signal after close t; fill open t+1; earn open t+1 to open t+2.

    At horizon h, each daily signal funds a 1/h sleeve held h sessions.
    At the reporting boundary, remaining sleeves are liquidated at the final
    observed open. Costs apply to net traded exposure, including entry/exit.
    Exact proportional rebalance costs allow for weight drift after returns.
    """
    predictions = np.asarray(predictions)
    if len(labels) != len(predictions) or len(labels) == 0:
        raise ValueError("Predictions must align with a nonempty labels frame")
    if not np.isfinite(predictions).all() or not np.isfinite(labels.daily_return).all():
        raise ValueError("Nonfinite prediction or realized return")
    signal = pd.Series((predictions > threshold).astype(float), index=labels.index)
    position = signal.rolling(horizon, min_periods=1).sum().to_numpy() / horizon
    cost_rate = cost_bps / 10000
    asset_returns = labels.daily_return.to_numpy()
    net, turnover, costs, drift_weight = [], [], [], 0.0
    for weight, asset_return in zip(position, asset_returns):
        # C = c * |w*(1-C) - w_before|, expressed as a fraction of pre-trade NAV.
        difference = weight - drift_weight
        cost = cost_rate * abs(difference) / (1 + cost_rate * weight * np.sign(difference))
        traded = cost / cost_rate if cost_rate else abs(difference)
        gross = weight * asset_return + (1 - weight) * cash_return
        net.append((1 - cost) * (1 + gross) - 1)
        turnover.append(traded)
        costs.append(cost)
        drift_weight = weight * (1 + asset_return) / (1 + gross)
    # Final sale occurs at the open ending the last daily return interval.
    final_cost = cost_rate * drift_weight
    net[-1] = (1 + net[-1]) * (1 - final_cost) - 1
    turnover[-1] += drift_weight
    costs[-1] += final_cost
    ledger = pd.DataFrame({"signal_date": labels.index, "entry_date": labels.entry_date.to_numpy(),
        "daily_exit_date": labels.daily_exit_date.to_numpy(), "prediction": predictions,
        "signal": signal.to_numpy(), "position": position, "asset_return": asset_returns,
        "net_return": net, "turnover": turnover, "cost_fraction": costs})
    return ledger


def performance(ledger, annualization=252):
    r = ledger.net_return.to_numpy()
    wealth = np.r_[1.0, np.cumprod(1 + r)]
    drawdown = wealth / np.maximum.accumulate(wealth) - 1
    std = np.std(r, ddof=1)
    return {"sessions": len(r), "daily_mean": float(np.mean(r)), "daily_std": float(std),
        "annualized_mean": float(np.mean(r) * annualization),
        "annualized_std": float(std * np.sqrt(annualization)),
        "sharpe_rf_zero": float(np.mean(r) / std * np.sqrt(annualization)) if std > 0 else np.nan,
        "cumulative_return": float(wealth[-1] - 1),
        "cagr": float(wealth[-1] ** (annualization / len(r)) - 1),
        "maximum_drawdown": float(drawdown.min()),
        "average_exposure": float(ledger.position.mean()),
        "annualized_one_way_turnover": float(ledger.turnover.sum() * annualization / len(r)),
        "position_changes": int((ledger.position.diff().fillna(ledger.position.iloc[0]).abs() > 1e-12).sum())}


def block_mean_interval(values, repetitions=400, block_length=20, seed=817):
    """Circular moving-block bootstrap: descriptive interval, not a selection test."""
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    n = len(values)
    blocks = int(np.ceil(n / block_length))
    means = []
    for _ in range(repetitions):
        starts = rng.integers(0, n, blocks)
        indices = ((starts[:, None] + np.arange(block_length)) % n).ravel()[:n]
        means.append(values[indices].mean())
    return np.quantile(means, [0.025, 0.975]).tolist()
