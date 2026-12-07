"""Run a bounded model comparison without evaluating the reserved lockbox."""
from __future__ import annotations

import hashlib
import html
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import ROOT, load_prices, make_features, make_labels, split_masks
from .evaluation import backtest, block_mean_interval, forecast_metrics, performance
from .models import device_info, fit_predict


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def _prepare(prices, config):
    features = make_features(prices).dropna()
    length = config["sequence_length"]
    values = features.to_numpy(dtype=float)
    sequences = np.stack([values[i - length + 1:i + 1] for i in range(length - 1, len(values))])
    features = features.iloc[length - 1:]
    labels = {h: make_labels(prices["SLV"], h).reindex(features.index) for h in config["horizons"]}
    # Same reporting dates across horizons and methods. No filling missing labels.
    valid = np.ones(len(features), dtype=bool)
    for label in labels.values():
        valid &= label.notna().all(axis=1).to_numpy()
    return features.loc[valid], sequences[valid], {h: label.loc[valid] for h, label in labels.items()}


def _correlation(prices, config, output):
    returns = pd.DataFrame({k: v.Close.pct_change(fill_method=None) for k, v in prices.items()})
    returns = returns.loc[returns.index < pd.Timestamp(config["validation_start"])].dropna()
    correlation = returns.corr()
    correlation.to_csv(output / "training_return_correlations.csv")
    fig, ax = plt.subplots(figsize=(5, 4))
    picture = ax.imshow(correlation, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(correlation)), correlation.columns)
    ax.set_yticks(range(len(correlation)), correlation.index)
    for i in range(len(correlation)):
        for j in range(len(correlation)):
            ax.text(j, i, f"{correlation.iloc[i, j]:.2f}", ha="center", va="center")
    ax.set_title("Training-period daily return correlations")
    fig.colorbar(picture, ax=ax)
    fig.tight_layout()
    fig.savefig(output / "training_correlations.png", dpi=160)
    plt.close(fig)


def _charts(scores, ledgers, output, horizons):
    fig, axes = plt.subplots(len(horizons), 2, figsize=(14, 5 * len(horizons)), squeeze=False)
    for row, horizon in enumerate(horizons):
        subset = scores[(scores.horizon == horizon) & (scores.model != "buy_hold")]
        selected = subset.sort_values("validation_mse").groupby("model", sort=False).head(1)
        selected = selected[selected.model.isin(["historical_mean", "ridge", "boosted_trees", "mlp", "lstm"])]
        keys = [f"h{horizon}_buy_hold"] + selected.run_id.tolist()
        for key in keys:
            ledger = ledgers[key]
            wealth = np.cumprod(1 + ledger.net_return.to_numpy())
            running_max = np.maximum.accumulate(np.r_[1, wealth])[1:]
            dates = pd.to_datetime(ledger.daily_exit_date)
            axes[row, 0].plot(dates, wealth, label=key.removeprefix(f"h{horizon}_"), linewidth=1.4)
            axes[row, 1].plot(dates, wealth / running_max - 1, linewidth=1.1)
        axes[row, 0].set_title(f"{horizon}-session forecast: diagnostic-period wealth")
        axes[row, 1].set_title("Drawdown (including initial capital)")
        axes[row, 0].set_ylabel("Value of initial $1")
        axes[row, 1].set_ylabel("Drawdown")
        axes[row, 0].legend(fontsize=8)
        for ax in axes[row]:
            ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "diagnostic_performance.png", dpi=160)
    plt.close(fig)


def _table(frame):
    formatters = {}
    for column in frame:
        if "mse" in column or "rmse" in column or column == "mae":
            formatters[column] = lambda x: f"{x:.5g}"
        elif column in ["annualized_mean", "annualized_std", "cagr", "cumulative_return", "maximum_drawdown",
                        "average_exposure", "direction_accuracy", "r2_vs_training_mean"]:
            formatters[column] = lambda x: f"{x:.2%}"
        elif pd.api.types.is_float_dtype(frame[column]):
            formatters[column] = lambda x: f"{x:.3f}"
    return frame.to_html(index=False, formatters=formatters, border=0, na_rep="—", escape=True)


def _report(scores, sensitivity, audit, hardware, config, output):
    comparison = scores[scores.model != "buy_hold"]
    champions = comparison.sort_values("validation_mse").groupby("horizon", sort=True).head(1)
    chosen = champions[["horizon", "feature_set", "model", "validation_mse", "mse", "r2_vs_training_mean"]]
    columns = ["horizon", "feature_set", "model", "annualized_mean", "annualized_std", "cagr",
               "maximum_drawdown", "sharpe_rf_zero", "average_exposure"]
    prediction_columns = ["horizon", "feature_set", "model", "validation_mse", "rmse", "mae",
                          "direction_accuracy", "r2_vs_training_mean", "spearman_ic", "elapsed_seconds"]
    content = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>SLV prediction research — initial experiments</title>
<style>body{{font:16px/1.55 system-ui,sans-serif;margin:36px auto;max-width:1400px;padding:0 24px;color:#182433;background:#fafbfd}}
h1,h2{{color:#153a58}} table{{border-collapse:collapse;font-size:13px;white-space:nowrap;background:white;width:100%}}
th,td{{padding:8px 10px;border-bottom:1px solid #dce2e8;text-align:right}}th{{background:#e9f0f7}}
th:first-child,td:first-child{{text-align:left}}.scroll{{overflow:auto}}.note{{background:#e8f0f7;padding:18px;border-left:4px solid #24648a}}
img{{width:100%;max-width:1300px}}code{{background:#e8edf2;padding:2px 5px}}small{{color:#526475}}</style>
<h1>SLV return prediction: initial experiments</h1>
<p>Andres and Thanushree · Neural Network Prediction · Generated {html.escape(datetime.now(timezone.utc).isoformat())}</p>
<div class="note"><b>Research status:</b> These are exploratory diagnostic results, not a final selected trading system.
The {config['lockbox_start']} onward lockbox is excluded from features, fitting, model selection, correlation analysis, and evaluation.
Once we inspect and iterate on 2020–2023 results, that period becomes development evidence; only the reserved lockbox can support a later final evaluation.</div>
<h2>Design and timing</h2><ul>
<li>Asset traded: SLV only. GLD, SPY, and UUP are optional predictors; this is not pairs trading.</li>
<li>Training: feature history before {config['validation_start']}. Validation: {config['validation_start']} to {config['diagnostic_start']}.
Diagnostic evaluation: {config['diagnostic_start']} to {config['lockbox_start']} exclusive. Label endpoints crossing a split boundary are purged.</li>
<li>Features known after close t; enter at open t+1. Forecast target: adjusted open(t+1+h) / adjusted open(t+1) − 1, for h in {config['horizons']}.</li>
<li>Daily trading returns are open-to-next-open, never overlapping h-day returns compounded as if daily.
At h=5, exposure averages the most recent five binary signals with 1/5 capital per sleeve, rebalanced daily; initial sleeves ramp up from cash.</li>
<li>Long/cash only, no leverage or shorting. Buy if predicted return &gt; {config['signal_threshold']}; fixed threshold, no test-period tuning.</li>
<li>One-way transaction cost: {config['one_way_cost_bps']} bps on traded notional, including initial entry, weight-drift rebalancing, and terminal liquidation.
Sleeves are liquidated at the reporting boundary even if their original forecast horizon has not elapsed. Cash return and risk-free reference are zero.</li>
<li>Hyperparameters and neural early-stopping epochs use validation forecast MSE only. Final models refit on training plus validation and remain frozen throughout diagnostic evaluation.
Neural predictions average seeds {config['seeds']}; these few seeds are an initial stability check.</li>
<li>Same feature-row dates across methods/horizons. Missing asset sessions are not filled.
The warm-up and common-asset history start later than SLV inception. Feature sets share the same sample for a fair ablation.</li>
</ul>
<h2>Models selected by validation forecast error</h2><p>These choices were made without diagnostic-period outcomes.
Forecast accuracy and trading profitability can disagree; the fixed sign rule is deliberately simple.</p><div class="scroll">{_table(chosen)}</div>
<h2>Diagnostic trading comparison</h2><p>Annualized mean = 252 × daily arithmetic mean; annualized standard deviation = √252 × sample daily standard deviation.
CAGR measures compounded growth separately. Sharpe uses a zero risk-free rate.</p><div class="scroll">{_table(scores[columns])}</div>
<img src="diagnostic_performance.png" alt="Diagnostic wealth and drawdown curves">
<p><small>For each model family, plots use the feature set with lower validation MSE; plots do not select by diagnostic return.</small></p>
<h2>Diagnostic forecast comparison</h2><p>R² compares squared error against the constant mean of the final training sample, not an in-sample fitted benchmark.
Negative R² means worse than that simple forecast. A zero forecast counts as a nonpositive-direction prediction.
Five-session forecast targets overlap; their observations are not independent.</p><div class="scroll">{_table(scores[prediction_columns])}</div>
<h2>Cost sensitivity</h2><div class="scroll">{_table(sensitivity)}</div>
<h2>Cross-asset context</h2><p>Correlations use training-period daily returns only and do not establish causation or predictive value.</p>
<img style="max-width:600px" src="training_correlations.png" alt="Training-period return correlation heatmap">
<h2>Uncertainty and limitations</h2><ul>
<li><code>metrics.csv</code> includes 95% circular moving-block bootstrap intervals for daily mean returns, annualized strategy-minus-buy/hold mean returns,
and forecast-MSE differences versus a historical-mean forecast. Blocks are {config['bootstrap_block_length']} sessions; {config['bootstrap_repetitions']} bootstrap samples.
These are descriptive intervals, without multiple-comparison correction or model-selection adjustment.</li>
<li>Daily Yahoo prices are a retrospectively downloaded, potentially revised snapshot, not a true point-in-time institutional database.
Adjusted OHLC uses the vendor adjusted-close factor. Historic ETF volume is used as supplied; ETF fees are embedded in market performance.</li>
<li>Transaction costs are scenarios rather than measured historical execution costs. No taxes, market impact, cash interest, capacity estimates, or live fills are modeled.</li>
<li>A single asset and fixed chronological split provide limited statistical power. Two neural seeds and a small validation grid do not establish robustness.
Longer GPU training alone does not establish a forecasting edge.</li>
<li>News sentiment is deferred until publication-time and historical-coverage checks are possible. Current headlines will not be backfilled into historical forecasts.</li>
</ul>
<h2>Reproducibility</h2><p>Hardware: {html.escape(str(hardware))}. Price alignment: {html.escape(str(audit))}.</p>
<p>Inspect <code>config.json</code>, <code>environment.json</code>, <code>source_hashes.json</code>, <code>split_audit.json</code>,
<code>selection/</code>, <code>predictions/</code>, and <code>ledgers/</code>. The input snapshot has SHA-256 hashes in <code>data/raw/manifest.json</code>.
Only load saved joblib/PyTorch artifacts from trusted sources.</p>
<p>Next stage: evaluate expanding-window validation, seed stability, simpler feature subsets, and cost-aware signal calibration using development data.
Predefine the final method before opening the lockbox.</p>
<h2>References</h2><ul>
<li><a href="https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html">yfinance download documentation</a></li>
<li><a href="https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html">Chronological validation and gaps</a></li>
<li><a href="https://pytorch.org/get-started/locally/">Official PyTorch installation</a></li></ul></html>"""
    (output / "report.html").write_text(content, encoding="utf-8")


def run(config, output_path=None):
    output = ROOT / (output_path or f"results/{config['name']}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}")
    if not output.resolve().is_relative_to(ROOT):
        raise ValueError("Output must stay within the project")
    output.mkdir(parents=True, exist_ok=False)
    for directory in ["selection", "predictions", "ledgers"]:
        (output / directory).mkdir()
    _json(output / "config.json", config)
    hardware = device_info(config["device"]) if any(m in config["models"] for m in ["mlp", "lstm"]) else {
        "device": "cpu", "neural_models_requested": False}
    print(f"Hardware: {hardware}", flush=True)
    environment = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
                   "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
                   "hardware": hardware}
    _json(output / "environment.json", environment)
    _json(output / "source_hashes.json", {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((ROOT / "slv_research").glob("*.py"))})
    prices, audit = load_prices(config)
    _json(output / "data_audit.json", audit)
    features, sequences, all_labels = _prepare(prices, config)
    _correlation(prices, config, output)
    records, sensitivity, ledgers, split_audit = [], [], {}, {}
    for horizon in config["horizons"]:
        labels = all_labels[horizon]
        masks = split_masks(features.index, labels, config)
        split_audit[str(horizon)] = {}
        for name, mask in masks.items():
            if mask.sum() < 100:
                raise ValueError(f"Insufficient {name} observations")
            split_audit[str(horizon)][name] = {"rows": int(mask.sum()),
                "first_signal_date": str(features.index[mask].min().date()),
                "last_signal_date": str(features.index[mask].max().date()),
                "last_label_exit": str(labels.loc[mask, "exit_date"].max().date())}
        _json(output / "split_audit.json", split_audit)
        test_labels = labels.loc[masks["diagnostic"]]
        y = labels.target.to_numpy()
        final_mean = float(y[masks["train"] | masks["validation"]].mean())
        benchmark = backtest(test_labels, np.ones(len(test_labels)), 1, config["one_way_cost_bps"])
        benchmark_key = f"h{horizon}_buy_hold"
        benchmark.to_csv(output / "ledgers" / f"{benchmark_key}.csv", index=False)
        ledgers[benchmark_key] = benchmark
        records.append({"run_id": benchmark_key, "horizon": horizon, "feature_set": "benchmark", "model": "buy_hold",
                        **performance(benchmark, config["annualization_days"])})
        for feature_set in config["feature_sets"]:
            columns = [c for c in features if c.startswith("slv_") and "_corr_" not in c] if feature_set == "slv" else list(features)
            selected_indices = [features.columns.get_loc(c) for c in columns]
            X = features[columns]
            sequence_inputs = sequences[:, :, selected_indices]
            for model in config["models"]:
                if feature_set == "cross_asset" and model in ["zero", "historical_mean", "momentum", "ar_ridge"]:
                    continue  # These forecasts do not use the auxiliary features.
                key = f"h{horizon}_{feature_set}_{model}"
                print(f"Fitting {key}", flush=True)
                val_prediction, test_prediction, metadata, seed_predictions = fit_predict(
                    model, X, sequence_inputs, y, masks, horizon, config, output / "selection" / key)
                val_mean = float(y[masks["train"]].mean())
                val_metrics = forecast_metrics(y[masks["validation"]], val_prediction, val_mean)
                metrics = forecast_metrics(y[masks["diagnostic"]], test_prediction, final_mean)
                for name, mask, prediction in [("validation", masks["validation"], val_prediction),
                                               ("diagnostic", masks["diagnostic"], test_prediction)]:
                    exported = labels.loc[mask].copy()
                    exported.insert(0, "signal_date", exported.index)
                    exported["prediction"] = prediction
                    exported.to_csv(output / "predictions" / f"{key}_{name}.csv", index=False)
                if seed_predictions:
                    pd.DataFrame(seed_predictions, index=test_labels.index).to_csv(output / "predictions" / f"{key}_diagnostic_seeds.csv", index_label="signal_date")
                ledger = backtest(test_labels, test_prediction, horizon, config["one_way_cost_bps"],
                                  config["signal_threshold"], config["cash_return"])
                ledger.to_csv(output / "ledgers" / f"{key}.csv", index=False)
                ledgers[key] = ledger
                stats = performance(ledger, config["annualization_days"])
                low, high = block_mean_interval(ledger.net_return, config["bootstrap_repetitions"], config["bootstrap_block_length"])
                difference = ledger.net_return.to_numpy() - benchmark.net_return.to_numpy()
                diff_low, diff_high = block_mean_interval(difference, config["bootstrap_repetitions"], config["bootstrap_block_length"])
                actual = y[masks["diagnostic"]]
                mse_difference = (actual - test_prediction) ** 2 - (actual - final_mean) ** 2
                mse_low, mse_high = block_mean_interval(mse_difference, config["bootstrap_repetitions"], config["bootstrap_block_length"])
                records.append({"run_id": key, "horizon": horizon, "feature_set": feature_set, "model": model,
                    "validation_mse": val_metrics["mse"], "elapsed_seconds": metadata["elapsed_seconds"], **metrics, **stats,
                    "daily_mean_ci_low": low, "daily_mean_ci_high": high,
                    "annualized_excess_mean_vs_buyhold": float(difference.mean() * config["annualization_days"]),
                    "annualized_excess_mean_ci_low": diff_low * config["annualization_days"],
                    "annualized_excess_mean_ci_high": diff_high * config["annualization_days"],
                    "mse_difference_ci_low": mse_low, "mse_difference_ci_high": mse_high})
                for cost in config["cost_sensitivity_bps"]:
                    stressed = backtest(test_labels, test_prediction, horizon, cost, config["signal_threshold"], config["cash_return"])
                    stress_stats = performance(stressed, config["annualization_days"])
                    sensitivity.append({"horizon": horizon, "feature_set": feature_set, "model": model,
                        "one_way_cost_bps": cost, **{k: stress_stats[k] for k in ["annualized_mean", "annualized_std", "cagr", "maximum_drawdown", "sharpe_rf_zero"]}})
                pd.DataFrame(records).to_csv(output / "metrics.csv", index=False)
                print(f"  validation MSE={val_metrics['mse']:.6g}; diagnostic R2={metrics['r2_vs_training_mean']:.3f}; "
                      f"CAGR={stats['cagr']:.2%}; {metadata['elapsed_seconds']:.1f}s", flush=True)
    scores, sensitivity_frame = pd.DataFrame(records), pd.DataFrame(sensitivity)
    sensitivity_frame.to_csv(output / "cost_sensitivity.csv", index=False)
    _charts(scores, ledgers, output, config["horizons"])
    _report(scores, sensitivity_frame, audit, hardware, config, output)
    _json(output / "completion.json", {"completed_utc": datetime.now(timezone.utc).isoformat(),
        "status": "complete", "lockbox_evaluated": False, "forecast_experiments": len(scores) - len(config["horizons"]),
        "report": str((output / "report.html").relative_to(ROOT))})
    print(f"Completed: {output / 'report.html'}", flush=True)
    return output
