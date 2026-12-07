"""Yahoo snapshots, backward-looking features, and executable return labels."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_config(path="config/experiment.json"):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def raw_folder(config):
    folder = (ROOT / config.get("data_dir", "data/raw")).resolve()
    if folder == ROOT or not folder.is_relative_to(ROOT):
        raise ValueError("data_dir must be a folder inside the project")
    return folder


def validate_prices(frame: pd.DataFrame, ticker: str):
    required = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    if not set(required).issubset(frame.columns):
        raise ValueError(f"{ticker}: missing columns {set(required) - set(frame.columns)}")
    if frame.empty or frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError(f"{ticker}: empty, duplicated, or unsorted dates")
    values = frame[required].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values[:, :5] <= 0).any() or (values[:, 5] < 0).any():
        raise ValueError(f"{ticker}: invalid prices or volume")
    if ((frame.High < frame[["Open", "Close", "Low"]].max(axis=1)) |
        (frame.Low > frame[["Open", "Close", "High"]].min(axis=1))).any():
        raise ValueError(f"{ticker}: inconsistent OHLC")


def download(config):
    import yfinance as yf

    folder = raw_folder(config)
    folder.mkdir(parents=True, exist_ok=True)
    cache = ROOT / ".cache" / "yfinance"
    cache.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(cache))
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {
                "downloaded_utc": datetime.now(timezone.utc).isoformat(),
                "source": "Yahoo Finance via yfinance", "yfinance_version": yf.__version__,
                "start": config["start"], "end_exclusive": config["end_exclusive"],
                "auto_adjust": False, "files": {}}
    if manifest["start"] != config["start"] or manifest["end_exclusive"] != config["end_exclusive"]:
        raise ValueError("Existing snapshot has different dates; choose a new data_dir in your configuration")
    # Fetch sequentially; no global caches or concurrent requests.
    for ticker in config["tickers"]:
        path = folder / f"{ticker}.csv"
        if path.exists():
            record = manifest["files"].get(ticker)
            if record is None or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError(f"Unverified existing snapshot: {path}; preserve it and choose a new data_dir")
            validate_prices(pd.read_csv(path, index_col="Date", parse_dates=True), ticker)
            print(f"Reusing verified {ticker} snapshot", flush=True)
            continue
        if ticker in manifest["files"]:
            raise FileNotFoundError(f"Recorded snapshot was removed: {path}; use a new data_dir for a fresh snapshot")
        frame = yf.download(ticker, start=config["start"], end=config["end_exclusive"],
                            auto_adjust=False, actions=True, progress=False, threads=False,
                            multi_level_index=False, timeout=30)
        frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
        frame.index.name = "Date"
        validate_prices(frame, ticker)
        if len(frame) < 1000:
            raise ValueError(f"{ticker}: unexpectedly short history ({len(frame)} rows)")
        frame.to_csv(path, float_format="%.12g")
        manifest["files"][ticker] = {"path": str(path.relative_to(ROOT)), "rows": len(frame),
            "first_date": str(frame.index.min().date()), "last_date": str(frame.index.max().date()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        print(f"Downloaded {ticker}: {len(frame)} sessions, {frame.index.min().date()} to {frame.index.max().date()}", flush=True)
        # Persist after each asset so interrupted downloads can safely resume.
        temporary = folder / "manifest.json.tmp"
        temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        temporary.replace(manifest_path)
    return manifest


def load_prices(config):
    frames, audit = {}, {}
    folder = raw_folder(config)
    manifest_path = folder / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("No raw snapshot: run scripts/project.py download first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for ticker in config["tickers"]:
        path = folder / f"{ticker}.csv"
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["files"][ticker]["sha256"]:
            raise ValueError(f"Snapshot hash mismatch: {ticker}")
        frame = pd.read_csv(path, index_col="Date", parse_dates=True)
        validate_prices(frame, ticker)
        # Exclude the lockbox before feature construction or analysis.
        frame = frame.loc[frame.index < pd.Timestamp(config["lockbox_start"])].copy()
        factor = frame["Adj Close"] / frame["Close"]
        frame[["Open", "High", "Low", "Close"]] = frame[["Open", "High", "Low", "Close"]].mul(factor, axis=0)
        frames[ticker] = frame
    common = frames["SLV"].index
    for frame in frames.values():
        common = common.intersection(frame.index)
    for ticker, frame in frames.items():
        audit[ticker] = {"pre_lockbox_rows": len(frame), "excluded_noncommon_dates": len(frame.index.difference(common))}
        frames[ticker] = frame.loc[common]
    audit["common_start"] = str(common.min().date())
    audit["common_end"] = str(common.max().date())
    audit["common_sessions"] = len(common)
    audit["missing_data_policy"] = "Intersection of trading dates; no forward/backward filling"
    # A missing intermediate session would otherwise silently change the target horizon.
    slv = pd.read_csv(folder / "SLV.csv", index_col="Date", parse_dates=True)
    expected = slv.index[(slv.index >= common.min()) & (slv.index <= common.max())]
    if not common.equals(expected):
        raise ValueError("An auxiliary asset has missing internal SLV sessions; investigate before aligning.")
    return frames, audit


def make_features(prices):
    slv = prices["SLV"]
    close, volume = slv.Close, slv.Volume.replace(0, np.nan)
    features = pd.DataFrame(index=slv.index)
    returns = close.pct_change(fill_method=None)
    for lag in range(10):
        features[f"slv_return_lag_{lag}"] = returns.shift(lag)
    for window in [5, 10, 20, 60]:
        features[f"slv_momentum_{window}"] = close.pct_change(window, fill_method=None)
        features[f"slv_volatility_{window}"] = returns.rolling(window).std()
        features[f"slv_ma_distance_{window}"] = close / close.rolling(window).mean() - 1
    features["slv_intraday_return"] = close / slv.Open - 1
    features["slv_overnight_return"] = slv.Open / close.shift(1) - 1
    features["slv_range"] = (slv.High - slv.Low) / close
    features["slv_close_location"] = (close - slv.Low) / (slv.High - slv.Low).replace(0, np.nan)
    features["slv_volume_change"] = volume.pct_change(fill_method=None)
    features["slv_relative_volume"] = volume / volume.rolling(20).mean() - 1
    for ticker in ["GLD", "SPY", "UUP"]:
        other = prices[ticker].Close
        other_returns = other.pct_change(fill_method=None)
        for window in [1, 5, 20]:
            features[f"{ticker.lower()}_return_{window}"] = other.pct_change(window, fill_method=None)
        features[f"{ticker.lower()}_volatility_20"] = other_returns.rolling(20).std()
        features[f"slv_{ticker.lower()}_corr_60"] = returns.rolling(60).corr(other_returns)
    # Return differences are predictors only; no second asset is traded.
    features["silver_gold_return_difference_20"] = features.slv_momentum_20 - features.gld_return_20
    return features.replace([np.inf, -np.inf], np.nan)


def make_labels(slv, horizon):
    dates = pd.Series(slv.index, index=slv.index)
    entry = slv.Open.shift(-1)
    return pd.DataFrame({
        "target": slv.Open.shift(-(horizon + 1)) / entry - 1,
        "daily_return": slv.Open.shift(-2) / entry - 1,
        "entry_date": dates.shift(-1),
        "exit_date": dates.shift(-(horizon + 1)),
        "daily_exit_date": dates.shift(-2),
    }, index=slv.index)


def split_masks(index, labels, config):
    val, diagnostic, lockbox = map(pd.Timestamp, [config["validation_start"], config["diagnostic_start"], config["lockbox_start"]])
    train = (index < val) & (labels.exit_date < val)
    validation = (index >= val) & (index < diagnostic) & (labels.exit_date < diagnostic)
    test = (index >= diagnostic) & (index < lockbox) & (labels.exit_date < lockbox)
    return {"train": np.asarray(train), "validation": np.asarray(validation), "diagnostic": np.asarray(test)}
