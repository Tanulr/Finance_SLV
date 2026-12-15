"""Data pipeline: download, clean, features, split.

Sealed test: data from 2024-01-01 onward is never downloaded, so nothing in this package can touch it.
Timing convention (same as Thanu's branch): features use information up to the close of day t,
the trade is filled at the open of t+1, and the return earned is open[t+1] -> open[t+2].
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

START = "2006-04-28"
TEST_START = "2024-01-01"            # sealed
TRAIN_END = "2016-12-31"
VAL = ("2017-01-01", "2019-12-31")
WF = ("2020-01-01", "2023-12-31")

CROSS = {"GLD": "GLD", "GOLD_FUT": "GC=F", "SILVER_FUT": "SI=F", "COPPER_FUT": "HG=F", "PLAT_FUT": "PL=F",
         "PALL_FUT": "PA=F", "OIL": "CL=F", "GDX": "GDX", "SIL": "SIL", "USD": "DX-Y.NYB", "VIX": "^VIX",
         "US10Y": "^TNX", "SPX": "^GSPC"}

# duplicates / near-duplicates / non-stationary raw levels removed from the original feature set
DROPPED = ["log_ret", "dist_52w_high", "gsr", "copper_gold_ratio"]
# new features for the stress-event and VIX-regime hypotheses (constants come from the TRAINING period only)
NEW_COLS = ["bad_n_5", "bad_n_10", "bad_n_20", "vix_high", "vix_low"]
NOT_FEATURES = {"open", "high", "low", "close", "volume", "next_ret"}


def download(raw_dir: str = "data/raw"):
    import yfinance as yf
    raw = Path(raw_dir); raw.mkdir(parents=True, exist_ok=True)
    slv = yf.download("SLV", start=START, end=TEST_START, auto_adjust=True, progress=False)
    if isinstance(slv.columns, pd.MultiIndex):
        slv.columns = slv.columns.get_level_values(0)
    slv.columns = [c.lower() for c in slv.columns]
    px = yf.download(list(CROSS.values()), start=START, end=TEST_START, auto_adjust=True, progress=False)["Close"]
    px = px.rename(columns={v: k for k, v in CROSS.items()})
    assert slv.index.max() < pd.Timestamp(TEST_START) and px.index.max() < pd.Timestamp(TEST_START)
    slv.to_csv(raw / "slv.csv"); px.to_csv(raw / "cross.csv")
    return slv, px


def load_raw(raw_dir: str = "data/raw"):
    raw = Path(raw_dir)
    slv = pd.read_csv(raw / "slv.csv", index_col=0, parse_dates=True)
    px = pd.read_csv(raw / "cross.csv", index_col=0, parse_dates=True)
    return slv, px


def clean_slv(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy(); df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index()[["open", "high", "low", "close", "volume"]]
    df = df.dropna(subset=["close"]); df = df[(df["volume"] > 0) & (df["close"] > 0)]
    bad = (df["high"] < df["low"]) | (df["close"] > df["high"] * 1.001) | (df["close"] < df["low"] * 0.999)
    return df[~bad]


def _rsi(c: pd.Series, n: int = 14) -> pd.Series:
    d = c.diff(); up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def build_features(slv: pd.DataFrame, cross: pd.DataFrame):
    """Return (dataframe, constants). Every feature in row t uses data up to the close of t only."""
    df = slv.copy(); c = df["close"]
    df["ret"] = c.pct_change()
    for k in range(1, 6): df[f"ret_lag{k}"] = df["ret"].shift(k)
    for w in (5, 10, 21, 63, 126, 252): df[f"mom_{w}"] = c.pct_change(w)
    for w in (10, 20, 50, 200): df[f"ma_ratio_{w}"] = c / c.rolling(w).mean() - 1
    df["ma_50_200"] = c.rolling(50).mean() / c.rolling(200).mean() - 1
    for w in (10, 21, 63): df[f"vol_{w}"] = df["ret"].rolling(w).std()
    df["vol_ratio_10_63"] = df["vol_10"] / df["vol_63"]
    df["rsi_14"] = _rsi(c)
    df["range_hl"] = (df["high"] - df["low"]) / c
    df["overnight_gap"] = df["open"] / c.shift(1) - 1
    lv = np.log(df["volume"]); df["volume_z20"] = (lv - lv.rolling(20).mean()) / lv.rolling(20).std()
    df["drawdown_252"] = c / c.rolling(252, min_periods=20).max() - 1
    df["dist_52w_low"] = c / c.rolling(252, min_periods=20).min() - 1

    x = cross.reindex(df.index).ffill(limit=3)
    r = x.pct_change(fill_method=None)
    for col in ["GLD", "GOLD_FUT", "COPPER_FUT", "PLAT_FUT", "PALL_FUT", "OIL", "GDX", "SIL", "USD", "SPX"]:
        df[f"{col}_ret"] = r[col]; df[f"{col}_mom_21"] = x[col].pct_change(21, fill_method=None)
    df["VIX_level"] = x["VIX"]; df["VIX_chg"] = x["VIX"].pct_change(fill_method=None); df["US10Y_chg"] = x["US10Y"].diff()
    gsr = x["GLD"] / c
    df["gsr_z_126"] = (gsr - gsr.rolling(126).mean()) / gsr.rolling(126).std()
    cg = x["COPPER_FUT"] / x["GOLD_FUT"]; df["copper_gold_chg_21"] = cg.pct_change(21, fill_method=None)
    df["slv_minus_gld_21"] = df["mom_21"] - x["GLD"].pct_change(21, fill_method=None)
    df["slv_minus_gdx_21"] = df["mom_21"] - x["GDX"].pct_change(21, fill_method=None)

    # stress-event and VIX-regime features. Cutoffs are estimated on the TRAINING period only and then frozen.
    train = df.index <= pd.Timestamp(TRAIN_END)
    consts = {"spx_q05": float(df.loc[train, "SPX_ret"].quantile(0.05)),
              "vix_q75": float(df.loc[train, "VIX_level"].quantile(0.75)),
              "vix_q25": float(df.loc[train, "VIX_level"].quantile(0.25))}
    bad_day = (df["SPX_ret"] <= consts["spx_q05"]).astype(float).where(df["SPX_ret"].notna())
    for n in (5, 10, 20): df[f"bad_n_{n}"] = bad_day.rolling(n).sum()
    df["vix_high"] = (df["VIX_level"] >= consts["vix_q75"]).astype(float).where(df["VIX_level"].notna())
    df["vix_low"] = (df["VIX_level"] <= consts["vix_q25"]).astype(float).where(df["VIX_level"].notna())

    df["next_ret"] = df["open"].shift(-2) / df["open"].shift(-1) - 1   # decide at close t, buy open t+1, sell open t+2
    return df, consts


def feature_columns(df: pd.DataFrame) -> list:
    cols = [c for c in df.select_dtypes("number").columns if c not in NOT_FEATURES]
    train = df.index <= pd.Timestamp(TRAIN_END)
    return [c for c in cols if df.loc[train, c].notna().all()]       # drops columns that start late (e.g. SIL)


def feature_groups(cols: list) -> dict:
    base = [c for c in cols if c not in NEW_COLS]
    has = lambda c, pats: any(c.startswith(p) for p in pats)
    gold = ("GLD_", "GOLD_FUT_", "GDX_", "gsr_z", "slv_minus_")
    metal = ("COPPER_FUT_", "PLAT_FUT_", "PALL_FUT_", "copper_gold_")
    macro = ("USD_", "VIX_", "US10Y_", "SPX_", "OIL_")
    silver = [c for c in base if not has(c, gold + metal + macro)]
    return {"A silver-only": silver,
            "B +gold": silver + [c for c in base if has(c, gold)],
            "C +VIX/stocks/USD/oil": silver + [c for c in base if has(c, macro)],
            "D all": base,
            "E all + stress/VIX-regime": base + [c for c in NEW_COLS if c in cols]}


WARMUP_COLS = ["mom_252", "ma_ratio_200", "ma_50_200", "vol_63", "vol_ratio_10_63", "dist_52w_low", "drawdown_252", "volume_z20",
               "rsi_14", "VIX_level", "SPX_ret", "GLD_ret", "gsr_z_126", "copper_gold_chg_21", "slv_minus_gdx_21", "bad_n_20", "vix_high"]


def _first_complete_row(df: pd.DataFrame):
    firsts = [df[c].first_valid_index() for c in WARMUP_COLS if c in df.columns]
    return max(f for f in firsts if f is not None)


def assemble(raw_dir: str = "data/raw", out_dir: str = "data/processed", refresh: bool = False):
    if refresh or not (Path(raw_dir) / "slv.csv").exists():
        slv, cross = download(raw_dir)
    else:
        slv, cross = load_raw(raw_dir)
    cross.index = pd.to_datetime(cross.index).tz_localize(None)
    slv = clean_slv(slv)
    slv = slv[slv.index < pd.Timestamp(TEST_START)]                  # belt and braces: nothing from the sealed period
    df, consts = build_features(slv, cross)
    df = df.loc[_first_complete_row(df):]                            # drop the rolling-window warm-up rows
    cols = feature_columns(df)                                       # then drop columns that start late (e.g. SIL)
    df = df.dropna(subset=cols)
    assert df.index.max() < pd.Timestamp(TEST_START)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(out_dir) / "slv_daily_dev.csv", index_label="date")
    meta = {"constants": consts, "n_rows": len(df), "first": str(df.index.min().date()), "last": str(df.index.max().date()),
            "n_features": len(cols), "dropped_features": DROPPED,
            "periods": {"train_end": TRAIN_END, "validation": VAL, "walk_forward": WF, "sealed_from": TEST_START}}
    (Path(out_dir) / "dataset_meta.json").write_text(json.dumps(meta, indent=2))
    return df, cols, consts
