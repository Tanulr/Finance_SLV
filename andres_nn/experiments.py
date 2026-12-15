"""The four experiments. Hypotheses, rules and parameters are fixed here, BEFORE seeing any 2020-2023 result.

E1  Do the articles' claims hold in our data? (descriptive, data up to 2019-12-31 only)
E2  Rule-based regime strategies (VIX regime; recent bad S&P 500 days)             -> hypotheses H1, H2
E3  Feature groups x model x sizing (long-only vs long/short)                        -> H2 (stress features), more-features question
E4  Volatility-forecast sizing (realised vs EWMA vs GARCH) for buy-and-hold and for the validation-selected network
"""
from __future__ import annotations
from math import erf, sqrt
import numpy as np
import pandas as pd
from . import data as D
from . import volatility as V
from .engine import (net_returns, window_index, buy_hold, perf_metrics, timing_test, auc_of, run_walk_forward)

PERIODS = {"validation": D.VAL, "walk_forward": D.WF}
TARGET_VOL = 0.15          # annualised, fixed in advance
PRIOR_TRIALS = 24          # variants already tried in the first notebook (documented estimate)


# ------------------------------------------------------------------------------------------------ E1
def _nw_cov(Xe, L=5):
    n = len(Xe); S = Xe.T @ Xe / n
    for l in range(1, L + 1):
        G = Xe[l:].T @ Xe[:-l] / n; S += (1 - l / (L + 1)) * (G + G.T)
    return S


def _ols_hac(y, X, L=5):
    n = len(y); XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ y; e = y - X @ b
    return b, XtXi @ (n * _nw_cov(X * e[:, None], L)) @ XtXi


def e1_descriptive(ctx):
    dev = ctx.df.loc[:D.VAL[1]].copy()                      # train + validation only
    reg = np.where(dev["vix_high"] == 1, "high", np.where(dev["vix_low"] == 1, "low", "mid"))
    dev["regime"] = reg
    rows = []
    for name in ("low", "mid", "high", "ALL"):
        d = dev if name == "ALL" else dev[dev["regime"] == name]
        x = d["SPX_ret"]; nxt = d["next_ret"].dropna()
        se = np.sqrt(_nw_cov((nxt - nxt.mean()).values[:, None], 5)[0, 0] / len(nxt))
        rows.append({"regime": name, "days": len(d), "corr_SLV_SPX": d["ret"].corr(x), "corr_GLD_SPX": d["GLD_ret"].corr(x),
                     "beta_SLV": d["ret"].cov(x) / x.var(), "beta_GLD": d["GLD_ret"].cov(x) / x.var(),
                     "SLV_next_ann_mean": nxt.mean() * 252, "t_stat": nxt.mean() / se})
    regime_tab = pd.DataFrame(rows).set_index("regime")
    rows = []
    for q in (0.05, 0.01):
        x = dev["SPX_ret"].values; thr = np.quantile(x, q); tail = np.where(x <= thr, x, 0.0)
        X = np.column_stack([np.ones(len(x)), x, tail])
        for name, col in (("SLV", "ret"), ("GLD", "GLD_ret")):
            b, Vc = _ols_hac(dev[col].values, X)
            c = np.array([0, 1, 1]); tot = c @ b; zt = tot / sqrt(c @ Vc @ c); z1 = b[1] / sqrt(Vc[1, 1])
            verdict = ("safe haven (total<0, significant)" if zt < -1.96 else
                       "no haven (total>0, significant)" if zt > 1.96 else "total effect not different from zero")
            rows.append({"q": q, "asset": name, "b1": b[1], "z_b1": z1, "b1_plus_b2": tot, "z_total": zt, "verdict": verdict})
    return regime_tab, pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ E2
RULES = {"S1 cash when VIX high":            lambda d: 1.0 - d["vix_high"],
         "S2 short when VIX high":           lambda d: 1.0 - 2.0 * d["vix_high"],
         "S3 long only when VIX high":       lambda d: d["vix_high"],
         "S4 cash 10d after bad S&P day":    lambda d: (d["bad_n_10"] == 0).astype(float),
         "S5 long only 10d after bad S&P day": lambda d: (d["bad_n_10"] > 0).astype(float)}


def e2_rules(ctx, trials):
    rows, wf_rets = [], {}
    for pname, rng in PERIODS.items():
        idx = window_index(ctx, rng)
        bh = buy_hold(ctx, rng); rows.append({"period": pname, "strategy": "buy and hold", **perf_metrics(bh),
                                              "avg_abs_pos": 1.0, "p_timing": np.nan, "matched_bh_sharpe": np.nan})
        if pname == "walk_forward": wf_rets["buy and hold"] = bh
        for name, fn in RULES.items():
            pos = fn(ctx.df).reindex(idx).fillna(0.0); r = net_returns(ctx, pos)
            tt = timing_test(ctx, pos)
            rows.append({"period": pname, "strategy": name, **perf_metrics(r), "avg_abs_pos": pos.abs().mean(),
                         "p_timing": tt["p_timing"], "matched_bh_sharpe": tt["matched_bh_sharpe"]})
            if pname == "walk_forward": wf_rets[name] = r
    trials["n"] += len(RULES)
    return pd.DataFrame(rows), wf_rets


# ------------------------------------------------------------------------------------------------ E3
def _sized(probs, ctx, sizing):
    lo = 0.0 if sizing == "long-only" else -1.0
    return np.clip((probs - ctx.thr) * ctx.k, lo, 1.0).fillna(0.0)


def e3_feature_groups(ctx, groups, models, trials, fit_fn=None, log=print):
    rows, probs_store = [], {}
    task = ctx.tasks["direction"]
    for pname, rng in PERIODS.items():
        for gname, cols in groups.items():
            for mn in models:
                log(f"  E3 {pname}: {gname} / {mn}")
                pr = run_walk_forward(ctx, mn, task, rng, cols=cols, fit_fn=fit_fn)
                probs_store[(pname, gname, mn)] = pr; auc = auc_of(ctx, pr, task)
                for sz in ("long-only", "long/short"):
                    pos = _sized(pr, ctx, sz); r = net_returns(ctx, pos); tt = timing_test(ctx, pos)
                    rows.append({"period": pname, "features": gname, "n_feat": len(cols), "model": mn, "sizing": sz, "auc": auc,
                                 **perf_metrics(r), "avg_abs_pos": pos.abs().mean(), "p_timing": tt["p_timing"],
                                 "matched_bh_sharpe": tt["matched_bh_sharpe"]})
    trials["n"] += len(groups) * len(models) * 2
    return pd.DataFrame(rows), probs_store


def select_config(e3_table):
    """Mechanical rule fixed in advance: the (features, model, sizing) with the highest VALIDATION Sharpe."""
    v = e3_table[e3_table["period"] == "validation"].reset_index(drop=True)
    best = v.loc[v["sharpe"].astype(float).idxmax()]
    return best["features"], best["model"], best["sizing"]


# ------------------------------------------------------------------------------------------------ E4
def e4_volatility(ctx, probs_store, sel, trials):
    ret = ctx.df["ret"]
    fc = {"realized21": V.realized(ret), "ewma": V.ewma(ret), "garch": V.garch(ret)}
    fwd = V.forward_realized(ret, 5)
    score_rows, size_rows, wf_rets = [], [], {}
    gname, mn, sz = sel
    for pname, rng in PERIODS.items():
        idx = window_index(ctx, rng)
        for name, f in fc.items():
            a = pd.concat([f.reindex(idx), fwd.reindex(idx)], axis=1).dropna(); a.columns = ["f", "fwd"]
            score_rows.append({"period": pname, "forecast": name, "n": len(a), "spearman_vs_next5d_vol": a["f"].corr(a["fwd"], method="spearman"),
                               "rmse_log": float(np.sqrt(np.mean((np.log(a["f"]) - np.log(a["fwd"])) ** 2)))})
        pr = probs_store[(pname, gname, mn)]
        sig = (pr > ctx.thr).astype(float) if sz == "long-only" else pd.Series(np.where(pr > ctx.thr, 1.0, -1.0), index=pr.index)
        sig = sig.where(pr.notna(), 0.0)
        cases = {"NN signal, no vol sizing": sig.reindex(idx).fillna(0.0)}
        for name, f in fc.items():
            size = (TARGET_VOL / f.reindex(idx)).clip(upper=1.0).fillna(0.0)
            cases[f"buy and hold x vol-size ({name})"] = size
            cases[f"NN signal x vol-size ({name})"] = sig.reindex(idx).fillna(0.0) * size
        for name, pos in cases.items():
            r = net_returns(ctx, pos); tt = timing_test(ctx, pos)
            size_rows.append({"period": pname, "strategy": name, **perf_metrics(r), "avg_abs_pos": pos.abs().mean(), "p_timing": tt["p_timing"]})
            if pname == "walk_forward": wf_rets[name] = r
    trials["n"] += 7
    return pd.DataFrame(score_rows), pd.DataFrame(size_rows), wf_rets, fc
