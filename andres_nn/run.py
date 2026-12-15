"""Run everything:  python -m andres_nn.run [--device auto] [--seeds 3] [--models dlinear gru] [--skip-nn]"""
from __future__ import annotations
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import data as D
from . import experiments as E
from .engine import Ctx


def md_table(df: pd.DataFrame, floatfmt="{:.3f}") -> str:
    d = df.reset_index() if df.index.name or isinstance(df.index, pd.MultiIndex) else df
    cols = list(d.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in d.iterrows():
        cells = []
        for v in row:
            cells.append(floatfmt.format(v) if isinstance(v, (float, np.floating)) and not pd.isna(v) else ("" if pd.isna(v) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def flag(table, bar, bh):
    """Add: beats buy-and-hold Sharpe in the same period? significant after multiple-testing correction?"""
    t = table.copy()
    t["beats_bh_sharpe"] = [bool(s > bh[p]) for s, p in zip(t["sharpe"], t["period"])]
    t["significant"] = t["p_timing"].lt(bar)
    return t


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto"); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=30); ap.add_argument("--models", nargs="+", default=["dlinear", "gru"])
    ap.add_argument("--outdir", default="andres_nn/results"); ap.add_argument("--raw", default="andres_nn/data/raw")
    ap.add_argument("--processed", default="andres_nn/data/processed"); ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--skip-nn", action="store_true", help="only the rule-based and descriptive parts (no torch training)")
    a = ap.parse_args(argv)
    t0 = time.time(); out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)

    device = a.device
    if device == "auto":
        try:
            import torch; device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    df, cols, consts = D.assemble(a.raw, a.processed, refresh=a.refresh)
    ctx = Ctx(df, cols, device=device, seeds=a.seeds, max_epochs=a.max_epochs)
    trials = {"n": E.PRIOR_TRIALS}
    print(f"data {df.index.min().date()} to {df.index.max().date()}, {len(df)} rows, {len(cols)} features, device={device}")

    print("E1 descriptive"); e1a, e1b = E.e1_descriptive(ctx)
    print("E2 rule strategies"); e2, e2_rets = E.e2_rules(ctx, trials)
    e3 = e4a = e4b = None; sel = None; e4_rets = {}
    if not a.skip_nn:
        print("E3 feature groups (this is the slow part)")
        e3, probs = E.e3_feature_groups(ctx, D.feature_groups(cols), a.models, trials)
        sel = E.select_config(e3); print("validation-selected config:", sel)
        print("E4 volatility sizing"); e4a, e4b, e4_rets, _ = E.e4_volatility(ctx, probs, sel, trials)
    bar = 0.05 / trials["n"]

    e1a.round(4).to_csv(out / "e1_regime_stats.csv"); e1b.round(4).to_csv(out / "e1_tail_test.csv", index=False)
    bh = e2[e2["strategy"] == "buy and hold"].set_index("period")["sharpe"]
    e2f = flag(e2, bar, bh); e2f.round(4).to_csv(out / "e2_rules.csv", index=False)
    if e3 is not None:
        e3f = flag(e3, bar, bh); e3f.round(4).to_csv(out / "e3_feature_groups.csv", index=False)
        e4a.round(4).to_csv(out / "e4_vol_forecast_scores.csv", index=False)
        e4bf = flag(e4b, bar, bh); e4bf.round(4).to_csv(out / "e4_vol_sizing.csv", index=False)
    wf = {**{k: v for k, v in e2_rets.items()}, **{f"E4: {k}": v for k, v in e4_rets.items()}}
    pd.DataFrame(wf).to_csv(out / "daily_returns_walk_forward.csv", index_label="date")

    # figures
    fig, ax = plt.subplots(figsize=(6, 3.5)); w = 0.35; xs = np.arange(len(e1a))
    ax.bar(xs - w / 2, e1a["corr_SLV_SPX"], w, label="SLV"); ax.bar(xs + w / 2, e1a["corr_GLD_SPX"], w, label="GLD")
    ax.set_xticks(xs); ax.set_xticklabels(e1a.index); ax.set_ylabel("correlation with S&P 500 (daily)")
    ax.set_title("Correlation with the S&P 500 by VIX regime (2007-2019)"); ax.legend(); plt.tight_layout()
    plt.savefig(out / "fig_regime_correlation.png", dpi=200); plt.close()
    show = {k: v for k, v in wf.items() if k in ("buy and hold", "E4: NN signal, no vol sizing", "E4: buy and hold x vol-size (garch)",
                                                 "E4: NN signal x vol-size (garch)")} or {"buy and hold": wf["buy and hold"]}
    fig, ax = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for k, r in show.items():
        eq = (1 + r).cumprod(); eq.plot(ax=ax[0], label=k); (eq / eq.cummax() - 1).plot(ax=ax[1])
    ax[0].legend(fontsize=7); ax[0].set_ylabel("growth of $1 (net of costs)"); ax[1].set_ylabel("drawdown")
    ax[0].set_title("Walk-forward 2020-2023"); plt.tight_layout(); plt.savefig(out / "fig_walk_forward.png", dpi=200); plt.close()

    # RESULTS.md (numbers only: interpretation is done separately)
    L = ["# Results of the automatic run", "",
         f"Data: {df.index.min().date()} to {df.index.max().date()} ({len(df)} rows, {len(cols)} features). Sealed test (2024+) never downloaded.",
         f"Splits: train to {D.TRAIN_END}; validation {D.VAL[0]} to {D.VAL[1]}; walk-forward {D.WF[0]} to {D.WF[1]}.",
         f"Execution: decide at close t, fill at open t+1, earn open t+1 to open t+2. Costs: 5 bps on turnover; short borrow fee 0.5%/yr (assumption).",
         f"Frozen constants from training: {json.dumps(consts)}",
         f"Trials counted (prior ~{E.PRIOR_TRIALS} + this run): {trials['n']}. Bonferroni bar for p_timing: {bar:.5f}.",
         f"Device: {device}. Seeds per fit: {a.seeds}. Models: {a.models}.", "",
         "## E1. Do the articles' claims hold in our data? (2007-2019 only)", "", "### By VIX regime (cutoffs = training quartiles)", "", md_table(e1a),
         "", "### Baur-Lucey style tail test", "", md_table(e1b), "",
         "## E2. Rule-based regime strategies", "", md_table(e2f.drop(columns=["total_return"])), ""]
    if e3 is not None:
        L += ["## E3. Feature groups x model x sizing (direction task)", "", md_table(e3f.drop(columns=["total_return"])), "",
              f"Validation-selected configuration (highest validation Sharpe): {sel}", "",
              "## E4. Volatility forecasts and sizing", "", "### How well each forecast predicts the next 5-day realised volatility", "", md_table(e4a), "",
              "### Strategies", "", md_table(e4bf.drop(columns=["total_return"])), ""]
    L += ["## Notes", "- `significant` uses the circular-shift timing test with a multiple-testing bar; `beats_bh_sharpe` compares with buy-and-hold in the same period.",
          "- A result that beats buy-and-hold in one period but not the other is not evidence of an edge.", ""]
    (out / "RESULTS.md").write_text("\n".join(L))

    ds = Path(a.processed) / "slv_daily_dev.csv"
    manifest = {"git_commit": git_commit(), "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                "data_sha256": hashlib.sha256(ds.read_bytes()).hexdigest() if ds.exists() else None, "args": vars(a), "device": device,
                "trials": trials["n"], "bonferroni_bar": bar, "selected_config": list(sel) if sel else None,
                "elapsed_minutes": round((time.time() - t0) / 60, 1)}
    try:
        import torch; manifest["torch"] = torch.__version__
    except Exception:
        pass
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("done in", manifest["elapsed_minutes"], "min ->", out)


if __name__ == "__main__":
    main()
