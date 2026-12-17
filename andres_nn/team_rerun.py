"""Re-run teammates' pipelines on pre-2024 data only, for the common-window comparison in Andres_SLV_NN_final.ipynb.

    python -m andres_nn.team_rerun            # writes andres_nn/reference/team_rerun/*

What it does (read-only with respect to the team repository):
* clones the PUBLIC team repo https://github.com/Tanulr/Finance_SLV at pinned commits into a temporary folder;
* runs each teammate's own code unchanged in logic, with every Yahoo download forced to end before 2024-01-01
  (sealed period) and their saved CSV snapshots (which contain 2024+ rows) NOT used;
* saves only daily returns / positions dated before 2024 (asserted) plus a log. Nothing is pushed anywhere.
"""
from __future__ import annotations
import json, os, re, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd

TEAM_REPO = "https://github.com/Tanulr/Finance_SLV"
COMMITS = {"slv-neural-network": "ef99e8f", "hmm_model": "805f0e3", "pairs_algo": "223ff87"}
SEALED = pd.Timestamp("2024-01-01")
OUT = Path(__file__).resolve().parent / "reference" / "team_rerun"


def _checkout(branch, workdir):
    d = Path(workdir) / branch
    subprocess.run(["git", "clone", "-q", "--branch", branch, TEAM_REPO, str(d)], check=True)
    subprocess.run(["git", "-C", str(d), "checkout", "-q", COMMITS[branch]], check=True)
    return d


def _notebook_code(path):
    nb = json.loads(Path(path).read_text())
    lines = []
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            for line in "".join(c["source"]).splitlines():
                lines.append("" if line.lstrip().startswith(("%", "!")) else line)   # drop shell / magic lines
            lines.append("")
    return "\n".join(lines)


def _guard_yfinance():
    """Patch yfinance.download so that no request can reach the sealed period."""
    import yfinance as yf
    real = yf.download
    def safe(*a, **k):
        end = pd.Timestamp(k.get("end") or SEALED)
        k["end"] = min(end, SEALED).strftime("%Y-%m-%d")
        out = real(*a, **k)
        assert out.index.max() < SEALED, "sealed-period data returned"
        return out
    yf.download = safe


def _exec(code, ns, cwd):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ns.setdefault("display", lambda *a, **k: None)
    old = os.getcwd(); os.chdir(cwd)
    try:
        exec(compile(code, "<teammate-notebook>", "exec"), ns)
    finally:
        os.chdir(old); plt.close("all")
    return ns


def _assert_pre2024(obj, name):
    idx = obj.index
    assert idx.max() < SEALED, f"{name}: contains sealed-period dates"
    return obj


def rerun_thanu(work, log):
    d = _checkout("slv-neural-network", work)
    cfg = json.loads((d / "config/experiment.json").read_text())
    log["thanu_original_config"] = {k: cfg[k] for k in ("start", "end_exclusive", "lockbox_start", "models", "seeds")}
    cfg["end_exclusive"] = "2024-01-01"            # never download the sealed period (original: to 2026-12-04)
    cfg["data_dir"] = "data/raw_pre2024"
    cfg["device"] = "cpu"
    (d / "config/experiment_pre2024.json").write_text(json.dumps(cfg, indent=2))
    env = {**os.environ, "PYTHONPATH": str(d)}
    t0 = time.time()
    for cmd in (["download"], ["run", "--output", "results/rerun_pre2024"]):
        subprocess.run([sys.executable, "-m", "slv_research", *cmd, "--config", "config/experiment_pre2024.json"],
                       cwd=d, env=env, check=True)
    log["thanu_minutes"] = round((time.time() - t0) / 60, 1)
    res = d / "results/rerun_pre2024"
    metrics = pd.read_csv(res / "metrics.csv"); metrics.to_csv(OUT / "thanu_metrics_rerun.csv", index=False)
    rows = []
    for f in sorted((res / "ledgers").glob("*.csv")):
        led = pd.read_csv(f)
        s = pd.Series(led["net_return"].values, index=pd.to_datetime(led["daily_exit_date"]), name=f.stem)
        rows.append(_assert_pre2024(s, f.stem))
    pd.concat(rows, axis=1).to_csv(OUT / "thanu_daily_net_returns.csv", index_label="exit_date")
    sel = metrics[metrics.model != "buy_hold"].loc[lambda m: m.groupby("horizon").validation_mse.idxmin().values]
    log["thanu_selected"] = sel[["horizon", "feature_set", "model"]].to_dict("records")


def rerun_hmm(work, log):
    d = _checkout("hmm_model", work)
    code = _notebook_code(d / "HMM.ipynb")
    run_dir = Path(work) / "hmm_run"; run_dir.mkdir()          # empty: no saved 2024+ snapshot is reused
    _guard_yfinance()
    t0 = time.time(); ns = _exec(code, {}, run_dir); log["hmm_minutes"] = round((time.time() - t0) / 60, 1)
    log["hmm_choice"] = {"n_states": ns["N_STATES"], "ma": ns["MA_LEN"], "threshold": ns["THRESHOLD"],
                         "target_vol": ns["TARGET_VOL"], "test_first": str(ns["test_idx"][0].date()),
                         "test_last": str(ns["test_idx"][-1].date())}
    pos = pd.DataFrame(ns["positions"]); daily = pd.DataFrame(ns["daily"])
    _assert_pre2024(pos, "hmm positions").to_csv(OUT / "hmm_positions_close_t.csv", index_label="date")
    _assert_pre2024(daily, "hmm daily").to_csv(OUT / "hmm_daily_returns_own_convention.csv", index_label="date")
    pd.DataFrame(ns["grid2"]).to_csv(OUT / "hmm_validation_grid2.csv", index=False)


def rerun_pairs(work, log):
    d = _checkout("pairs_algo", work)
    code = _notebook_code(d / "pairs.ipynb")
    part1, part2 = code.split("# Trading Frequency", 1)       # `daily` is overwritten by the trend section
    run_dir = Path(work) / "pairs_run"; run_dir.mkdir()        # empty: the committed CSV (runs to 2026) is NOT used
    _guard_yfinance()
    ns = _exec(part1, {}, run_dir)
    log["pairs_coint_p"] = float(ns["p_value"])
    held_w = ns["open_weights"].shift(1).loc[ns["daily"].index]          # weights earning open[d-1] -> open[d]
    out = pd.DataFrame({"pairs_gross": ns["daily"]["Pairs strategy"], "slv_open_to_open": ns["daily"]["SLV buy-and-hold"],
                        "w_SLV": held_w["SLV"], "w_GLD": held_w["GLD"], "gld_open_to_open":
                        ns["opens"]["GLD"].pct_change(fill_method=None).loc[ns["daily"].index]})
    ns = _exec("# Trading Frequency" + part2, ns, run_dir)
    out["trend_gross"] = ns["daily"]["Trend following"]; out["trend_pos"] = ns["holding_position"]
    _assert_pre2024(out, "pairs").to_csv(OUT / "pairs_daily.csv", index_label="date")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log = {"commits": COMMITS, "sealed_from": str(SEALED.date()), "started_utc": pd.Timestamp.utcnow().isoformat()}
    with tempfile.TemporaryDirectory() as work:
        for name, fn in (("pairs", rerun_pairs), ("hmm", rerun_hmm), ("thanu", rerun_thanu)):
            try:
                fn(work, log); log[f"{name}_status"] = "ok"
            except Exception as e:                              # report, never invent
                log[f"{name}_status"] = f"FAILED: {type(e).__name__}: {e}"
            print(name, log[f"{name}_status"], flush=True)
    (OUT / "rerun_log.json").write_text(json.dumps(log, indent=2, default=str))


if __name__ == "__main__":
    main()
