"""Integrity tests on SYNTHETIC data (no network).  Run:  python -m pytest -q andres_nn/tests
The key test corrupts every feature and label from a chosen date onward and checks that all earlier predictions are unchanged."""
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from andres_nn import data as D
from andres_nn import volatility as V


def synthetic_raw(seed=0, end="2026-06-30"):
    rng = np.random.default_rng(seed); idx = pd.bdate_range("2006-04-28", end)
    mkt = rng.normal(0.0003, 0.011, len(idx))
    def px(p0, beta): return p0 * np.exp(np.cumsum(beta * mkt + rng.normal(0, 0.009, len(idx))))
    c = px(20, 0.3)
    slv = pd.DataFrame({"open": c * (1 + rng.normal(0, 0.002, len(idx))), "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6}, index=idx)
    cross = pd.DataFrame({k: px(50, 0.2) for k in D.CROSS}, index=idx)
    cross["VIX"] = 15 + 400 * pd.Series(np.abs(mkt)).rolling(20).mean().fillna(0.01).values + rng.normal(0, 1, len(idx))
    cross["SPX"] = 3000 * np.exp(np.cumsum(mkt)); cross.loc[cross.index < "2010-12-01", "SIL"] = np.nan
    return slv, cross


def test_sealed_period_never_loaded():
    slv, cross = synthetic_raw()
    with tempfile.TemporaryDirectory() as t:
        raw = Path(t) / "raw"; raw.mkdir(); slv.to_csv(raw / "slv.csv"); cross.to_csv(raw / "cross.csv")
        df, cols, consts = D.assemble(str(raw), str(Path(t) / "proc"))
    assert df.index.max() < pd.Timestamp(D.TEST_START)
    assert "dist_52w_high" not in cols and "gsr" not in cols and "SIL_ret" not in cols
    assert all(c in cols for c in D.NEW_COLS)


def test_features_are_causal():
    slv, cross = synthetic_raw()
    T = pd.Timestamp("2018-06-01")                                   # after TRAIN_END so frozen constants are unaffected
    a, ca = D.build_features(slv, cross)
    s2, c2 = slv.copy(), cross.copy()
    m = int((s2.index >= T).sum())
    s2.loc[s2.index >= T] *= 1.5 + np.random.default_rng(1).random((m, 1))
    c2.loc[c2.index >= T] *= 2.0
    b, cb = D.build_features(s2, c2)
    assert ca == cb
    feats = [c for c in a.columns if c != "next_ret"]
    before = a.index < T
    pd.testing.assert_frame_equal(a.loc[before, feats], b.loc[before, feats])
    # next_ret uses open[t+1], open[t+2]: rows before T-3 must be identical as well
    ok = a.index < (T - pd.Timedelta(days=6))
    pd.testing.assert_series_equal(a.loc[ok, "next_ret"], b.loc[ok, "next_ret"])


def test_garch_and_ewma_are_causal():
    rng = np.random.default_rng(3); ret = pd.Series(rng.normal(0, 0.015, 1500), index=pd.bdate_range("2010-01-01", periods=1500))
    r2 = ret.copy(); r2.iloc[1000:] = rng.normal(0, 0.05, 500)
    for f in (V.ewma, V.garch):
        a, b = f(ret), f(r2)
        assert np.allclose(a.iloc[:1000].dropna().values, b.iloc[:1000].dropna().values)
    g = V.garch(ret).dropna(); assert (g > 0).all() and g.mean() < 1.0


def _ctx():
    torch = pytest.importorskip("torch")
    from andres_nn.engine import Ctx
    slv, cross = synthetic_raw()
    with tempfile.TemporaryDirectory() as t:
        raw = Path(t) / "raw"; raw.mkdir(); slv.to_csv(raw / "slv.csv"); cross.to_csv(raw / "cross.csv")
        df, cols, consts = D.assemble(str(raw), str(Path(t) / "proc"))
    return Ctx(df, cols, device="cpu", seeds=1, max_epochs=2)


def test_costs_and_shorts():
    ctx = _ctx()
    from andres_nn.engine import net_returns
    idx = ctx.dates[(ctx.dates >= "2018-01-01") & (ctx.dates <= "2018-03-01")]
    r1 = net_returns(ctx, pd.Series(1.0, index=idx)); raw = pd.Series(ctx.next_ret, index=ctx.dates).reindex(idx)
    assert abs((raw.iloc[0] - r1.iloc[0]) - ctx.cost_bps / 1e4) < 1e-12             # entry cost only on day one
    assert np.allclose(raw.iloc[1:].values, r1.iloc[1:].values)
    rs = net_returns(ctx, pd.Series(-1.0, index=idx))
    assert abs((-raw.iloc[1] - rs.iloc[1]) - ctx.short_fee / 252) < 1e-12              # daily borrow fee on a short


def test_no_leakage_in_walk_forward():
    """Corrupt every feature and label from date T onward: all predictions made before T must be identical."""
    ctx = _ctx(); import torch
    from andres_nn.engine import run_walk_forward
    class Dummy:                                    # deterministic stand-in for a trained model (tests the data plumbing)
        def __init__(s, b): s.b = b
        def __call__(s, x): return torch.tensor(s.b + 0.3 * x.numpy()[:, -1, :6].sum(1) / np.sqrt(6))
    def fake_fit(ctx_, name, F, Xtr, ytr, Xva, yva, seed):
        p = float(np.mean(ytr.numpy())); return Dummy(np.log(p / (1 - p)))
    task = ctx.tasks["direction"]; ev = np.where((ctx.dates >= D.VAL[0]) & (ctx.dates <= D.VAL[1]))[0]
    Ti = ev[0] + 63 * 4; T = ctx.dates[Ti]
    p1 = run_walk_forward(ctx, "gru", task, D.VAL, fit_fn=fake_fit)
    X0, y0 = ctx.df.copy(), task.y.copy(); rng = np.random.default_rng(5)
    cols = ctx.feat_cols
    ctx.df.iloc[Ti:, [ctx.df.columns.get_loc(c) for c in cols]] = rng.normal(size=(len(ctx.df) - Ti, len(cols)))
    task.y[Ti - ctx.H - 2:] = rng.integers(0, 2, len(task.y[Ti - ctx.H - 2:]))
    p2 = run_walk_forward(ctx, "gru", task, D.VAL, fit_fn=fake_fit)
    before = p1.index < T
    assert before.sum() > 100
    assert np.allclose(p1[before].dropna().values, p2[before].dropna().values)
    ctx.df.iloc[:, :] = X0.values; task.y[:] = y0
    ctx.df.iloc[Ti - 250:Ti - 150, [ctx.df.columns.get_loc(c) for c in cols]] += 5          # positive control: corrupt the PAST
    p3 = run_walk_forward(ctx, "gru", task, D.VAL, fit_fn=fake_fit)
    assert not np.allclose(p1[before].dropna().values, p3[before].dropna().values)


def test_models_forward_shapes():
    torch = pytest.importorskip("torch")
    from andres_nn.engine import MODELS
    x = torch.randn(8, 60, 30)
    for name, ctor in MODELS.items():
        assert tuple(ctor(30, 60)(x).shape) == (8,), name
