"""Models, labels, walk-forward engine, back-test and metrics (ported from the validated Colab notebook)."""
from __future__ import annotations
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


# ----------------------------------------------------------------------------------------------- models
class NLinearNet(nn.Module):
    def __init__(s, F, L, drop=0.2):
        super().__init__()
        s.w = nn.Parameter(torch.full((F, L), 1.0 / L)); s.drop = nn.Dropout(drop); s.head = nn.Linear(F, 1)
    def forward(s, x):
        last = x[:, -1:, :]
        out = torch.einsum("blf,fl->bf", x - last, s.w) + last.squeeze(1)
        return s.head(s.drop(out)).squeeze(-1)


class DLinearNet(nn.Module):
    def __init__(s, F, L, k=25, drop=0.2):
        super().__init__()
        s.k = k; s.drop = nn.Dropout(drop); s.head = nn.Linear(F, 1)
        s.w_t = nn.Parameter(torch.full((F, L), 1.0 / L)); s.w_s = nn.Parameter(torch.full((F, L), 1.0 / L))
    def forward(s, x):
        xt = x.transpose(1, 2); pad = (s.k - 1) // 2
        xp = torch.cat([xt[:, :, :1].repeat(1, 1, pad), xt, xt[:, :, -1:].repeat(1, 1, pad)], dim=2)
        trend = Fn.avg_pool1d(xp, kernel_size=s.k, stride=1)
        out = (trend * s.w_t).sum(-1) + ((xt - trend) * s.w_s).sum(-1)
        return s.head(s.drop(out)).squeeze(-1)


class RNNNet(nn.Module):
    def __init__(s, F, kind="lstm", hidden=32, drop=0.2):
        super().__init__()
        s.rnn = (nn.LSTM if kind == "lstm" else nn.GRU)(F, hidden, batch_first=True)
        s.drop = nn.Dropout(drop); s.head = nn.Linear(hidden, 1)
    def forward(s, x):
        o, _ = s.rnn(x)
        return s.head(s.drop(o[:, -1])).squeeze(-1)


MODELS = {"nlinear": lambda F, L: NLinearNet(F, L), "dlinear": lambda F, L: DLinearNet(F, L),
          "lstm": lambda F, L: RNNNet(F, "lstm"), "gru": lambda F, L: RNNNet(F, "gru")}


# ----------------------------------------------------------------------------------------------- context and labels
class Task:
    pass


class Ctx:
    """Everything the engine needs, built once from the dataset. No hidden globals."""
    def __init__(self, df, feat_cols, H=5, L=60, VB=10, PT=1.0, SL=1.0, FAST=50, SLOW=200, cost_bps=5.0,
                 short_fee=0.005, device="cpu", seeds=3, max_epochs=30, patience=5, bs=128, refit_days=63, thr=0.5, k=4.0):
        self.df, self.feat_cols = df, list(feat_cols)
        self.H, self.L, self.VB, self.PT, self.SL = H, L, VB, PT, SL
        self.cost_bps, self.short_fee, self.device = cost_bps, short_fee, device
        self.seeds, self.max_epochs, self.patience, self.bs, self.refit_days = seeds, max_epochs, patience, bs, refit_days
        self.thr, self.k = thr, k
        self.dates, self.n = df.index, len(df)
        self.close, self.opn = df["close"].values, df["open"].values
        self.next_ret = df["next_ret"].values
        self.side = (df["close"].rolling(FAST).mean() > df["close"].rolling(SLOW).mean()).values
        self.sigma = df["close"].pct_change().rolling(21).std().values
        self.tasks = {"direction": self._task("direction"), "meta": self._task("meta")}

    def X(self, cols=None):
        return self.df[list(cols) if cols is not None else self.feat_cols].values.astype(np.float32)

    def _task(self, name):
        n, H, VB = self.n, self.H, self.VB
        t = Task(); t.name = name
        t.y = np.full(n, np.nan); t.t1 = np.full(n, n + 10 ** 6); t.valid = np.zeros(n, bool)
        close, opn = self.close, self.opn
        if name == "direction":
            t.active = np.ones(n, bool)
            for i in range(n - H - 1):
                t.y[i] = float(opn[i + 1 + H] > opn[i + 1]); t.t1[i] = i + 1 + H; t.valid[i] = True
        else:
            t.active = self.side & ~np.isnan(self.sigma)
            for i in range(n - VB):
                if not t.active[i]:
                    continue
                w = self.sigma[i] * np.sqrt(VB)
                up, lo = opn[i + 1] * (1 + self.PT * w), opn[i + 1] * (1 - self.SL * w)
                path = close[i + 1:i + VB + 1]
                hu, hl = np.where(path >= up)[0], np.where(path <= lo)[0]
                fu = hu[0] if len(hu) else 10 ** 9; fl = hl[0] if len(hl) else 10 ** 9
                if fu < fl:   t.y[i], t.t1[i] = 1.0, i + 1 + fu
                elif fl < fu: t.y[i], t.t1[i] = 0.0, i + 1 + fl
                else:         t.y[i], t.t1[i] = float(path[-1] > opn[i + 1]), i + VB
                t.valid[i] = True
        return t


# ----------------------------------------------------------------------------------------------- training
def fit_one(ctx, name, F, Xtr, ytr, Xva, yva, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = MODELS[name](F, ctx.L).to(ctx.device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    lossf = nn.BCEWithLogitsLoss()
    best, bad, state = 1e9, 0, None
    for _ in range(ctx.max_epochs):
        model.train()
        perm = torch.randperm(len(Xtr), device=ctx.device)
        for b in range(0, len(perm), ctx.bs):
            ix = perm[b:b + ctx.bs]
            opt.zero_grad(); lossf(model(Xtr[ix]), ytr[ix]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(model(Xva), yva).item()
        if vl < best - 1e-4: best, bad, state = vl, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= ctx.patience: break
    model.load_state_dict(state); model.eval()
    return model


def run_walk_forward(ctx, model_name, task, eval_range, cols=None, fit_fn=None):
    """Expanding window. Each chunk of `refit_days` is predicted by a model trained only on samples whose label
    ended BEFORE the chunk starts (purged); the scaler uses only rows before the chunk. NaN = no prediction (flat)."""
    fit_fn = fit_fn or fit_one
    X = ctx.X(cols); n, L, dates = ctx.n, ctx.L, ctx.dates
    ev_all = np.where((dates >= eval_range[0]) & (dates <= eval_range[1]))[0]
    probs = pd.Series(np.nan, index=dates[ev_all]); gap = max(ctx.H, ctx.VB)
    for s in range(0, len(ev_all), ctx.refit_days):
        chunk = ev_all[s:s + ctx.refit_days]; first = chunk[0]
        sc = StandardScaler().fit(X[:first])
        Xs = np.clip(sc.transform(X), -5, 5).astype(np.float32)
        W = sliding_window_view(Xs, L, axis=0)
        get = lambda ix: torch.tensor(np.ascontiguousarray(W[ix - (L - 1)].transpose(0, 2, 1)), device=ctx.device)
        tr = np.where(task.valid & task.active & (task.t1 < first) & (np.arange(n) >= L - 1))[0]
        nv = max(int(0.15 * len(tr)), 20)
        fit_ix, va_ix = tr[:-(nv + gap)], tr[-nv:]
        ev = chunk[task.active[chunk] & (chunk >= L - 1)]
        if len(ev) == 0 or len(fit_ix) < 200:
            continue
        Xtr, Xva, Xev = get(fit_ix), get(va_ix), get(ev)
        ytr = torch.tensor(task.y[fit_ix], dtype=torch.float32, device=ctx.device)
        yva = torch.tensor(task.y[va_ix], dtype=torch.float32, device=ctx.device)
        ps = []
        for sd in range(ctx.seeds):
            m = fit_fn(ctx, model_name, X.shape[1], Xtr, ytr, Xva, yva, sd)
            with torch.no_grad():
                ps.append(torch.sigmoid(m(Xev)).cpu().numpy())
        probs.loc[dates[ev]] = np.mean(ps, axis=0)
    return probs


# ----------------------------------------------------------------------------------------------- back-test and metrics
def net_returns(ctx, pos: pd.Series, idx=None):
    """Position decided at close t earns open[t+1] -> open[t+2]. Costs: bps on turnover + borrow fee on short exposure."""
    idx = pos.index if idx is None else idx
    pos = pos.reindex(idx).fillna(0.0)
    nr = pd.Series(ctx.next_ret, index=ctx.dates).reindex(idx)
    turn = pos.diff().abs().fillna(pos.abs())
    cost = turn * ctx.cost_bps / 1e4 + pos.clip(upper=0).abs() * ctx.short_fee / 252
    return (pos * nr - cost).dropna()


def window_index(ctx, rng):
    return ctx.dates[(ctx.dates >= rng[0]) & (ctx.dates <= rng[1])]


def buy_hold(ctx, rng):
    return net_returns(ctx, pd.Series(1.0, index=window_index(ctx, rng)))


def perf_metrics(r, periods=252):
    r = r.dropna(); eq = (1 + r).cumprod()
    return {"ann_mean": r.mean() * periods, "ann_std": r.std() * np.sqrt(periods),
            "sharpe": r.mean() / r.std() * np.sqrt(periods) if r.std() > 0 else np.nan,
            "cagr": eq.iloc[-1] ** (periods / len(r)) - 1, "max_dd": (eq / eq.cummax() - 1).min(),
            "total_return": eq.iloc[-1] - 1}


def timing_test(ctx, pos: pd.Series, min_shift=21):
    """Circular-shift test: slide the position series against returns (same exposure and persistence, timing destroyed).
    p = share of shifts whose gross Sharpe is >= the real one. Also returns the exposure-matched buy-and-hold Sharpe."""
    nr = pd.Series(ctx.next_ret, index=ctx.dates).reindex(pos.index)
    ok = nr.notna().values; p, r = pos.values[ok], nr.values[ok]; N = len(p)
    sh = lambda g: g.mean() / g.std() * np.sqrt(252) if g.std() > 0 else np.nan
    actual = sh(p * r)
    null = np.array([sh(np.roll(p, s) * r) for s in range(min_shift, N - min_shift)])
    return {"gross_sharpe": actual, "matched_bh_sharpe": sh(p.mean() * r), "p_timing": float(np.nanmean(null >= actual))}


def auc_of(ctx, probs, task):
    ok = task.valid & task.active & ctx.dates.isin(probs.dropna().index)
    if ok.sum() > 10 and len(set(task.y[ok])) > 1:
        return roc_auc_score(task.y[ok], probs.reindex(ctx.dates[ok]).values)
    return np.nan
