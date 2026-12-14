"""Market regimes on the S&P 500 (SPY): Gaussian HMM, k-means on return/volatility/drawdown, and Wasserstein k-means on
the distribution of recent returns. Every model is refit at the start of each year on data before that year and applied
day by day with information up to that day only (walk-forward), so the strategy never sees the future.

app/engine.js repeats filter_probs(), assign(), backtest() and stats(); tests/parity_test.js checks they agree.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WIN = 21
NAMES = ["Bull", "Bear", "Crisis"]   # states ordered by volatility, low to high
FIRST_OOS = 2010


def load():
    d = pd.read_csv(ROOT / "data" / "raw" / "spy.csv", parse_dates=["date"]).dropna()
    d["r"] = np.log(d["SPY"]).diff()
    d = d.dropna().reset_index(drop=True)
    r = d["r"].to_numpy()
    s = pd.Series(r)
    d["ret21"] = s.rolling(WIN).sum().to_numpy()
    d["vol21"] = (s.rolling(WIN).std(ddof=0) * math.sqrt(252)).to_numpy()
    d["dd"] = (d["SPY"] / d["SPY"].cummax() - 1).to_numpy()
    return d


# ---------- HMM ----------
def fit_hmm(x, seeds=(0, 1, 2, 3, 4)):
    from hmmlearn.hmm import GaussianHMM
    best = None
    for sd in seeds:
        m = GaussianHMM(n_components=3, covariance_type="full", n_iter=300, tol=1e-6, random_state=sd)
        m.fit(x.reshape(-1, 1) * 100)
        ll = m.score(x.reshape(-1, 1) * 100)
        if best is None or ll > best[0]:
            best = (ll, m)
    m = best[1]
    order = np.argsort(m.covars_.reshape(-1))            # low to high variance
    return {"pi": m.startprob_[order].tolist(), "A": m.transmat_[np.ix_(order, order)].tolist(),
            "mu": m.means_.reshape(-1)[order].tolist(), "var": m.covars_.reshape(-1)[order].tolist(), "loglik": float(best[0])}


def filter_probs(p, x):
    """Forward filter: P(state_t | returns up to t). x in daily log returns; the model works in percent."""
    pi, A, mu, var = p["pi"], p["A"], p["mu"], p["var"]
    out = np.zeros((len(x), 3))
    a = list(pi)
    for t, xt in enumerate(x):
        y = xt * 100
        if t > 0:
            a = [sum(a[i] * A[i][j] for i in range(3)) for j in range(3)]
        a = [a[j] * math.exp(-0.5 * (y - mu[j]) ** 2 / var[j]) / math.sqrt(2 * math.pi * var[j]) for j in range(3)]
        s = sum(a)
        a = [v / s for v in a]
        out[t] = a
    return out


# ---------- k-means and WK-means ----------
def kmeans(X, k=3, seed=0):
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=k, n_init=20, random_state=seed).fit(X).cluster_centers_


def assign(X, C):
    d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    return d.argmin(1)


def feat_km(d, idx, mean=None, sd=None):
    F = d.loc[idx, ["ret21", "vol21", "dd"]].to_numpy()
    if mean is None:
        mean, sd = F.mean(0), F.std(0)
    return (F - mean) / sd, mean, sd


def windows_sorted(r, idx):
    """Sorted trailing 21-day return windows: the empirical quantile function, so squared Euclidean distance between
    rows is 21 times the squared 2-Wasserstein distance and the k-means centroid is the Wasserstein barycenter."""
    return np.array([np.sort(r[i - WIN + 1:i + 1]) for i in idx])


def order_by_vol(C, vol_of):
    o = np.argsort([vol_of(c) for c in C])
    return C[o]


# ---------- walk-forward ----------
def walk_forward(d):
    r = d["r"].to_numpy()
    years = sorted(d["date"].dt.year.unique())
    hmm_p, km_c, wk_c = {}, {}, {}
    n = len(d)
    reg = {m: np.full(n, -1) for m in ("hmm", "km", "wk")}
    prob = np.zeros((n, 3))
    valid = np.arange(n) >= WIN - 1 + 0
    for y in [y for y in years if y >= FIRST_OOS]:
        tr = np.where((d["date"].dt.year < y).to_numpy())[0]
        te = np.where((d["date"].dt.year == y).to_numpy())[0]
        p = fit_hmm(r[tr])
        hmm_p[y] = p
        f = filter_probs(p, r[: te[-1] + 1])
        prob[te] = f[te]
        reg["hmm"][te] = f[te].argmax(1)
        trk = tr[tr >= WIN]
        X, mean, sd = feat_km(d, trk)
        C = order_by_vol(kmeans(X), lambda c: c[1])
        km_c[y] = {"C": C.tolist(), "mean": mean.tolist(), "sd": sd.tolist()}
        reg["km"][te] = assign(feat_km(d, te, mean, sd)[0], C)
        W = windows_sorted(r, trk[::2])
        Cw = order_by_vol(kmeans(W), lambda c: c.std())
        wk_c[y] = Cw.tolist()
        reg["wk"][te] = assign(windows_sorted(r, te), Cw)
    _ = valid
    return reg, prob, {"hmm": hmm_p, "km": km_c, "wk": wk_c}


# ---------- strategy ----------
def backtest(r_simple, regime, alloc, cost=0.0005):
    """Weight for day t+1 is alloc[regime at close of t]; cash earns zero; cost is charged on every change of weight."""
    eq, w_prev, out, ws = 1.0, None, [], []
    for t in range(len(r_simple)):
        w = alloc[regime[t - 1]] if t > 0 else alloc[regime[0]]
        c = cost * abs(w - w_prev) if w_prev is not None else 0.0
        eq *= 1 + w * r_simple[t] - c
        out.append(eq); ws.append(w); w_prev = w
    return np.array(out), np.array(ws)


def stats(eq, ws, days_per_year=252):
    rets = np.diff(np.concatenate([[1.0], eq])) / np.concatenate([[1.0], eq[:-1]])
    yrs = len(eq) / days_per_year
    cagr = eq[-1] ** (1 / yrs) - 1
    vol = rets.std() * math.sqrt(days_per_year)
    peak = np.maximum.accumulate(eq)
    mdd = (eq / peak - 1).min()
    switches = int((np.abs(np.diff(ws)) > 1e-12).sum())
    return {"cagr": float(cagr), "vol": float(vol), "sharpe": float(rets.mean() / rets.std() * math.sqrt(days_per_year)) if rets.std() > 0 else 0.0,
            "max_dd": float(mdd), "calmar": float(cagr / -mdd) if mdd < 0 else None, "avg_weight": float(ws.mean()), "switches_per_year": switches / yrs,
            "final": float(eq[-1])}
