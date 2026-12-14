import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import regimes as R  # noqa: E402


def synthetic(n=6000, seed=1):
    rng = np.random.default_rng(seed)
    sd = [0.005, 0.012, 0.03]
    A = np.array([[0.99, 0.009, 0.001], [0.02, 0.97, 0.01], [0.02, 0.05, 0.93]])
    s, states, x = 0, [], []
    for _ in range(n):
        s = rng.choice(3, p=A[s]); states.append(s); x.append(rng.normal(0, sd[s]))
    return np.array(x), np.array(states), sd


def test_hmm_recovers_known_regimes():
    x, states, sd = synthetic()
    p = R.fit_hmm(x, seeds=(0, 1))
    got = np.sqrt(p["var"]) / 100
    assert np.allclose(got, sd, rtol=0.2)
    acc = (R.filter_probs(p, x).argmax(1) == states).mean()
    assert acc > 0.85


def test_filter_matches_hmmlearn_at_last_day():
    from hmmlearn.hmm import GaussianHMM
    x, _, _ = synthetic(1500, seed=2)
    p = R.fit_hmm(x, seeds=(0,))
    m = GaussianHMM(n_components=3, covariance_type="full")
    m.startprob_, m.transmat_ = np.array(p["pi"]), np.array(p["A"])
    m.means_, m.covars_ = np.array(p["mu"]).reshape(-1, 1), np.array(p["var"]).reshape(-1, 1, 1)
    smoothed = m.predict_proba(x.reshape(-1, 1) * 100)
    assert np.allclose(R.filter_probs(p, x)[-1], smoothed[-1], atol=1e-8)   # filtered = smoothed at the last observation


def test_filter_uses_only_the_past():
    x, _, _ = synthetic(800, seed=3)
    p = R.fit_hmm(x, seeds=(0,))
    a, b = R.filter_probs(p, x), R.filter_probs(p, np.concatenate([x[:400], x[400:] * 5]))
    assert np.allclose(a[:400], b[:400])


def test_sorted_windows_give_wasserstein_distance():
    from scipy.stats import wasserstein_distance
    rng = np.random.default_rng(0)
    u, v = rng.normal(size=21), rng.normal(0, 2, size=21)
    # for equal-size samples the optimal transport plan matches order statistics, so sorting gives the Wasserstein distance
    assert np.mean(np.abs(np.sort(u) - np.sort(v))) == pytest.approx(wasserstein_distance(u, v))
    W = R.windows_sorted(np.concatenate([u, v]), [20, 41])
    assert np.allclose(W[0], np.sort(u)) and np.allclose(W[1], np.sort(v))


def test_backtest_trades_next_day():
    rs = np.array([0.01, -0.02, 0.03, 0.01])
    eq, ws = R.backtest(rs, np.array([0, 2, 2, 0]), [1.0, 0.5, 0.0], cost=0.0)
    assert ws.tolist() == [1.0, 1.0, 0.0, 0.0]
    assert eq[-1] == pytest.approx(1.01 * 0.98)


def test_stats_known_series():
    eq = np.array([1.1, 0.99, 1.21])
    s = R.stats(eq, np.ones(3), days_per_year=3)
    assert s["cagr"] == pytest.approx(0.21) and s["max_dd"] == pytest.approx(-0.1)


def test_headline_claims():
    m = json.loads((ROOT / "outputs" / "metrics.json").read_text())
    st = m["strategies"]
    bh = st["Buy and hold SPY"]
    for name in ("Gaussian HMM", "k-means (return, vol, drawdown)", "Wasserstein k-means"):
        assert st[f"{name}: 1 / 0.5 / 0 (base)"]["max_dd"] > bh["max_dd"]          # every regime strategy cuts the worst drawdown
        assert st[f"{name}: 1 / 0.5 / 0 (base)"]["cagr"] < bh["cagr"]              # and gives up return
    assert st["Wasserstein k-means: 1 / 0.5 / 0 (base)"]["sharpe"] > bh["sharpe"]
    for meth in m["methods"].values():
        v = [x["next21_vol"] for x in meth["regimes"]]
        assert v[0] < v[1] < v[2]
    assert m["episodes"]["COVID crash (peak 19 Feb 2020)"]["hmm"]["trading_days_after_peak"] < m["episodes"]["COVID crash (peak 19 Feb 2020)"]["wk"]["trading_days_after_peak"]
