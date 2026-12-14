"""Whole pipeline: python src/run.py  (walk-forward fits take about half a minute)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score

import regimes as R

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
ALLOC = [1.0, 0.5, 0.0]
ALLOC_SETS = {"1 / 0.5 / 0 (base)": [1.0, 0.5, 0.0], "1 / 1 / 0 (exit only in crisis)": [1.0, 1.0, 0.0], "1 / 0 / 0 (invested only in bull)": [1.0, 0.0, 0.0]}
METHODS = {"hmm": "Gaussian HMM", "km": "k-means (return, vol, drawdown)", "wk": "Wasserstein k-means"}
EPISODES = {"COVID crash (peak 19 Feb 2020)": "2020-02-19", "2022 bear market (peak 3 Jan 2022)": "2022-01-03",
            "2018 Q4 sell-off (peak 20 Sep 2018)": "2018-09-20", "2015-16 slowdown (peak 20 Jul 2015)": "2015-07-20"}


def main():
    d = R.load()
    reg, prob, params = R.walk_forward(d)
    oos = (d["date"].dt.year >= R.FIRST_OOS).to_numpy()
    r = d["r"].to_numpy()
    rs = np.expm1(r)[oos]
    dates = d["date"][oos].dt.strftime("%Y-%m-%d").tolist()
    vol_next = (d["r"][::-1].rolling(R.WIN).std(ddof=0)[::-1].shift(-1) * math.sqrt(252)).to_numpy()   # realized vol over the next 21 days
    ret_next = (d["r"][::-1].rolling(R.WIN).sum()[::-1].shift(-1)).to_numpy()
    out = {"period": [dates[0], dates[-1]], "oos_days": int(oos.sum()), "methods": {}, "strategies": {}, "agreement_ari": {}, "episodes": {}}
    bh_eq, bh_w = R.backtest(rs, np.zeros(len(rs), int), [1.0, 1.0, 1.0])
    out["strategies"]["Buy and hold SPY"] = R.stats(bh_eq, bh_w)
    curves = {"Buy and hold SPY": bh_eq}
    for m, name in METHODS.items():
        g = reg[m][oos]
        info = {"name": name, "share": (np.bincount(g, minlength=3) / len(g)).tolist(), "regimes": []}
        for k in range(3):
            sel = g == k
            x = r[oos][sel]
            vn, rn = vol_next[oos][sel], ret_next[oos][sel]
            info["regimes"].append({"label": R.NAMES[k], "days": int(sel.sum()), "ann_return": float(x.mean() * 252), "ann_vol": float(x.std() * math.sqrt(252)),
                                    "next21_vol": float(np.nanmean(vn)), "next21_return": float(np.nanmean(rn)),
                                    "avg_spell_days": float(sel.sum() / max(1, ((np.diff(sel.astype(int)) == 1).sum() + int(sel[0]))))})
        out["methods"][m] = info
        for lab, al in ALLOC_SETS.items():
            eq, ws = R.backtest(rs, g, al)
            out["strategies"][f"{name}: {lab}"] = R.stats(eq, ws)
            if al == ALLOC:
                curves[name] = eq
        for ep, peak in EPISODES.items():
            i0 = dates.index(peak)
            j = next((i for i in range(i0, len(g)) if g[i] == 2), None)
            dd_eq = d["dd"][oos].to_numpy()
            out["episodes"].setdefault(ep, {})[m] = None if j is None or j - i0 > 120 else {"date": dates[j], "trading_days_after_peak": j - i0, "spy_drawdown_then": float(dd_eq[j])}
    for a, b in (("hmm", "km"), ("hmm", "wk"), ("km", "wk")):
        out["agreement_ari"][f"{a}-{b}"] = float(adjusted_rand_score(reg[a][oos], reg[b][oos]))
    out["latest"] = {"date": dates[-1], **{m: R.NAMES[int(reg[m][oos][-1])] for m in reg}, "hmm_prob": prob[oos][-1].tolist(),
                     "spy_drawdown": float(d["dd"].iloc[-1])}
    out["hmm_params_latest"] = params["hmm"][max(params["hmm"])]
    out["hmm_expected_duration_days_latest"] = [1 / (1 - out["hmm_params_latest"]["A"][i][i]) for i in range(3)]
    OUT.mkdir(exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(out, indent=1))
    # app payload: everything the browser needs to redo the regimes and the backtests
    app = {"dates": d["date"].dt.strftime("%Y-%m-%d").tolist(), "close": d["SPY"].round(4).tolist(), "r": r.tolist(),
           "ret21": d["ret21"].fillna(0).tolist(), "vol21": d["vol21"].fillna(0).tolist(), "dd": d["dd"].tolist(),
           "first_oos": R.FIRST_OOS, "win": R.WIN, "params": {m: {str(y): v for y, v in params[m].items()} for m in params}}
    (OUT / "app_data.json").write_text(json.dumps(app, separators=(",", ":")))
    parity = {"regimes": {m: reg[m][oos].tolist() for m in reg}, "prob_hmm": prob[oos].round(12).tolist()[::50], "prob_stride": 50,
              "backtests": [{"method": m, "alloc": al, "cost": c, "stats": R.stats(*R.backtest(rs, reg[m][oos], al, c))}
                            for m in reg for al in ([1, 0.5, 0], [1, 1, 0], [0.8, 0.3, 0.1]) for c in (0.0, 0.0005, 0.002)]}
    (OUT / "parity_cases.json").write_text(json.dumps(parity))
    import charts
    charts.all_charts(d, oos, reg, prob, curves, out)
    html = (ROOT / "app" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "app" / "engine.js").read_text(encoding="utf-8")
    html = html.replace("/*ENGINE_JS*/", js).replace("/*DATA*/null", json.dumps(app, separators=(",", ":")))
    (OUT / "regimes.html").write_text(html, encoding="utf-8")
    for k, v in out["strategies"].items():
        print(f"{k:55s} cagr {v['cagr']:.3f} vol {v['vol']:.3f} sharpe {v['sharpe']:.2f} mdd {v['max_dd']:.3f} sw {v['switches_per_year']:.1f}")
    print(json.dumps(out["agreement_ari"]), json.dumps(out["episodes"], indent=0))


if __name__ == "__main__":
    main()
