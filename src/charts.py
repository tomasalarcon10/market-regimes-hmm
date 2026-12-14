"""README charts: PNG (kaleido) and interactive HTML."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go

import regimes as R

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "charts"
INK, MUTED, GRID = "#1F2430", "#5B6475", "#E3E7EE"
TEAL, ORANGE, RED, LIGHT = "#00798C", "#D9822B", "#B3412E", "#7FB8C2"
RC = [TEAL, ORANGE, RED]


def style(fig, title, subtitle=None, h=560, w=1000):
    t = f"<b>{title}</b>" + (f"<br><span style='font-size:13px;color:{MUTED}'>{subtitle}</span>" if subtitle else "")
    fig.update_layout(title=dict(text=t, x=0.01, xanchor="left", y=0.96), font=dict(family="Calibri, Carlito, Arial", size=14, color=INK),
                      paper_bgcolor="white", plot_bgcolor="white", height=h, width=w, margin=dict(l=70, r=30, t=100, b=60))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#B8BFCC", linecolor=GRID)
    return fig


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.write_html(OUT / f"{name}.html", include_plotlyjs="cdn")
    fig.write_image(OUT / f"{name}.png", scale=2)


def timeline(d, oos, reg):
    x, y, g = d["date"][oos], d["SPY"][oos].to_numpy(), reg["hmm"][oos]
    fig = go.Figure([go.Scatter(x=x, y=y, mode="lines", line=dict(color=GRID, width=1), showlegend=False, hoverinfo="skip")])
    for k in range(3):
        sel = g == k
        fig.add_trace(go.Scatter(x=x[sel], y=y[sel], mode="markers", marker=dict(size=3, color=RC[k]), name=R.NAMES[k]))
    fig.update_yaxes(type="log", title="SPY, dividend-adjusted (log scale)")
    fig.update_layout(legend=dict(orientation="h", y=1.07))
    style(fig, "S&P 500 regimes found by the HMM, out of sample (2010-2026)", "Each day coloured by the regime the model assigned with data up to that day; refit every January")
    save(fig, "regime_timeline")


def crisis_prob(d, oos, prob):
    fig = go.Figure(go.Scatter(x=d["date"][oos], y=prob[oos, 2] * 100, mode="lines", line=dict(color=RED, width=1.4), fill="tozeroy", fillcolor="rgba(179,65,46,0.15)"))
    fig.update_yaxes(title="Filtered probability of the crisis regime (%)", range=[0, 100])
    style(fig, "When did the HMM say 'crisis'?", "Probability of the high-volatility state given returns up to each day", h=420)
    save(fig, "crisis_probability")


def features3d(d, oos, reg):
    idx = np.where(oos)[0][::3]
    g = reg["hmm"][idx]
    fig = go.Figure([go.Scatter3d(x=d["ret21"].to_numpy()[idx][g == k] * 100, y=d["vol21"].to_numpy()[idx][g == k] * 100, z=d["dd"].to_numpy()[idx][g == k] * 100,
                                  mode="markers", marker=dict(size=3, color=RC[k], opacity=0.75), name=R.NAMES[k]) for k in range(3)])
    fig.update_layout(scene=dict(xaxis_title="21-day return (%)", yaxis_title="21-day volatility (%)", zaxis_title="Drawdown (%)", camera=dict(eye=dict(x=1.45, y=-1.45, z=0.6)), aspectmode="cube"),
                      legend=dict(orientation="h", y=1.02))
    style(fig, "The k-means feature space, coloured by the HMM regime", "Return, volatility and drawdown over the trailing month, every third trading day 2010-2026", h=700)
    save(fig, "features_3d")


def equity(curves, d, oos, out):
    x = d["date"][oos]
    cols = {"Buy and hold SPY": INK, "Gaussian HMM": TEAL, "k-means (return, vol, drawdown)": ORANGE, "Wasserstein k-means": "#4B6FB5"}
    fig = go.Figure()
    for k, eq in curves.items():
        s = out["strategies"][k if k.startswith("Buy") else f"{k}: 1 / 0.5 / 0 (base)"]
        fig.add_trace(go.Scatter(x=x, y=eq, mode="lines", line=dict(color=cols[k], width=2.2 if k.startswith("Buy") else 1.8),
                                 name=f"{k}  (CAGR {s['cagr'] * 100:.1f}%, max DD {s['max_dd'] * 100:.0f}%)"))
    fig.update_yaxes(type="log", title="Growth of 1 (log scale)")
    fig.update_layout(legend=dict(orientation="v", x=0.01, y=0.98, bgcolor="rgba(255,255,255,0.8)"))
    style(fig, "Regime strategies vs buy and hold, 2010-2026",
          "100% in SPY in bull, 50% in bear, 0% in crisis (cash at zero), next-day execution, 5 bp per change")
    save(fig, "equity_curves")


def next_vol(out):
    fig = go.Figure()
    for k in range(3):
        fig.add_trace(go.Bar(x=[out["methods"][m]["name"] for m in ("hmm", "km", "wk")], y=[out["methods"][m]["regimes"][k]["next21_vol"] * 100 for m in ("hmm", "km", "wk")],
                             name=R.NAMES[k], marker_color=RC[k], text=[f"{out['methods'][m]['regimes'][k]['next21_vol'] * 100:.0f}%" for m in ("hmm", "km", "wk")], textposition="outside"))
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.07))
    fig.update_yaxes(title="Realized volatility over the next 21 days (%)")
    style(fig, "Do the regimes tell you something about the next month?", "Average annualized volatility of SPY in the 21 trading days after each day, by the regime assigned that day", h=480)
    save(fig, "next_month_vol")


def all_charts(d, oos, reg, prob, curves, out):
    timeline(d, oos, reg); crisis_prob(d, oos, prob); features3d(d, oos, reg); equity(curves, d, oos, out); next_vol(out)
