"""Download SPY daily dividend-adjusted closes from Yahoo Finance into data/raw/spy.csv (a few seconds).

    pip install yfinance pandas
    python src/fetch.py
"""
from pathlib import Path

import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    d = yf.download("SPY", start="2004-06-01", end="2026-12-12", auto_adjust=True, progress=False)["Close"]
    d = d.squeeze().rename("SPY").round(4)
    (ROOT / "data" / "raw").mkdir(parents=True, exist_ok=True)
    d.to_frame().reset_index().rename(columns={"Date": "date"}).to_csv(ROOT / "data" / "raw" / "spy.csv", index=False)
    print(len(d), "days saved")
