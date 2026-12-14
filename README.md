# Market Regime Detection: HMM vs Clustering

**Is the market in a bull, bear or crisis regime, and does knowing it help an investor?** This project labels every trading day of the S&P 500 (SPY) with three methods:

1. a three-state Gaussian hidden Markov model (HMM) on daily returns;
2. k-means on trailing one-month return, volatility and drawdown;
3. Wasserstein k-means (WK-means) on the distribution of the last month's returns.

It then runs a strategy that holds more or less SPY depending on the regime. Everything is walk-forward:

- each model is refit every January on data before that year;
- each day is labelled with information up to that day only;
- the strategy trades the next day.

The test period is 2010 to 2026.

All numbers come from `outputs/metrics.json`.

![HMM regimes](outputs/charts/regime_timeline.png)

## Answer

The test period runs from 4 January 2010 to 11 December 2026 (4,262 trading days).

1. **The regimes are real, and they tell you about next month's risk.**
   - In every method, the volatility over the next 21 days rises from regime to regime.
   - For the HMM it is 11.5% after a bull day, 16.5% after a bear day and 30.6% after a crisis day.
   - Volatility is persistent, so knowing today's state is useful for sizing risk.
2. **They tell you little about next month's return, and that is why timing is hard.**
   - The month after a crisis day has, on average, the highest return of the three: +2.9% for the HMM and +9.7% for WK-means. Crashes are followed by sharp rebounds.
   - A strategy that steps out in a crisis therefore misses part of the recovery.
3. **Every regime strategy cuts the worst loss; most give up return.**
   - With 100% in SPY in bull, 50% in bear and 0% in crisis, the maximum drawdown is 14.9% to 22.1%, against 33.7% for buy and hold.
   - The annual return is 7.1% to 12.1%, against 13.5%.
   - Only Wasserstein k-means improves the risk-adjusted result: Sharpe 0.95 vs 0.82, and Calmar 0.70 vs 0.40.
4. **The HMM is the fastest alarm but the noisiest.**
   - In the COVID crash it flagged a crisis on 25 February 2020, 4 trading days after the peak, with SPY down 7.6%.
   - The clustering methods took 13 to 15 days, with SPY already down 19%.
   - The HMM also flips state often. It changes weight 20.5 times a year, and its average stretch in a state is 6 to 16 days, although the fitted model expects 22 to 34. Big up days trigger it too: its 2018 crisis flag came on 26 December 2018, the day of a sharp rally.
5. **The methods disagree more than they agree.**
   - The adjusted Rand index between the HMM and the two clustering methods is 0.19 and 0.25.
   - Between k-means and WK-means it is 0.57.
   - The HMM puts 41% of days in its middle state. The clustering methods call 81% to 83% of days "bull" and put about 1% in crisis.
6. **Today.** On 11 December 2026, with SPY 9.5% below its high, all three methods say "Bear". The HMM gives that state an 89% probability.

| Strategy (SPY share in bull / bear / crisis) | CAGR | Volatility | Sharpe | Max drawdown | Calmar | Avg. share in SPY | Weight changes per year |
|---|---|---|---|---|---|---|---|
| Buy and hold SPY | 13.5% | 17.1% | 0.82 | -33.7% | 0.40 | 100% | 0.0 |
| Gaussian HMM: 1 / 0.5 / 0 (base) | 7.1% | 10.1% | 0.73 | -14.9% | 0.48 | 75% | 20.5 |
| Gaussian HMM: 1 / 1 / 0 (exit only in crisis) | 10.8% | 14.6% | 0.78 | -23.5% | 0.46 | 96% | 3.4 |
| Gaussian HMM: 1 / 0 / 0 (invested only in bull) | 3.1% | 8.0% | 0.42 | -21.5% | 0.14 | 55% | 17.1 |
| k-means: 1 / 0.5 / 0 (base) | 10.5% | 13.2% | 0.82 | -22.1% | 0.48 | 91% | 5.6 |
| k-means: 1 / 1 / 0 (exit only in crisis) | 12.6% | 15.7% | 0.83 | -24.5% | 0.51 | 99% | 0.8 |
| k-means: 1 / 0 / 0 (invested only in bull) | 8.3% | 12.2% | 0.71 | -22.0% | 0.37 | 83% | 4.8 |
| Wasserstein k-means: 1 / 0.5 / 0 (base) | 12.1% | 12.9% | 0.95 | -17.2% | 0.70 | 90% | 4.1 |
| Wasserstein k-means: 1 / 1 / 0 (exit only in crisis) | 13.3% | 16.0% | 0.86 | -24.5% | 0.54 | 99% | 0.1 |
| Wasserstein k-means: 1 / 0 / 0 (invested only in bull) | 10.5% | 11.6% | 0.92 | -16.5% | 0.64 | 81% | 4.0 |

![Equity curves](outputs/charts/equity_curves.png)

| Method | Regime | Share of days | Return in regime (ann.) | Volatility in regime (ann.) | Volatility next 21 days | Return next 21 days | Average spell (days) |
|---|---|---|---|---|---|---|---|
| Gaussian HMM | Bull | 55% | 21.8% | 8.2% | 11.5% | 0.7% | 16 |
| Gaussian HMM | Bear | 41% | 5.9% | 19.1% | 16.5% | 1.4% | 10 |
| Gaussian HMM | Crisis | 4% | -40.7% | 50.8% | 30.6% | 2.9% | 6 |
| k-means | Bull | 83% | 18.1% | 12.8% | 12.7% | 0.8% | 87 |
| k-means | Bear | 15% | -10.5% | 25.9% | 21.5% | 2.3% | 14 |
| k-means | Crisis | 1% | -67.3% | 65.8% | 37.9% | 4.9% | 8 |
| Wasserstein k-means | Bull | 81% | 15.0% | 12.3% | 12.4% | 0.9% | 102 |
| Wasserstein k-means | Bear | 18% | 4.3% | 27.1% | 22.2% | 1.6% | 22 |
| Wasserstein k-means | Crisis | 1% | -42.5% | 75.5% | 42.2% | 9.7% | 29 |

![Next-month volatility by regime](outputs/charts/next_month_vol.png)

![Crisis probability](outputs/charts/crisis_probability.png)

![Feature space](outputs/charts/features_3d.png)

## Method

- **Data.** SPY daily dividend-adjusted closes from Yahoo Finance, 2 June 2004 to 11 December 2026. Daily log returns.
- **Gaussian HMM.**
  - Three hidden states with a Gaussian return in each. It is fitted by expectation-maximization (hmmlearn) from five starting points, keeping the best likelihood.
  - States are ordered by variance and named Bull, Bear and Crisis. In the latest fit the daily volatilities annualize to 8%, 19% and 52%.
  - Each day's regime is the most likely state under the forward filter: the probability given returns up to that day. The smoothed probabilities would use future data.
- **k-means.** Three clusters on standardized trailing 21-day return, 21-day volatility and drawdown from the running high. Clusters are ordered by centroid volatility. Each day is assigned to the nearest centroid.
- **Wasserstein k-means** (Horvath, Issa and Muguruza, 2021).
  - Each day is represented by the sorted returns of its trailing 21-day window, which is the empirical quantile function. Squared Euclidean distance between two sorted windows is then 21 times the squared 2-Wasserstein distance between the two return distributions. The centroid of sorted windows is their Wasserstein barycenter.
  - So k-means on sorted windows is exactly WK-means with p = 2.
  - Clusters are ordered by the dispersion of their centroid.
- **Walk-forward.** For each year from 2010 to 2026, all three models are fitted on data up to 31 December of the previous year and then applied to that year.
- **Strategy.**
  - The share in SPY for day t+1 is set by the regime at the close of day t. The rest is in cash earning zero.
  - Every change in weight costs 5 basis points.
  - The base allocation (100% / 50% / 0%) was fixed before looking at results, and two alternatives are reported alongside it.

## Checks

- `tests/test_regimes.py` (pytest, 7 tests):
  - the HMM recovers the volatilities and states of a simulated three-regime series;
  - the forward filter equals hmmlearn's posterior at the last observation;
  - the filter at day t does not change when later data change;
  - sorted windows give the Wasserstein distance (against SciPy);
  - the backtest trades the day after the signal;
  - the statistics are correct on a known series;
  - the headline claims match `outputs/metrics.json`.
- `tests/parity_test.js` (Node + Playwright) checks that `app/engine.js` reproduces, from the exported model parameters:
  - every out-of-sample regime of all three methods;
  - the HMM filtered probabilities;
  - 27 backtests (13,260 values, worst gap 5.0e-13).

  It then opens the built page in Chromium, changes method and allocation, and checks the CAGR shown.

## Limits

- **Cash earns zero.** Treasury bills paid several percent in parts of the test period, so all three timing strategies are understated against buy and hold. A cash rate would raise mostly the HMM, which holds the most cash.
- **One index, one test period.** The 2008 crisis is in the training data but not in the test period.
- **The names are a convention.** Regimes are ordered by volatility, and the labels follow that order. The HMM's "Bear" state has a positive average return (5.9% a year). It is better read as "volatile" than as "falling".
- **Coarse crisis clusters.** The clustering methods put only about 1% of days in crisis, so their crisis statistics rest on few days.
- This is research on past data, not investment advice.

## Run it

```bash
pip install -r requirements.txt
python src/fetch.py               # SPY prices into data/raw (not committed)
python src/run.py                 # walk-forward fits, metrics, charts, app (under a minute)
python -m pytest -q tests
python -m playwright install chromium && node tests/parity_test.js
```

The interactive app is `outputs/regimes.html`, a single file that you open in a browser. It lets you:

- pick a method and see SPY coloured by regime;
- set how much to hold in each regime and the trading cost;
- compare the strategy with buy and hold.

| Path | What it holds |
|---|---|
| `src/fetch.py` | Yahoo Finance download |
| `src/regimes.py` | Features, HMM fit and forward filter, k-means, WK-means, walk-forward, backtest, statistics |
| `src/run.py` | Pipeline, metrics, app build |
| `src/charts.py` | Plotly charts (PNG and HTML in `outputs/charts`) |
| `app/engine.js`, `app/index.html` | JavaScript twin of the filter, assignment and backtest, and the app page |
| `outputs/` | Metrics, app data with every fitted model, app, charts |

## Development process and use of AI

I built this with Claude (Anthropic) as a pair programmer. I chose the question, the three methods and the strategy rules. Claude helped write:

- the walk-forward pipeline;
- the JavaScript twin and the tests;
- the charts.

Several results changed how the work was presented:

- **Filtered probabilities.** The forward filter is used instead of smoothed probabilities, which would leak the future into the strategy.
- **Episode matching.** Crisis flags are matched to market peaks only within 120 trading days, so that a flag in 2020 is not credited to the 2018 sell-off.
- **Regime labels.** They are explained as volatility-ordered, after the HMM's "Bear" state turned out to have a positive average return.

## Sources

- SPY prices: Yahoo Finance via yfinance, https://github.com/ranaroussi/yfinance
- Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. Econometrica 57(2).
- Ang, A. and Bekaert, G. (2002). Regime switches in interest rates. Journal of Business and Economic Statistics 20(2).
- Horvath, B., Issa, Z. and Muguruza, A. (2021). Clustering market regimes using the Wasserstein distance. arXiv:2110.11848.
- hmmlearn documentation: https://hmmlearn.readthedocs.io
