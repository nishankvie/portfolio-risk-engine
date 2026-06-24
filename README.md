# Portfolio Risk Engine

A multi-asset portfolio risk and backtesting engine computing Value-at-Risk three ways, validating models via Kupiec backtesting, and decomposing portfolio risk across a globally diversified ETF universe.

![Dashboard](figures/dashboard_screenshot.png)
*Interactive Streamlit dashboard — distribution analysis, VaR breakdown, Kupiec backtesting, and portfolio risk decomposition.*

---

## Key findings

The analysis was run on a representative European robo-advisor's ETF universe — globally diversified equity and bond ETFs, EUR-based. Four conclusions from the results:

- **Non-normality is structural.** All 5 ETFs reject normality under the Jarque-Bera test (p < 0.001 in every case). Any risk model that assumes normally distributed returns is suspect by default on this book; tail risk measures should be preferred over parametric baselines.

- **Parametric VaR fails backtesting on 4 of 5 assets.** Under the Kupiec POF test at 99% confidence, parametric VaR is rejected for 4 of 5 ETFs. The one asset that passes is emerging markets equity — the holding intuition would call riskiest. Risk-class intuition does not predict model failure; backtesting is required.

- **Diversification is real but unevenly sourced.** The equal-weight portfolio's annualized volatility is 12.7% vs 15.8% if correlation is ignored — a 3.1 percentage-point reduction (figures as of the 2021-06-24 to 2026-06-22 window). Almost all of that benefit comes from a single near-zero-correlation pairing (global aggregate bonds × global all-world equity, correlation 0.05).

- **Equal weight hides where the risk sits.** Despite identical 20% weights, the lowest-contributing asset accounts for 7.8% of portfolio risk while the highest contributes 28.6% — a 3.7× gap on the same capital allocation. Weight is not risk.

---

## What it does

- Log-return distribution analysis and normality testing (skewness, kurtosis, Jarque-Bera)
- Value-at-Risk via three methods: historical simulation, parametric (normal), and Monte Carlo; plus CVaR / Expected Shortfall
- Kupiec POF backtesting for model validation at 95% and 99% confidence levels
- Multi-asset covariance and correlation estimation, with EUR conversion to isolate genuine asset correlation from shared currency movement
- Beta regression of each asset against the equity market proxy (OLS)
- Euler marginal risk decomposition: risk contribution per asset, summing exactly to portfolio volatility
- Interactive Streamlit dashboard presenting all results with formulas and stated assumptions

---

## Data integrity

Two issues were identified and corrected before any analysis. First, a ticker in the original universe resolved to the wrong asset class (a long-dated Treasury bond fund rather than the intended equity fund), caught via its anomalous correlation pattern with the rest of the portfolio. Second, four of the five ETFs are USD-denominated; without conversion, shared USD/EUR exchange-rate movement would inflate their apparent correlation with each other. All four were converted to EUR log returns before any covariance or correlation calculation.

---

## Methodology

The statistical methods — VaR (historical, parametric, Monte Carlo), Kupiec POF backtesting, covariance and correlation estimation, OLS beta regression, and Euler risk decomposition — were implemented from their underlying formulas rather than a packaged risk library, to demonstrate working understanding of the mathematics.

---

## How to run

Requires Python 3.10+.

```bash
git clone <repo-url>
cd portfolio-risk-engine
pip install -r requirements.txt

# Generate results (downloads data from Yahoo Finance — no API key required)
python compute_results.py

# Launch the dashboard
streamlit run dashboard.py
```

The dashboard runs at `http://localhost:8501` by default. `results.json` and the `figures/` folder are committed to the repository so the dashboard runs immediately after cloning, without needing to re-run `compute_results.py`.

---

## Tech stack

Python, pandas, numpy, scipy, statsmodels, matplotlib, Streamlit, yfinance.
