import json
import os
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import yfinance as yf

# ── Load per-asset results computed by phase1to3_all_assets.py ────────────────

_here = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(_here, "all_asset_results.json")) as f:
    all_asset_results = json.load(f)

# ── Data loading ──────────────────────────────────────────────────────────────

tickers     = ["VWCE.DE", "EIMI.L", "AGGG.L", "IUSV", "WSML.L"]
usd_tickers = ["EIMI.L", "AGGG.L", "IUSV", "WSML.L"]

raw    = yf.download(tickers, period="5y", interval="1d")
prices = raw["Close"].dropna()

eurusd_raw = yf.download("EURUSD=X", period="5y", interval="1d")
eurusd = eurusd_raw["Close"].squeeze().reindex(prices.index).ffill()

for ticker in usd_tickers:
    prices[ticker] = prices[ticker] / eurusd

returns = np.log(prices / prices.shift(1)).dropna()

date_start  = str(prices.index.min().date())
date_end    = str(prices.index.max().date())
n_obs_multi = int(len(returns))

# ── Multi-asset: covariance, portfolio vol, diversification ───────────────────

weights     = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
cov_matrix  = returns.cov()
corr_matrix = returns.corr()

portfolio_variance   = float(weights.T @ cov_matrix.values @ weights)
portfolio_vol_daily  = float(np.sqrt(portfolio_variance))
portfolio_vol_annual = float(portfolio_vol_daily * np.sqrt(252))

naive_weighted_vol = float(sum(
    weights[i] * returns[t].std() * np.sqrt(252)
    for i, t in enumerate(returns.columns)
))
diversification_benefit = float(naive_weighted_vol - portfolio_vol_annual)

# ── Beta regression ───────────────────────────────────────────────────────────

market       = returns["VWCE.DE"]
beta_results = {}
for ticker in returns.columns:
    if ticker == "VWCE.DE":
        continue
    X     = sm.add_constant(market)
    model = sm.OLS(returns[ticker], X).fit()
    beta_results[ticker] = {
        "beta":      float(model.params["VWCE.DE"]),
        "alpha":     float(model.params["const"]),
        "r_squared": float(model.rsquared),
    }

# ── Risk decomposition ────────────────────────────────────────────────────────

sigma_p               = float(np.sqrt(portfolio_variance))
sigma_w               = cov_matrix.values @ weights
mcr                   = sigma_w / sigma_p
risk_contribution     = weights * mcr
risk_contribution_pct = risk_contribution / sigma_p * 100

risk_decomp = {}
for i, ticker in enumerate(returns.columns):
    risk_decomp[ticker] = {
        "weight_pct":            float(weights[i] * 100),
        "risk_contribution":     float(risk_contribution[i]),
        "risk_contribution_pct": float(risk_contribution_pct[i]),
        "rc_minus_weight":       float(risk_contribution_pct[i] - weights[i] * 100),
    }

# ── Assemble results dict ─────────────────────────────────────────────────────

results = {
    "meta": {
        "date_start":  date_start,
        "date_end":    date_end,
        "n_obs_multi": n_obs_multi,
        "tickers":     list(returns.columns),
    },
    "per_asset": all_asset_results,
    "multi_asset": {
        "correlation_matrix":      corr_matrix.to_dict(),
        "covariance_matrix":       cov_matrix.to_dict(),
        "weights":                 {t: float(w) for t, w in zip(returns.columns, weights)},
        "portfolio_variance":      float(portfolio_variance),
        "portfolio_vol_daily":     portfolio_vol_daily,
        "portfolio_vol_annual":    portfolio_vol_annual,
        "naive_weighted_vol":      naive_weighted_vol,
        "diversification_benefit": diversification_benefit,
    },
    "beta_regression":   beta_results,
    "risk_decomposition": risk_decomp,
}

# ── Save results.json ─────────────────────────────────────────────────────────

output_path = os.path.join(_here, "results.json")
with open(output_path, "w") as f:
    json.dump(results, f, indent=2)

# ── Save figures ──────────────────────────────────────────────────────────────

figures_dir = os.path.join(_here, "figures")
os.makedirs(figures_dir, exist_ok=True)

def ticker_safe(ticker):
    return ticker.replace(".", "_")

# Histogram + normal overlay — one per ticker
for ticker in returns.columns:
    r      = returns[ticker]
    mu_t   = float(r.mean())
    sig_t  = float(r.std())
    safe   = ticker_safe(ticker)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(r, bins=80, density=True, alpha=0.6, color="steelblue", label="Actual returns")
    x_range = np.linspace(r.min(), r.max(), 200)
    ax.plot(x_range, stats.norm.pdf(x_range, mu_t, sig_t), color="red", linewidth=2, label="Normal distribution")
    ax.axvline(x=0, color="black", linestyle="--", linewidth=0.8)
    ax.set_title(f"{ticker} — Daily Log Return Distribution")
    ax.set_xlabel("Log Return")
    ax.set_ylabel("Density")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, f"hist_{safe}.png"), dpi=150, bbox_inches="tight")
    plt.close()

# Q-Q plot — one per ticker
for ticker in returns.columns:
    r    = returns[ticker]
    safe = ticker_safe(ticker)

    fig, ax = plt.subplots(figsize=(8, 8))
    stats.probplot(r, dist="norm", plot=ax)
    ax.set_title(f"Q-Q Plot — {ticker} Log Returns vs Normal")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, f"qq_{safe}.png"), dpi=150, bbox_inches="tight")
    plt.close()

# Correlation heatmap (unchanged)
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", vmin=-1, vmax=1, fmt=".2f", ax=ax)
ax.set_title("ETF Return Correlation Matrix")
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, "correlation_heatmap.png"), dpi=150, bbox_inches="tight")
plt.close()

# ── Confirmation ──────────────────────────────────────────────────────────────

print("results.json saved. Top-level keys:")
for key in results:
    print(f"  {key}")

print(f"\nFigures in figures/:")
for fname in sorted(os.listdir(figures_dir)):
    print(f"  {fname}")
