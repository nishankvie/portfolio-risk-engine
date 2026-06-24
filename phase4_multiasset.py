import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

tickers = ["VWCE.DE", "EIMI.L", "AGGG.L", "IUSV", "WSML.L"]
usd_tickers = ["EIMI.L", "AGGG.L", "IUSV", "WSML.L"]

raw = yf.download(tickers, period="5y", interval="1d")
prices = raw['Close'].dropna()

eurusd_raw = yf.download("EURUSD=X", period="5y", interval="1d")
eurusd = eurusd_raw['Close'].squeeze().reindex(prices.index).ffill()

for ticker in usd_tickers:
    prices[ticker] = prices[ticker] / eurusd

print(prices.head())

returns = np.log(prices / prices.shift(1))
returns = returns.dropna()

corr_matrix = returns.corr()
print(corr_matrix)

plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt='.2f')
plt.title('ETF Return Correlation Matrix')
plt.tight_layout()
plt.show()

print("Column order:", returns.columns.tolist())
weights = np.array([0.2, 0.2, 0.2, 0.2, 0.2])

cov_matrix = returns.cov()
print(cov_matrix)

portfolio_variance = weights.T @ cov_matrix.values @ weights
portfolio_vol_daily = np.sqrt(portfolio_variance)
portfolio_vol_annual = portfolio_vol_daily * np.sqrt(252)

naive_weighted_vol = sum(weights[i] * returns[ticker].std() * np.sqrt(252)
                         for i, ticker in enumerate(returns.columns))

print(f"Portfolio daily volatility:                              {round(portfolio_vol_daily, 4)}")
print(f"Portfolio annualized volatility:                         {round(portfolio_vol_annual, 4)}")
print(f"Naive weighted-average annualized volatility (no div):   {round(naive_weighted_vol, 4)}")
print(f"Diversification benefit (naive minus actual):            {round(naive_weighted_vol - portfolio_vol_annual, 4)}")

import statsmodels.api as sm

market = returns['VWCE.DE']
beta_results = {}

for ticker in returns.columns:
    if ticker == 'VWCE.DE':
        continue
    asset_returns = returns[ticker]
    X = sm.add_constant(market)
    model = sm.OLS(asset_returns, X).fit()
    beta_results[ticker] = {
        'beta':      model.params['VWCE.DE'],
        'alpha':     model.params['const'],
        'r_squared': model.rsquared,
    }

beta_vwce_check = cov_matrix.loc['VWCE.DE', 'VWCE.DE'] / cov_matrix.loc['VWCE.DE', 'VWCE.DE']

print(f"\n{'Ticker':<12} {'Beta':>8} {'Alpha':>10} {'R-squared':>10}")
print("-" * 44)
for ticker, stats in beta_results.items():
    print(f"{ticker:<12} {stats['beta']:>8.4f} {stats['alpha']:>10.4f} {stats['r_squared']:>10.4f}")

print(f"\nVWCE.DE self-beta check (should be 1.0): {beta_vwce_check}")

sigma_p = np.sqrt(weights.T @ cov_matrix.values @ weights)

sigma_w = cov_matrix.values @ weights
mcr = sigma_w / sigma_p
risk_contribution = weights * mcr
risk_contribution_pct = risk_contribution / sigma_p * 100

rc_df = pd.DataFrame({
    'Ticker':                  returns.columns,
    'Weight (%)':              weights * 100,
    'Risk Contribution':       risk_contribution,
    'Risk Contribution (%)':   risk_contribution_pct,
})
print(rc_df.to_string(index=False))

print(f"\nSum of risk contributions: {risk_contribution.sum():.6f}  |  sigma_p: {sigma_p:.6f}  (should match)")

print("\nRisk contribution minus weight (positive = contributes more risk than weight):")
for ticker, rc_pct, w in zip(returns.columns, risk_contribution_pct, weights * 100):
    print(f"  {ticker:<12} {rc_pct - w:+.4f}")
