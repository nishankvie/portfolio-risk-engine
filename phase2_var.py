import yfinance as yf
import numpy as np
import pandas as pd
import scipy.stats as stats

raw = yf.download("VWCE.DE", period="5y", interval="1d")

prices = raw["Close"].squeeze()

log_returns = np.log(prices / prices.shift(1)).dropna()

percentile_5 = np.percentile(log_returns, 5)
percentile_1 = np.percentile(log_returns, 1)

var_95_hist = -percentile_5
var_99_hist = -percentile_1

portfolio_value = 10000

var_95_eur = var_95_hist * portfolio_value
var_99_eur = var_99_hist * portfolio_value

print(f"5th Percentile (raw):                    {percentile_5:.4f}")
print(f"1st Percentile (raw):                    {percentile_1:.4f}")
print(f"Historical VaR 95% (return):             {var_95_hist:.4f}")
print(f"Historical VaR 95% (€10,000 portfolio):  €{var_95_eur:.2f}")
print(f"Historical VaR 99% (return):             {var_99_hist:.4f}")
print(f"Historical VaR 99% (€10,000 portfolio):  €{var_99_eur:.2f}")

mu = log_returns.mean()
sigma = log_returns.std()

z_95 = stats.norm.ppf(0.05)
z_99 = stats.norm.ppf(0.01)

var_95_param = -(mu + z_95 * sigma)
var_99_param = -(mu + z_99 * sigma)

var_95_param_eur = var_95_param * portfolio_value
var_99_param_eur = var_99_param * portfolio_value

print(f"\nz-score for 95%:                         {z_95:.4f}")
print(f"z-score for 99%:                         {z_99:.4f}")
print(f"Parametric VaR 95% (return):             {var_95_param:.4f}")
print(f"Parametric VaR 95% (€10,000 portfolio):  €{var_95_param_eur:.2f}")
print(f"Parametric VaR 99% (return):             {var_99_param:.4f}")
print(f"Parametric VaR 99% (€10,000 portfolio):  €{var_99_param_eur:.2f}")

print(f"\nComparison 95%:  Historical {var_95_hist:.4f}  |  Parametric {var_95_param:.4f}")
print(f"Comparison 99%:  Historical {var_99_hist:.4f}  |  Parametric {var_99_param:.4f}")

np.random.seed(42)
n_simulations = 100000
simulated_returns = np.random.normal(mu, sigma, size=n_simulations)

mc_percentile_5 = np.percentile(simulated_returns, 5)
mc_percentile_1 = np.percentile(simulated_returns, 1)

var_95_mc = -mc_percentile_5
var_99_mc = -mc_percentile_1

var_95_mc_eur = var_95_mc * portfolio_value
var_99_mc_eur = var_99_mc * portfolio_value

print(f"\nMonte Carlo VaR 95% (return):            {var_95_mc:.4f}")
print(f"Monte Carlo VaR 95% (€10,000 portfolio): €{var_95_mc_eur:.2f}")
print(f"Monte Carlo VaR 99% (return):            {var_99_mc:.4f}")
print(f"Monte Carlo VaR 99% (€10,000 portfolio): €{var_99_mc_eur:.2f}")

print(f"\nComparison 95%:  Historical {var_95_hist:.4f}  |  Parametric {var_95_param:.4f}  |  Monte Carlo {var_95_mc:.4f}")
print(f"Comparison 99%:  Historical {var_99_hist:.4f}  |  Parametric {var_99_param:.4f}  |  Monte Carlo {var_99_mc:.4f}")

tail_returns_95 = log_returns[log_returns <= percentile_5]
mean_tail_95 = tail_returns_95.mean()
cvar_95 = -mean_tail_95

tail_returns_99 = log_returns[log_returns <= percentile_1]
mean_tail_99 = tail_returns_99.mean()
cvar_99 = -mean_tail_99

cvar_95_eur = cvar_95 * portfolio_value
cvar_99_eur = cvar_99 * portfolio_value

print(f"\nCVaR 95% (return):                       {cvar_95:.4f}")
print(f"CVaR 95% (€10,000 portfolio):            €{cvar_95_eur:.2f}")
print(f"CVaR 99% (return):                       {cvar_99:.4f}")
print(f"CVaR 99% (€10,000 portfolio):            €{cvar_99_eur:.2f}")

print(f"\nSummary 95%:  Historical VaR {var_95_hist:.4f}  |  Parametric VaR {var_95_param:.4f}  |  Monte Carlo VaR {var_95_mc:.4f}  |  CVaR {cvar_95:.4f}")
