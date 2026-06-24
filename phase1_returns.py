import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats

raw = yf.download("VWCE.DE", period="5y", interval="1d")

prices = raw["Close"].squeeze()

log_returns = np.log(prices / prices.shift(1))

log_returns = log_returns.dropna()

print("First 5 closing prices:", prices.head())
print("First 5 log returns:", log_returns.head())
print("Total number of return observations:", len(log_returns))
print("Minimum log return (worst single day):", log_returns.min())
print("Maximum log return (best single day):", log_returns.max())

daily_mean = log_returns.mean()
daily_std = log_returns.std()
annual_mean = daily_mean * 252
annual_vol = daily_std * np.sqrt(252)

print("Daily mean return:", round(daily_mean, 4))
print("Daily volatility (std):", round(daily_std, 4))
print("Annualized mean return:", round(annual_mean, 4))
print("Annualized volatility:", round(annual_vol, 4))

plt.figure(figsize=(10, 6))
plt.hist(log_returns, bins=80, density=True, alpha=0.6, color='steelblue', label='Actual returns')
x = np.linspace(log_returns.min(), log_returns.max(), 200)
normal_curve = stats.norm.pdf(x, daily_mean, daily_std)
plt.plot(x, normal_curve, color='red', linewidth=2, label='Normal distribution')
plt.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
plt.title('VWCE.DE — Daily Log Return Distribution')
plt.xlabel('Log Return')
plt.ylabel('Density')
plt.legend()
plt.tight_layout()
plt.show()

skewness = stats.skew(log_returns)
kurtosis = stats.kurtosis(log_returns, fisher=False)
jb_stat, jb_pvalue = stats.jarque_bera(log_returns)

print("Skewness:", round(skewness, 4))
print("Kurtosis:", round(kurtosis, 4))
print("Jarque-Bera statistic:", round(jb_stat, 4))
print("Jarque-Bera p-value:", round(jb_pvalue, 4))
if jb_pvalue < 0.05:
    print("Returns are NOT normally distributed (reject H0)")
else:
    print("Cannot reject normality")

plt.figure(figsize=(8, 8))
stats.probplot(log_returns, dist="norm", plot=plt)
plt.title('Q-Q Plot — VWCE.DE Log Returns vs Normal')
plt.tight_layout()
plt.show()
