import yfinance as yf
import numpy as np
import pandas as pd
import scipy.stats as stats

data = yf.download("VWCE.DE", period="5y", interval="1d", auto_adjust=True)
close = data["Close"].squeeze()
log_returns = np.log(close / close.shift(1)).dropna()

mu = log_returns.mean()
sigma = log_returns.std()
var_95_hist = -np.percentile(log_returns, 5)
var_99_hist = -np.percentile(log_returns, 1)
var_95_param = -(mu + stats.norm.ppf(0.05) * sigma)
var_99_param = -(mu + stats.norm.ppf(0.01) * sigma)


def count_breaches(returns, var_threshold):
    return int((returns < -var_threshold).sum())


breach_hist_95 = count_breaches(log_returns, var_95_hist)
breach_hist_99 = count_breaches(log_returns, var_99_hist)
breach_param_95 = count_breaches(log_returns, var_95_param)
breach_param_99 = count_breaches(log_returns, var_99_param)

n = len(log_returns)

rows = [
    ("Historical",   "95%", var_95_hist,  breach_hist_95,  breach_hist_95  / n, 0.05),
    ("Historical",   "99%", var_99_hist,  breach_hist_99,  breach_hist_99  / n, 0.01),
    ("Parametric",   "95%", var_95_param, breach_param_95, breach_param_95 / n, 0.05),
    ("Parametric",   "99%", var_99_param, breach_param_99, breach_param_99 / n, 0.01),
]

header = f"{'Method':<12} {'Confidence':<12} {'VaR Threshold':>14} {'Breach Count':>13} {'Breach Rate':>12} {'Expected Rate':>14}"
print(header)
print("-" * len(header))
for method, conf, var_val, breaches, breach_rate, expected in rows:
    print(f"{method:<12} {conf:<12} {var_val:>14.6f} {breaches:>13} {breach_rate:>12.4f} {expected:>14.4f}")


def kupiec_pof_test(n, x, p):
    p_hat = x / n
    log_L_null = (n - x) * np.log(1 - p) + x * np.log(p)
    log_L_obs = (n - x) * np.log(1 - p_hat) + x * np.log(p_hat)
    LR = -2 * (log_L_null - log_L_obs)
    p_value = 1 - stats.chi2.cdf(LR, df=1)
    return LR, p_value


kupiec_cases = [
    ("Historical",  "95%", breach_hist_95,  0.05),
    ("Historical",  "99%", breach_hist_99,  0.01),
    ("Parametric",  "95%", breach_param_95, 0.05),
    ("Parametric",  "99%", breach_param_99, 0.01),
]

print()
kheader = f"{'Method':<12} {'Confidence':<12} {'Breaches':>9} {'Expected':>9} {'LR Statistic':>13} {'p-value':>10} {'Verdict':<14}"
print(kheader)
print("-" * len(kheader))
for method, conf, x, p in kupiec_cases:
    expected = int(round(n * p))
    LR, p_value = kupiec_pof_test(n, x, p)
    verdict = "REJECTED" if p_value < 0.05 else "Not rejected"
    print(f"{method:<12} {conf:<12} {x:>9} {expected:>9} {LR:>13.4f} {p_value:>10.4f} {verdict:<14}")
