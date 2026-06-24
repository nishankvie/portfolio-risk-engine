import json
import numpy as np
import pandas as pd
import scipy.stats as stats
import yfinance as yf

# ── Data loading (identical to phase4_multiasset.py) ─────────────────────────

tickers     = ["VWCE.DE", "EIMI.L", "AGGG.L", "IUSV", "WSML.L"]
usd_tickers = ["EIMI.L", "AGGG.L", "IUSV", "WSML.L"]

raw    = yf.download(tickers, period="5y", interval="1d")
prices = raw["Close"].dropna()

eurusd_raw = yf.download("EURUSD=X", period="5y", interval="1d")
eurusd = eurusd_raw["Close"].squeeze().reindex(prices.index).ffill()

for ticker in usd_tickers:
    prices[ticker] = prices[ticker] / eurusd

returns = np.log(prices / prices.shift(1)).dropna()

# ── Kupiec POF test (from phase3_backtest.py) ─────────────────────────────────

def kupiec_pof_test(n, x, p):
    p_hat      = x / n
    log_L_null = (n - x) * np.log(1 - p) + x * np.log(p)
    log_L_obs  = (n - x) * np.log(1 - p_hat) + x * np.log(p_hat)
    LR         = -2 * (log_L_null - log_L_obs)
    p_value    = 1 - stats.chi2.cdf(LR, df=1)
    return float(LR), float(p_value)

# ── Per-asset analysis function ───────────────────────────────────────────────

def analyze_asset(return_series, ticker_name):
    r = return_series
    n = len(r)
    portfolio_value = 10000

    # Descriptive stats (phase1)
    daily_mean   = float(r.mean())
    daily_std    = float(r.std())
    annual_mean  = daily_mean * 252
    annual_vol   = daily_std * np.sqrt(252)
    skewness     = float(stats.skew(r))
    kurtosis_val = float(stats.kurtosis(r, fisher=False))
    jb_stat, jb_pvalue = stats.jarque_bera(r)

    # VaR — historical (phase2)
    pct_5 = float(np.percentile(r, 5))
    pct_1 = float(np.percentile(r, 1))
    var_95_hist = -pct_5
    var_99_hist = -pct_1

    # VaR — parametric (phase2)
    z_95 = float(stats.norm.ppf(0.05))
    z_99 = float(stats.norm.ppf(0.01))
    var_95_param = -(daily_mean + z_95 * daily_std)
    var_99_param = -(daily_mean + z_99 * daily_std)

    # VaR — Monte Carlo (phase2, seed=42, 100k sims)
    np.random.seed(42)
    simulated = np.random.normal(daily_mean, daily_std, size=100000)
    var_95_mc = float(-np.percentile(simulated, 5))
    var_99_mc = float(-np.percentile(simulated, 1))

    # CVaR (phase2)
    cvar_95 = float(-r[r <= pct_5].mean())
    cvar_99 = float(-r[r <= pct_1].mean())

    # EUR equivalents on €10,000
    def eur(v):
        return float(v * portfolio_value)

    # Kupiec backtests (phase3)
    def breach_count(threshold):
        return int((r < -threshold).sum())

    def kupiec_row(method, conf, x, p):
        LR, p_val = kupiec_pof_test(n, x, p)
        return {
            "method":         method,
            "confidence":     conf,
            "breach_count":   x,
            "breach_rate":    float(x / n),
            "expected_rate":  float(p),
            "expected_count": int(round(n * p)),
            "lr_statistic":   LR,
            "p_value":        p_val,
            "verdict":        "REJECTED" if p_val < 0.05 else "Not rejected",
        }

    b_hist_95  = breach_count(var_95_hist)
    b_hist_99  = breach_count(var_99_hist)
    b_param_95 = breach_count(var_95_param)
    b_param_99 = breach_count(var_99_param)

    kupiec = [
        kupiec_row("Historical", "95%", b_hist_95,  0.05),
        kupiec_row("Historical", "99%", b_hist_99,  0.01),
        kupiec_row("Parametric", "95%", b_param_95, 0.05),
        kupiec_row("Parametric", "99%", b_param_99, 0.01),
    ]

    return {
        "ticker":        ticker_name,
        "n_obs":         n,
        "daily_mean":    daily_mean,
        "daily_std":     daily_std,
        "annual_mean":   annual_mean,
        "annual_vol":    annual_vol,
        "skewness":      skewness,
        "kurtosis":      kurtosis_val,
        "jb_stat":       float(jb_stat),
        "jb_pvalue":     float(jb_pvalue),
        "var_95_hist":   float(var_95_hist),
        "var_99_hist":   float(var_99_hist),
        "var_95_param":  float(var_95_param),
        "var_99_param":  float(var_99_param),
        "var_95_mc":     float(var_95_mc),
        "var_99_mc":     float(var_99_mc),
        "cvar_95":       float(cvar_95),
        "cvar_99":       float(cvar_99),
        "var_95_hist_eur":  eur(var_95_hist),
        "var_99_hist_eur":  eur(var_99_hist),
        "var_95_param_eur": eur(var_95_param),
        "var_99_param_eur": eur(var_99_param),
        "var_95_mc_eur":    eur(var_95_mc),
        "var_99_mc_eur":    eur(var_99_mc),
        "cvar_95_eur":      eur(cvar_95),
        "cvar_99_eur":      eur(cvar_99),
        "kupiec":        kupiec,
    }

# ── Loop across all 5 tickers ─────────────────────────────────────────────────

all_asset_results = {}
for ticker in returns.columns:
    all_asset_results[ticker] = analyze_asset(returns[ticker], ticker)

# ── Summary table ─────────────────────────────────────────────────────────────

def kupiec_verdict(result, method, conf):
    for row in result["kupiec"]:
        if row["method"] == method and row["confidence"] == conf:
            return row["verdict"]
    return "n/a"

header = f"{'Ticker':<12} {'Ann.Vol':>8} {'Skew':>8} {'Kurt':>8} {'JB p-val':>10} {'VaR99H':>8} {'Kupiec P99':<14}"
print(header)
print("-" * len(header))
for ticker, res in all_asset_results.items():
    verdict = kupiec_verdict(res, "Parametric", "99%")
    print(
        f"{ticker:<12}"
        f"{res['annual_vol']:>8.4f}"
        f"{res['skewness']:>8.4f}"
        f"{res['kurtosis']:>8.4f}"
        f"{res['jb_pvalue']:>10.4f}"
        f"{res['var_99_hist']:>8.4f}"
        f"  {verdict:<14}"
    )

# ── Save to JSON ──────────────────────────────────────────────────────────────

with open("all_asset_results.json", "w") as f:
    json.dump(all_asset_results, f, indent=2)

print("\nall_asset_results.json saved.")
