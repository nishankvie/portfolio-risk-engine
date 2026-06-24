import streamlit as st
import json
import pandas as pd
import os

st.set_page_config(
    page_title="Portfolio Risk Engine",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    /* Base font */
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
        font-size: 14px;
    }

    /* Monospace for numbers and code */
    .stMetric label, .stMetric [data-testid="stMetricValue"],
    code, pre, [data-testid="stMetricDelta"] {
        font-family: "SF Mono", "Fira Code", "Consolas", "Menlo", monospace !important;
    }

    /* Reduce top padding */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    /* Hide Streamlit chrome */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Muted captions */
    .stCaption, [data-testid="stCaptionContainer"] {
        color: #888888 !important;
        font-size: 12px;
    }

    /* Subdued divider */
    hr {
        border-color: #e0e0e0;
        margin: 0.75rem 0;
    }

    /* Metric value font size */
    [data-testid="stMetricValue"] {
        font-size: 1.4rem !important;
    }

    /* Muted helper text */
    .muted {
        color: #888888;
        font-size: 12px;
    }
</style>
""", unsafe_allow_html=True)

# --- Data loading ---
try:
    with open(os.path.join(os.path.dirname(__file__), "results.json"), "r") as f:
        results = json.load(f)
except FileNotFoundError:
    st.error("results.json not found — run compute_results.py first")
    st.stop()

# --- Formatting helpers ---
def fmt_pct(x, dp=2):
    return f"{x * 100:.{dp}f}%"

def fmt_eur(x):
    return f"€{x:,.0f}"

# --- Header ---
meta = results["meta"]
st.title("Portfolio Risk Engine")
st.caption(
    f"Data window: {meta['date_start']} → {meta['date_end']}  ·  "
    f"{meta['n_obs_multi']:,} observations  ·  "
    f"Last updated: {meta['date_end']}"
)
st.markdown(
    '<p class="muted">A multi-asset risk and backtesting engine built on a representative European robo-advisor\'s ETF universe — globally diversified equity and bond ETFs, EUR-based. '
    "Every figure below is shown with its formula and stated assumptions.</p>",
    unsafe_allow_html=True,
)
with st.container(border=True):
    st.markdown("**Data integrity**")
    st.markdown(
        "Before any analysis, two issues in the raw data were identified and corrected: "
        "one ticker resolved to a Treasury bond fund rather than the intended US value equity fund, "
        "and was replaced with the correct instrument. "
        "Four of five ETFs are USD-denominated; returns were converted to EUR prior to correlation "
        "analysis to avoid measuring currency movement as asset co-movement."
    )
    st.caption("Full detail in the methodology section below.")

st.divider()

# ─────────────────────────────────────────────
# Section 2 — Key findings
# ─────────────────────────────────────────────
per_asset = results["per_asset"]
multi_asset = results["multi_asset"]
risk_decomp = results["risk_decomposition"]
tickers = meta["tickers"]

st.header("Key findings")
st.caption(
    "Four conclusions from the analysis. "
    "Each expands to its supporting evidence, formula, and assumptions."
)

# ── Finding 1 ────────────────────────────────
st.markdown("**1 — Non-normality is structural across the universe.**")
st.markdown(
    '<p class="muted">What I\'d do: default to historical or CVaR-based measures for tail limits; '
    "treat parametric/normal outputs as a baseline to be validated, never as the headline risk number.</p>",
    unsafe_allow_html=True,
)

# Build claim dynamically — verify all JB p-values are < 0.001
max_jb_p = max(per_asset[t]["jb_pvalue"] for t in tickers)
n_reject = sum(1 for t in tickers if per_asset[t]["jb_pvalue"] < 0.001)
st.markdown(
    f"All {n_reject} of {len(tickers)} ETFs reject normality under Jarque-Bera "
    f"(max p-value across the universe: {max_jb_p:.2e}), so any normal-distribution-based "
    "risk model is suspect by default on this book."
)

with st.expander("Show evidence"):
    jb_rows = []
    for t in tickers:
        a = per_asset[t]
        jb_rows.append({
            "Ticker": t,
            "Skewness": f"{a['skewness']:.3f}",
            "Kurtosis": f"{a['kurtosis']:.3f}",
            "JB statistic": f"{a['jb_stat']:.1f}",
            "JB p-value": f"{a['jb_pvalue']:.2e}",
        })
    st.dataframe(pd.DataFrame(jb_rows).set_index("Ticker"), use_container_width=True)
    st.latex(r"JB = \frac{n}{6}\left(S^2 + \frac{(K-3)^2}{4}\right)")
    st.markdown(
        "JB combines skewness S and excess kurtosis (K − 3). "
        "A normal distribution has S = 0 and K = 3, giving JB = 0. "
        "Large JB → reject normality."
    )

st.markdown("---")

# ── Finding 2 ────────────────────────────────
# Extract parametric 99% Kupiec rows per ticker
def _kupiec_param99(ticker):
    for row in per_asset[ticker]["kupiec"]:
        if row["method"] == "Parametric" and row["confidence"] == "99%":
            return row
    return {}

param99 = {t: _kupiec_param99(t) for t in tickers}
rejected = [t for t in tickers if param99[t].get("verdict") == "REJECTED"]
passed = [t for t in tickers if param99[t].get("verdict") == "Not rejected"]

st.markdown(f"**2 — Parametric VaR fails backtesting on {len(rejected)} of {len(tickers)} assets, and the survivor is counter-intuitive.**")
st.markdown(
    '<p class="muted">What I\'d do: never rely on parametric 99% VaR for limit-setting on this book without a '
    "backtest; report historical/CVaR alongside, and re-run Kupiec on any model before trusting it.</p>",
    unsafe_allow_html=True,
)
st.markdown(
    f"Under the Kupiec POF test at 99%, parametric VaR is rejected for {len(rejected)} of {len(tickers)} ETFs "
    f"({', '.join(rejected)}). "
    f"The asset{'s' if len(passed) > 1 else ''} that {'pass' if len(passed) > 1 else 'passes'} "
    f"({'  '.join(passed)}) {'are' if len(passed) > 1 else 'is'} "
    "the one intuition calls riskiest. Risk-class intuition does not predict model failure — you must test."
)

with st.expander("Show evidence"):
    kup_rows = []
    for t in tickers:
        r = param99[t]
        kup_rows.append({
            "Ticker": t,
            "Breach count": r.get("breach_count", "—"),
            "Expected count": r.get("expected_count", "—"),
            "Breach rate": f"{r.get('breach_rate', 0):.4f}",
            "LR statistic": f"{r.get('lr_statistic', 0):.3f}",
            "p-value": f"{r.get('p_value', 0):.4f}",
            "Verdict": r.get("verdict", "—"),
        })
    st.dataframe(pd.DataFrame(kup_rows).set_index("Ticker"), use_container_width=True)
    st.latex(
        r"LR = -2\ln\left[\frac{(1-p)^{n-x}p^x}{(1-\hat{p})^{n-x}\hat{p}^x}\right]"
    )
    st.markdown(
        "LR compares the model's claimed breach rate p against the observed rate p̂. "
        "It is χ²(1) distributed under H₀; a large LR (small p-value) means the divergence "
        "is too large to attribute to chance, so the model is rejected."
    )

st.markdown("---")

# ── Finding 3 ────────────────────────────────
port_vol = multi_asset["portfolio_vol_annual"]
naive_vol = multi_asset["naive_weighted_vol"]
div_benefit = multi_asset["diversification_benefit"]
aggg_vwce_corr = multi_asset["correlation_matrix"]["AGGG.L"]["VWCE.DE"]

st.markdown("**3 — Diversification is real but unevenly sourced.**")
st.markdown(
    '<p class="muted">What I\'d do: recognize the bond sleeve as the main risk-reducer; question whether '
    "equal weight is optimal given how concentrated the diversification source is.</p>",
    unsafe_allow_html=True,
)
st.markdown(
    f"The equal-weight portfolio's annualized volatility is **{fmt_pct(port_vol)}** vs "
    f"**{fmt_pct(naive_vol)}** if correlation is ignored — a **{fmt_pct(div_benefit)}** reduction. "
    f"Almost all of that benefit comes from one pairing: global aggregate bonds × global equity "
    f"(AGGG.L × VWCE.DE), correlation ≈ {aggg_vwce_corr:.2f}."
)

with st.expander("Show evidence"):
    col1, col2 = st.columns(2)
    col1.metric("Portfolio vol (actual)", fmt_pct(port_vol))
    col2.metric("Naive weighted vol (no diversification)", fmt_pct(naive_vol))
    heatmap_path = os.path.join(os.path.dirname(__file__), "figures", "correlation_heatmap.png")
    if os.path.exists(heatmap_path):
        st.image(heatmap_path, caption="Pairwise correlation matrix — equal-weight universe")
    st.latex(r"\sigma_p^2 = w^T \Sigma w")
    st.markdown(
        "Portfolio variance equals the quadratic form of the weight vector and the covariance matrix Σ. "
        "When off-diagonal covariances are low, σ_p² is smaller than the weighted sum of individual variances."
    )

st.markdown("---")

# ── Finding 4 ────────────────────────────────
aggg_rc_pct = risk_decomp["AGGG.L"]["risk_contribution_pct"]
wsml_rc_pct = risk_decomp["WSML.L"]["risk_contribution_pct"]
rc_ratio = wsml_rc_pct / aggg_rc_pct

st.markdown("**4 — Equal weight hides where the risk actually sits.**")
st.markdown(
    '<p class="muted">What I\'d do: present risk-contribution alongside weights in any allocation '
    "discussion; a risk-balanced book would trim the highest-contributing holding or raise the lowest, "
    "rather than splitting capital evenly.</p>",
    unsafe_allow_html=True,
)
st.markdown(
    f"Despite identical 20% weights, AGGG.L contributes only **{aggg_rc_pct:.1f}%** of portfolio risk "
    f"while WSML.L contributes **{wsml_rc_pct:.1f}%** — roughly a **{rc_ratio:.1f}×** gap for the same capital. "
    "Weight is not risk."
)

with st.expander("Show evidence"):
    rc_rows = []
    for t in tickers:
        rd = risk_decomp[t]
        rc_rows.append({
            "Ticker": t,
            "Weight %": f"{rd['weight_pct']:.1f}",
            "Risk contribution %": f"{rd['risk_contribution_pct']:.1f}",
            "Contribution − weight": f"{rd['rc_minus_weight']:+.1f}",
        })
    st.dataframe(pd.DataFrame(rc_rows).set_index("Ticker"), use_container_width=True)
    st.latex(r"RC_i = w_i \times \frac{(\Sigma w)_i}{\sigma_p}")
    st.markdown(
        "Each asset's risk contribution is its weight times its marginal contribution to portfolio volatility. "
        "By construction the RC_i sum exactly to σ_p, so contributions are additive and comparable."
    )

st.divider()

# ─────────────────────────────────────────────
# Section 3 — Per-asset risk explorer
# ─────────────────────────────────────────────
st.header("Per-asset risk explorer")
st.caption(
    "Select any ETF to see its full distribution analysis, VaR breakdown, and backtest results. "
    "Every figure shows its formula."
)

ticker_list = list(results["per_asset"].keys())
selected = st.selectbox("Select ETF", ticker_list)
safe = selected.replace(".", "_")
asset = results["per_asset"][selected]

# ── Distribution charts ───────────────────────
fig_dir = os.path.join(os.path.dirname(__file__), "figures")

col_hist, col_qq = st.columns(2)
with col_hist:
    hist_path = os.path.join(fig_dir, f"hist_{safe}.png")
    if os.path.exists(hist_path):
        st.image(hist_path, caption="Daily log return distribution vs fitted normal")
    else:
        st.warning(f"Figure not found: hist_{safe}.png")

with col_qq:
    qq_path = os.path.join(fig_dir, f"qq_{safe}.png")
    if os.path.exists(qq_path):
        st.image(qq_path, caption="Q-Q plot vs normal quantiles")
    else:
        st.warning(f"Figure not found: qq_{safe}.png")

# ── Four moments ─────────────────────────────
m_ann_ret, m_ann_vol, m_skew, m_kurt = st.columns(4)
m_ann_ret.metric("Annualised return", fmt_pct(asset["annual_mean"]))
m_ann_vol.metric("Annualised volatility", fmt_pct(asset["annual_vol"]))
m_skew.metric("Skewness", f"{asset['skewness']:.3f}")
m_kurt.metric("Kurtosis", f"{asset['kurtosis']:.3f}")

skew_interp = (
    "negative skew — losses more extreme than gains"
    if asset["skewness"] < 0
    else "positive skew — gains more extreme than losses"
)
kurt_interp = (
    f"excess kurtosis ({asset['kurtosis']:.2f} > 3) — fatter tails than normal"
    if asset["kurtosis"] > 3
    else f"kurtosis ({asset['kurtosis']:.2f} ≤ 3) — tails no heavier than normal"
)
st.markdown(
    f'<p class="muted">{skew_interp.capitalize()}; {kurt_interp}.</p>',
    unsafe_allow_html=True,
)

st.latex(r"S = \frac{1}{n}\sum\left(\frac{r_i-\bar{r}}{\sigma}\right)^3")
st.markdown(
    "Skewness measures asymmetry of the return distribution around its mean; "
    "S < 0 means the left tail is longer — large negative returns are more likely than large positive ones."
)
st.latex(r"K = \frac{1}{n}\sum\left(\frac{r_i-\bar{r}}{\sigma}\right)^4")
st.markdown(
    "Kurtosis measures tail weight; the normal distribution has K = 3. "
    "K > 3 (excess kurtosis) means extreme returns occur more often than a normal model predicts."
)

# ── VaR / CVaR table ─────────────────────────
st.subheader("Value at Risk — three methods")

var_rows = {
    "Historical": {
        "95% (return)": fmt_pct(asset["var_95_hist"]),
        "95% (€10k)":   fmt_eur(asset["var_95_hist_eur"]),
        "99% (return)": fmt_pct(asset["var_99_hist"]),
        "99% (€10k)":   fmt_eur(asset["var_99_hist_eur"]),
    },
    "Parametric": {
        "95% (return)": fmt_pct(asset["var_95_param"]),
        "95% (€10k)":   fmt_eur(asset["var_95_param_eur"]),
        "99% (return)": fmt_pct(asset["var_99_param"]),
        "99% (€10k)":   fmt_eur(asset["var_99_param_eur"]),
    },
    "Monte Carlo": {
        "95% (return)": fmt_pct(asset["var_95_mc"]),
        "95% (€10k)":   fmt_eur(asset["var_95_mc_eur"]),
        "99% (return)": fmt_pct(asset["var_99_mc"]),
        "99% (€10k)":   fmt_eur(asset["var_99_mc_eur"]),
    },
    "CVaR (Expected Shortfall)": {
        "95% (return)": fmt_pct(asset["cvar_95"]),
        "95% (€10k)":   fmt_eur(asset["cvar_95_eur"]),
        "99% (return)": fmt_pct(asset["cvar_99"]),
        "99% (€10k)":   fmt_eur(asset["cvar_99_eur"]),
    },
}
st.dataframe(pd.DataFrame(var_rows).T, use_container_width=True)

param99 = asset["var_99_param"]
hist99  = asset["var_99_hist"]
if param99 < hist99:
    underest = (hist99 - param99) / hist99
    var_interp = (
        f"Parametric 99% VaR ({fmt_pct(param99)}) is {fmt_pct(underest, dp=1)} lower than "
        f"historical 99% VaR ({fmt_pct(hist99)}), understating the tail for this asset."
    )
else:
    var_interp = (
        f"Parametric 99% VaR ({fmt_pct(param99)}) is at or above "
        f"historical 99% VaR ({fmt_pct(hist99)}) for this asset."
    )
st.markdown(f'<p class="muted">{var_interp}</p>', unsafe_allow_html=True)

st.latex(r"\text{Historical VaR}_c = -\text{Percentile}(r, 1-c)")
st.latex(r"\text{Parametric VaR}_c = -(\mu + z_c \sigma)")
st.markdown(
    "Monte Carlo simulates 100,000 draws from a fitted normal distribution. "
    "Because returns are non-normal (shown above), the Monte Carlo and parametric numbers "
    "will agree with each other but both understate the true tail. "
    "They are shown as a deliberate baseline, not a recommended measure."
)

# ── Kupiec backtest ───────────────────────────
st.subheader("VaR backtest (Kupiec POF test)")

kup_rows = []
for row in asset["kupiec"]:
    kup_rows.append({
        "Method":       row["method"],
        "Confidence":   row["confidence"],
        "Breaches":     row["breach_count"],
        "Expected":     row["expected_count"],
        "Breach rate":  f"{row['breach_rate']:.4f}",
        "LR statistic": f"{row['lr_statistic']:.3f}",
        "p-value":      f"{row['p_value']:.4f}",
        "Verdict":      row["verdict"],
    })
kup_df = pd.DataFrame(kup_rows).set_index(["Method", "Confidence"])
st.dataframe(kup_df, use_container_width=True)

n_rejected = sum(1 for r in asset["kupiec"] if r["verdict"] == "REJECTED")
n_total = len(asset["kupiec"])
if n_rejected == 0:
    kup_interp = f"None of the {n_total} model/confidence combinations tested were rejected for this asset."
elif n_rejected == n_total:
    kup_interp = f"All {n_total} model/confidence combinations were rejected for this asset."
else:
    rej_labels = [
        f"{r['method']} {r['confidence']}"
        for r in asset["kupiec"] if r["verdict"] == "REJECTED"
    ]
    kup_interp = (
        f"{n_rejected} of {n_total} combinations rejected: {', '.join(rej_labels)}."
    )
st.markdown(f'<p class="muted">{kup_interp}</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="muted">Test detail and formula shown under Finding 2 above.</p>',
    unsafe_allow_html=True,
)

st.divider()

# ─────────────────────────────────────────────
# Section 4 — Portfolio construction & risk
# ─────────────────────────────────────────────
st.header("Portfolio construction & risk")
st.caption(
    "How the five ETFs combine. This is the full evidence behind findings 3 and 4 — "
    "correlation, diversification, market sensitivity, and risk contribution."
)

st.info(
    "Analysis uses equal weights (20% each) as a transparent baseline, not the provider's actual "
    "allocation, which is not public. The method generalizes to any weight vector."
)

# ── Correlation matrix ────────────────────────
st.subheader("Correlation structure")

corr_col, _ = st.columns([2, 1])
with corr_col:
    heatmap_path = os.path.join(os.path.dirname(__file__), "figures", "correlation_heatmap.png")
    if os.path.exists(heatmap_path):
        st.image(heatmap_path, caption="Pairwise Pearson correlations — daily EUR returns")
    else:
        st.warning("figures/correlation_heatmap.png not found")

corr_matrix = multi_asset["correlation_matrix"]
corr_pairs = []
all_tickers = list(corr_matrix.keys())
for i, t1 in enumerate(all_tickers):
    for t2 in all_tickers[i + 1:]:
        corr_pairs.append((t1, t2, corr_matrix[t1][t2]))

lowest_pair  = min(corr_pairs, key=lambda x: x[2])
highest_pair = max(corr_pairs, key=lambda x: x[2])

st.markdown(
    f'<p class="muted">'
    f"Lowest correlation: {lowest_pair[0]} × {lowest_pair[1]} ({lowest_pair[2]:.3f}) — "
    f"this pairing is the primary source of diversification benefit. "
    f"Highest correlation: {highest_pair[0]} × {highest_pair[1]} ({highest_pair[2]:.3f})."
    f"</p>",
    unsafe_allow_html=True,
)

# ── Diversification benefit ───────────────────
st.subheader("Portfolio volatility vs naive")

port_vol_ann  = multi_asset["portfolio_vol_annual"]
naive_vol_ann = multi_asset["naive_weighted_vol"]
div_benefit   = multi_asset["diversification_benefit"]

dv_col1, dv_col2, dv_col3 = st.columns(3)
dv_col1.metric("Portfolio vol (actual)", fmt_pct(port_vol_ann))
dv_col2.metric("Naive weighted vol", fmt_pct(naive_vol_ann))
dv_col3.metric("Diversification benefit", fmt_pct(div_benefit), delta=f"-{fmt_pct(div_benefit)}")

st.latex(r"\sigma_p = \sqrt{w^T \Sigma w}")
st.markdown(
    "The naive figure weights individual volatilities without accounting for correlation; "
    "it overstates risk proportionally to how low pairwise correlations are. "
    "The gap between naive and actual is the diversification benefit."
)

# ── Beta regression ───────────────────────────
st.subheader("Market sensitivity (beta vs VWCE)")

beta_data = results["beta_regression"]
beta_rows = []
for t, vals in beta_data.items():
    beta_rows.append({
        "Ticker":    t,
        "Beta":      f"{vals['beta']:.3f}",
        "Alpha":     f"{vals['alpha']:.6f}",
        "R-squared": f"{vals['r_squared']:.3f}",
    })
beta_df = pd.DataFrame(beta_rows).set_index("Ticker")
st.dataframe(beta_df, use_container_width=True)

highest_beta_t = max(beta_data, key=lambda t: beta_data[t]["beta"])
lowest_beta_t  = min(beta_data, key=lambda t: beta_data[t]["beta"])
highest_beta_v = beta_data[highest_beta_t]["beta"]
lowest_beta_v  = beta_data[lowest_beta_t]["beta"]

st.markdown(
    f'<p class="muted">'
    f"Highest beta: {highest_beta_t} ({highest_beta_v:.3f}) — amplifies equity market moves. "
    f"Lowest beta: {lowest_beta_t} ({lowest_beta_v:.3f}) — moves largely independently of the equity market."
    f"</p>",
    unsafe_allow_html=True,
)

st.latex(r"\beta_i = \frac{\text{Cov}(r_i, r_m)}{\text{Var}(r_m)}")
st.markdown(
    "Beta equals the slope of regressing the asset's returns on VWCE's returns. "
    "R² is the fraction of the asset's variance explained by the market factor; "
    "a low R² means the market explains little of the asset's day-to-day movement."
)

# ── Risk decomposition ────────────────────────
st.subheader("Risk contribution vs weight")

rc_rows = []
for t in tickers:
    rd = risk_decomp[t]
    rc_rows.append({
        "Ticker":                t,
        "Weight %":              f"{rd['weight_pct']:.1f}",
        "Risk contribution %":   f"{rd['risk_contribution_pct']:.1f}",
        "Gap (contribution − weight)": f"{rd['rc_minus_weight']:+.1f}",
    })
rc_df = pd.DataFrame(rc_rows).set_index("Ticker")
st.dataframe(rc_df, use_container_width=True)

rc_sum = sum(risk_decomp[t]["risk_contribution"] for t in tickers)
st.caption(
    f"Verification: risk contributions sum to {rc_sum:.6f}; "
    f"portfolio daily vol = {multi_asset['portfolio_vol_daily']:.6f}. "
    f"Difference: {abs(rc_sum - multi_asset['portfolio_vol_daily']):.2e} (floating-point rounding)."
)

st.latex(
    r"RC_i = w_i \times \frac{(\Sigma w)_i}{\sigma_p}, \quad \sum_i RC_i = \sigma_p"
)
st.markdown(
    "Contributions are additive and sum exactly to portfolio volatility, "
    "which is what makes this a true decomposition — not an approximation."
)

st.divider()

# ─────────────────────────────────────────────
# Section 5 — Methodology, assumptions & limitations
# ─────────────────────────────────────────────
st.header("Methodology, assumptions & limitations")

# ── Data ─────────────────────────────────────
st.subheader("Data")
st.markdown(
    f"**Source:** Yahoo Finance via `yfinance`. "
    f"**Universe:** five ETFs from a representative European robo-advisor's investment universe — "
    f"AGGG.L (global aggregate bonds), EIMI.L (emerging markets equity), "
    f"IUSV (US value equity), VWCE.DE (global all-world equity), WSML.L (global small-cap equity). "
    f"**Window:** {meta['date_start']} to {meta['date_end']}, "
    f"{meta['n_obs_multi']:,} overlapping trading-day observations. "
    f"**Returns:** daily log returns, r_t = ln(P_t / P_{{t-1}}). "
    f"**Volatility annualization:** σ_annual = σ_daily × √252, where 252 is the conventional "
    f"number of trading days per year."
)
st.markdown(
    "Log returns are used because they are additive over time — a multi-day return is the sum "
    "of daily log returns, which simplifies portfolio arithmetic. "
    "The √252 convention is standard; it assumes returns are i.i.d. across trading days."
)

# ── Data integrity corrections ────────────────
st.subheader("Data integrity corrections")
st.markdown(
    "**Correction 1 — ticker resolution.** The symbol originally selected for the US value equity sleeve "
    "resolved on the German exchange to a long-dated Treasury bond fund, not the intended equity fund. "
    "This was caught because the instrument's correlation with the other equity ETFs was near zero "
    "while its correlation with the aggregate bond fund was high — behaviour inconsistent with an equity holding. "
    "The ticker was corrected to the proper US value equity fund (IUSV) before any analysis."
)
st.markdown(
    "**Correction 2 — currency denomination.** Four of the five ETFs (EIMI.L, IUSV, VWCE.DE, WSML.L) "
    "trade in USD. The exchange suffix (`.L`, `.DE`) denotes listing venue, not currency. "
    "Without conversion, the shared USD/EUR exchange-rate movement would inflate their apparent "
    "correlation with each other, confounding asset co-movement with currency co-movement. "
    "All four were converted to EUR returns using the EUR/USD rate before any correlation or covariance calculation."
)
st.latex(r"r^{EUR}_t = r^{USD}_t - r^{FX}_t")
st.markdown(
    "In log-return space, a USD asset's EUR return equals its USD return minus the EUR/USD rate's own log return. "
    "This follows from ln(P_t^{EUR}) = ln(P_t^{USD}) − ln(FX_t), so differences cancel cleanly."
)

# ── Assumptions ───────────────────────────────
st.subheader("Assumptions")
st.markdown(
    "- **Equal weighting (20% each):** used as a transparent, reproducible baseline. "
    "This is not the provider's actual allocation, which is not public. The methodology generalises to any weight vector.\n"
    "- **€10,000 notional:** used solely to express VaR in euro terms for readability. "
    "All percentage-based results are independent of this figure.\n"
    "- **Market proxy:** VWCE.DE (global all-world equity ETF) is used as the market benchmark "
    "for beta regression. Beta figures are relative to this proxy, not a broader index.\n"
    "- **Lookback window:** the five-year window from "
    f"{meta['date_start']} to {meta['date_end']} is the full available history for this universe. "
    "All risk estimates are conditional on this period."
)

# ── Limitations ───────────────────────────────
st.subheader("Limitations")
st.markdown(
    "- **Monte Carlo VaR assumes normality:** draws are from a fitted normal distribution. "
    "The Jarque-Bera results show returns are non-normal, so Monte Carlo VaR agrees closely with "
    "parametric VaR and both understate the true tail. Shown as a baseline, not a recommended risk measure.\n"
    "- **Historical VaR is bounded by the sample:** the worst loss in the 5-year window is the "
    "worst loss the model can anticipate. An event more severe than any in-sample observation "
    "would not be captured.\n"
    "- **Regime dependency:** the window includes the COVID shock (2020) but not the 2008 financial crisis "
    "or the 2022 rate-shock regime in full. Risk estimates reflect the distribution of returns in "
    "this specific period and may not generalise to a different macro regime.\n"
    "- **Static allocation:** VaR, volatility, and beta assume positions are held unchanged over "
    "the measurement horizon. Rebalancing, redemptions, or active tilts would alter all figures.\n"
    "- **Illustrative weighting:** results would shift under the provider's actual allocation. "
    "The methodology is unchanged; only the weight vector would differ."
)

# ── Footer ────────────────────────────────────
st.divider()
st.caption(
    "The statistical methods in this engine — VaR (historical, parametric, Monte Carlo), "
    "Kupiec POF backtesting, covariance and correlation estimation, OLS beta regression, "
    "and Euler risk decomposition — were implemented and derived by the author from first principles, "
    "not taken from a packaged risk library. The codebase is intended to demonstrate working "
    "understanding of the underlying mathematics, not to replicate an existing tool."
)
