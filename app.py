"""
app.py  —  Credit Score Demo
Run:  streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scorer import score_applicant

# ── Page config ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CreditIQ — Alternative Credit Scoring",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .main { background: #f8f9fb; }
  .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

  /* Score card */
  .score-card {
    background: white;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    border: 1px solid #e8eaf0;
  }
  .score-number {
    font-size: 72px;
    font-weight: 700;
    line-height: 1;
    margin: 0.5rem 0;
  }
  .score-label {
    font-size: 14px;
    color: #888;
    letter-spacing: 0.05em;
    text-transform: uppercase;
  }

  /* Decision badge */
  .badge-approve {
    display: inline-block;
    background: #e8f5e9;
    color: #2e7d32;
    padding: 6px 20px;
    border-radius: 20px;
    font-weight: 600;
    font-size: 15px;
    border: 1px solid #a5d6a7;
  }
  .badge-reject {
    display: inline-block;
    background: #fce4ec;
    color: #c62828;
    padding: 6px 20px;
    border-radius: 20px;
    font-weight: 600;
    font-size: 15px;
    border: 1px solid #ef9a9a;
  }

  /* Metric cards */
  .metric-card {
    background: white;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    border: 1px solid #e8eaf0;
    margin-bottom: 0.8rem;
  }
  .metric-label { font-size: 12px; color: #999; margin-bottom: 2px; }
  .metric-value { font-size: 22px; font-weight: 600; color: #1a1a2e; }

  /* Section headers */
  .section-title {
    font-size: 15px;
    font-weight: 600;
    color: #1a1a2e;
    padding: 0.8rem 0 0.4rem;
    border-bottom: 2px solid #6c63ff;
    margin-bottom: 1rem;
    display: inline-block;
  }

  /* Tip cards */
  .tip-card {
    background: white;
    border-left: 4px solid #6c63ff;
    border-radius: 0 10px 10px 0;
    padding: 0.8rem 1rem;
    margin-bottom: 0.6rem;
    border-top: 1px solid #e8eaf0;
    border-right: 1px solid #e8eaf0;
    border-bottom: 1px solid #e8eaf0;
  }
  .tip-title { font-weight: 600; font-size: 13px; color: #333; }
  .tip-text  { font-size: 12px; color: #666; margin-top: 3px; line-height: 1.5; }

  /* Rule warning */
  .rule-card {
    background: #fff8e1;
    border-left: 4px solid #f9a825;
    border-radius: 0 8px 8px 0;
    padding: 0.6rem 0.9rem;
    margin-bottom: 0.5rem;
    font-size: 13px;
    color: #5d4037;
  }

  /* Loan card */
  .loan-card {
    background: linear-gradient(135deg, #6c63ff 0%, #3f51b5 100%);
    border-radius: 16px;
    padding: 1.5rem;
    color: white;
    text-align: center;
  }
  .loan-amount { font-size: 40px; font-weight: 700; margin: 0.3rem 0; }
  .loan-label  { font-size: 13px; opacity: 0.85; }
  .loan-detail { font-size: 13px; margin-top: 0.8rem; opacity: 0.9; }

  /* Sidebar */
  section[data-testid="stSidebar"] { background: #1a1a2e; }
  section[data-testid="stSidebar"] .stMarkdown h1,
  section[data-testid="stSidebar"] .stMarkdown h2,
  section[data-testid="stSidebar"] .stMarkdown h3,
  section[data-testid="stSidebar"] label { color: #e0e0e0 !important; }
  section[data-testid="stSidebar"] .stSlider label { color: #b0b0c0 !important; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────
def score_color(score):
    if score >= 750: return "#2e7d32"
    if score >= 650: return "#558b2f"
    if score >= 550: return "#f9a825"
    if score >= 450: return "#e65100"
    return "#c62828"

def score_band(score):
    if score >= 750: return "Excellent"
    if score >= 650: return "Good"
    if score >= 550: return "Fair"
    if score >= 450: return "Poor"
    return "Very Poor"

def gauge_chart(score):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={"x": [0, 1], "y": [0, 1]},
        number={"font": {"size": 52, "color": score_color(score)}, "suffix": ""},
        gauge={
            "axis": {"range": [300, 900], "tickwidth": 1,
                     "tickvals": [300, 450, 550, 650, 750, 900],
                     "ticktext": ["300", "Poor", "Fair", "Good", "Excellent", "900"],
                     "tickfont": {"size": 11}},
            "bar":  {"color": score_color(score), "thickness": 0.28},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [300, 450], "color": "#ffebee"},
                {"range": [450, 550], "color": "#fff3e0"},
                {"range": [550, 650], "color": "#fffde7"},
                {"range": [650, 750], "color": "#f1f8e9"},
                {"range": [750, 900], "color": "#e8f5e9"},
            ],
            "threshold": {"line": {"color": score_color(score), "width": 3},
                          "thickness": 0.8, "value": score},
        }
    ))
    fig.update_layout(height=260, margin=dict(t=20, b=10, l=20, r=20),
                      paper_bgcolor="white", font_family="sans-serif")
    return fig

def feature_importance_chart(top_features, feature_values):
    labels, importances = zip(*top_features)
    # Friendly names
    name_map = {
        "bill_score":           "Bill payment score",
        "savings_ratio_avg":    "Avg savings ratio",
        "fraud_risk":           "Fraud risk",
        "behavior_mismatch":    "Behavioral mismatch",
        "income_slope":         "Income trend",
        "expense_ratio_avg":    "Avg expense ratio",
        "deficit_months":       "Deficit months",
        "balance_to_income":    "Balance-to-income",
        "income_volatility":    "Income volatility",
        "reference_score":      "Reference score",
        "job_stability_years":  "Job stability",
        "actual_savings_ratio": "Savings ratio",
        "income_mean":          "Average income",
        "expense_mean":         "Average expenses",
        "income_m6_vs_m1":      "Income growth (6m)",
        "savings_trend":        "Savings trend",
        "upi_txn":              "Transaction activity",
        "late_income_ratio":    "Late vs early income",
        "income_shock_down":    "Income shock (downside)",
        "income_mom_volatility": "Income month-to-month vol.",
        "expense_burstiness":   "Expense swing (burstiness)",
        "net_cashflow_volatility": "Net cashflow volatility",
        "savings_claim_gap":    "Claimed vs actual savings gap",
    }
    friendly = [name_map.get(l, l) for l in labels]
    colors = ["#6c63ff"] * len(importances)

    fig = go.Figure(go.Bar(
        x=list(importances)[::-1],
        y=friendly[::-1],
        orientation="h",
        marker_color=colors[::-1],
        marker_line_width=0,
        text=[f"{v:.3f}" for v in importances][::-1],
        textposition="outside",
        textfont={"size": 11},
    ))
    fig.update_layout(
        height=320,
        margin=dict(t=10, b=10, l=10, r=60),
        xaxis={"title": "Importance", "showgrid": True, "gridcolor": "#f0f0f0"},
        yaxis={"showgrid": False},
        paper_bgcolor="white",
        plot_bgcolor="white",
        font_family="sans-serif",
        font_size=12,
    )
    return fig

def signal_radar(feat):
    # Normalise key signals to 0-1 (higher = better)
    categories = ["Bill score", "Savings", "Income trend",
                  "Low fraud", "References", "Job stability", "Low expenses"]
    values = [
        feat["bill_score"],
        max(min(feat["savings_ratio_avg"] / 0.4, 1), 0),
        max(min((feat["income_slope"] + 0.1) / 0.2, 1), 0),
        1 - feat["fraud_risk"],
        feat["reference_score"],
        min(feat["job_stability_years"] / 9, 1),
        max(1 - feat["expense_ratio_avg"], 0),
    ]
    values += values[:1]
    cats = categories + [categories[0]]

    fig = go.Figure(go.Scatterpolar(
        r=values, theta=cats, fill="toself",
        fillcolor="rgba(108,99,255,0.15)",
        line={"color": "#6c63ff", "width": 2},
        marker={"size": 5, "color": "#6c63ff"},
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1],
                            tickfont={"size": 9}, gridcolor="#eee"),
            angularaxis=dict(tickfont={"size": 11}),
            bgcolor="white",
        ),
        height=300,
        margin=dict(t=20, b=20, l=40, r=40),
        paper_bgcolor="white",
        showlegend=False,
        font_family="sans-serif",
    )
    return fig

def income_expense_chart(raw):
    months = [f"M{i}" for i in range(1, 7)]
    incomes  = [raw[f"income_m{i}"]  for i in range(1, 7)]
    expenses = [raw[f"expense_m{i}"] for i in range(1, 7)]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=months, y=incomes,  name="Income",
                             line={"color": "#2e7d32", "width": 2.5},
                             fill=None, mode="lines+markers",
                             marker={"size": 6}))
    fig.add_trace(go.Scatter(x=months, y=expenses, name="Expenses",
                             line={"color": "#c62828", "width": 2.5},
                             fill="tonexty",
                             fillcolor="rgba(198,40,40,0.07)",
                             mode="lines+markers",
                             marker={"size": 6}))
    fig.update_layout(
        height=240,
        margin=dict(t=15, b=15, l=10, r=10),
        xaxis={"showgrid": False},
        yaxis={"title": "₹", "gridcolor": "#f5f5f5"},
        legend={"orientation": "h", "y": -0.15},
        paper_bgcolor="white",
        plot_bgcolor="white",
        font_family="sans-serif",
        font_size=12,
    )
    return fig

def model_confidence_chart(model_probs):
    names  = list(model_probs.keys())
    scores = [round((1 - v) * 600 + 300) for v in model_probs.values()]
    colors = [score_color(s) for s in scores]

    fig = go.Figure(go.Bar(
        x=names, y=scores,
        marker_color=colors,
        text=scores, textposition="outside",
        width=0.4,
    ))
    fig.update_layout(
        height=220,
        margin=dict(t=15, b=15, l=10, r=10),
        yaxis={"range": [200, 950], "title": "Score", "gridcolor": "#f5f5f5"},
        xaxis={"showgrid": False},
        paper_bgcolor="white",
        plot_bgcolor="white",
        font_family="sans-serif",
        font_size=13,
    )
    return fig


# ═══════════════════════════════════════════════════════════════
# SIDEBAR — INPUT FORM
# ═══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📋 Applicant Profile")
    st.markdown("---")

    st.markdown("### 💰 Monthly Income (₹)")
    inc_cols = st.columns(2)
    income = {}
    for i in range(1, 7):
        col = inc_cols[(i - 1) % 2]
        income[f"income_m{i}"] = col.number_input(
            f"Month {i}", min_value=0, max_value=500000,
            value=35000 + (i - 1) * 1500, step=500, key=f"inc{i}"
        )

    st.markdown("### 💸 Monthly Expenses (₹)")
    exp_cols = st.columns(2)
    expenses = {}
    for i in range(1, 7):
        col = exp_cols[(i - 1) % 2]
        expenses[f"expense_m{i}"] = col.number_input(
            f"Month {i}", min_value=0, max_value=500000,
            value=22000 + (i - 1) * 500, step=500, key=f"exp{i}"
        )

    st.markdown("### 🏦 Financial Profile")
    balance             = st.number_input("Account balance (₹)", 0, 2000000, 45000, 1000)
    bill_score          = st.slider("Bill payment score", 0.30, 1.0, 0.78, 0.01,
                                     help="0.3 = poor, 1.0 = perfect")
    upi_txn             = st.slider("Monthly UPI transactions", 10, 400, 180, 5)
    actual_savings_ratio= st.slider("Actual savings ratio", -0.1, 0.4, 0.18, 0.01,
                                     help="(income − expenses) / income")

    st.markdown("### 🧠 Behavioral")
    claimed_saver       = st.selectbox("Claims to be a saver?", [1, 0],
                                        format_func=lambda x: "Yes" if x else "No")
    behavior_mismatch   = st.slider("Behavior mismatch", 0.0, 1.0, 0.1, 0.05,
                                     help="0 = consistent, 1 = highly inconsistent")
    fraud_risk          = st.slider("Fraud / anomaly risk", 0.0, 1.0, 0.15, 0.05)

    st.markdown("### 👥 Social & Employment")
    reference_score     = st.slider("Reference reliability", 0.30, 1.0, 0.72, 0.01)
    job_stability_years = st.slider("Job stability (years)", 0, 9, 3, 1)

    st.markdown("---")
    run_btn = st.button("🔍  Analyse & Score", use_container_width=True, type="primary")

    # Quick presets
    st.markdown("#### Quick presets")
    p_col1, p_col2, p_col3 = st.columns(3)
    preset_strong = p_col1.button("✅ Strong", use_container_width=True)
    preset_medium = p_col2.button("⚠️ Fair",   use_container_width=True)
    preset_weak   = p_col3.button("❌ Risky",  use_container_width=True)


# ═══════════════════════════════════════════════════════════════
# PRESET VALUES
# ═══════════════════════════════════════════════════════════════
def get_raw(override=None):
    base = {**income, **expenses,
            "balance":              balance,
            "bill_score":           bill_score,
            "upi_txn":              upi_txn,
            "claimed_saver":        claimed_saver,
            "actual_savings_ratio": actual_savings_ratio,
            "behavior_mismatch":    behavior_mismatch,
            "reference_score":      reference_score,
            "job_stability_years":  job_stability_years,
            "fraud_risk":           fraud_risk}
    if override:
        base.update(override)
    return base

PRESETS = {
    "strong": {
        **{f"income_m{i}":  55000 + i * 1000 for i in range(1, 7)},
        **{f"expense_m{i}": 25000 for i in range(1, 7)},
        "balance": 120000, "bill_score": 0.95, "upi_txn": 280,
        "claimed_saver": 1, "actual_savings_ratio": 0.30,
        "behavior_mismatch": 0.05, "reference_score": 0.90,
        "job_stability_years": 7, "fraud_risk": 0.05,
    },
    "medium": {
        **{f"income_m{i}":  38000 for i in range(1, 7)},
        **{f"expense_m{i}": 26000 for i in range(1, 7)},
        "balance": 40000, "bill_score": 0.62, "upi_txn": 140,
        "claimed_saver": 1, "actual_savings_ratio": 0.14,
        "behavior_mismatch": 0.30, "reference_score": 0.55,
        "job_stability_years": 3, "fraud_risk": 0.30,
    },
    "weak": {
        **{f"income_m{i}":  28000 - i * 500 for i in range(1, 7)},
        **{f"expense_m{i}": 27000 + i * 300 for i in range(1, 7)},
        "balance": 5000, "bill_score": 0.35, "upi_txn": 40,
        "claimed_saver": 1, "actual_savings_ratio": -0.05,
        "behavior_mismatch": 0.85, "reference_score": 0.32,
        "job_stability_years": 0, "fraud_risk": 0.70,
    },
}

active_raw = None
if preset_strong: active_raw = PRESETS["strong"]
if preset_medium: active_raw = PRESETS["medium"]
if preset_weak:   active_raw = PRESETS["weak"]
if run_btn:       active_raw = get_raw()


# ═══════════════════════════════════════════════════════════════
# MAIN PANEL
# ═══════════════════════════════════════════════════════════════
st.markdown("# 📊 CreditIQ — Alternative Credit Scoring")
st.caption("AI-powered credit evaluation for applicants without a traditional credit history")

if active_raw is None:
    # Welcome screen
    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    c1.info("**Fill in** the applicant profile on the left sidebar")
    c2.info("**Or** click a Quick Preset to see a sample result instantly")
    c3.info("**Hit** Analyse & Score to run the full ML pipeline")

    st.markdown("---")
    st.markdown("### How it works")
    w1, w2, w3, w4 = st.columns(4)
    w1.markdown("**1. Input**\n\nEnter 6 months of income, expenses, and behavioral signals")
    w2.markdown("**2. Pipeline**\n\nFeature engineering → ensemble model → rule engine")
    w3.markdown("**3. Score**\n\nCredit score 300–900 with approve / reject decision")
    w4.markdown("**4. Explain**\n\nSee exactly which signals drove the score and how to improve")
    st.stop()

# ── Run scoring ────────────────────────────────────────────────
with st.spinner("Running credit analysis..."):
    try:
        result = score_applicant(active_raw)
    except Exception as e:
        st.error(f"Scoring error: {e}\n\nMake sure you ran `python train_model.py` first.")
        st.stop()

score     = result["credit_score"]
decision  = result["decision"]
feat      = result["feature_values"]
elig      = result["eligibility"]
tips      = result["improvement_tips"]
rules     = result["hard_rules"]
top_feats = result["top_features"]
m_probs   = result["model_probs"]
disc      = result.get("model_disagreement")
conf_band = result.get("confidence_band", "")
shap_pos  = result.get("shap_positive") or []
shap_neg  = result.get("shap_negative") or []
cfacts    = result.get("counterfactuals") or []
p_uncal   = result.get("prob_default_uncalibrated")

# ═══════════════════════════════════════════════════════════════
# ROW 1 — Score + Gauge + Loan + Model agreement
# ═══════════════════════════════════════════════════════════════
r1c1, r1c2, r1c3 = st.columns([1.1, 1.4, 1.1])

with r1c1:
    st.markdown('<p class="section-title">Credit Score</p>', unsafe_allow_html=True)
    badge_cls = "badge-approve" if decision == "APPROVE" else "badge-reject"
    badge_lbl = "✅ Approved" if decision == "APPROVE" else "❌ Rejected"
    st.plotly_chart(gauge_chart(score), use_container_width=True, config={"displayModeBar": False})
    st.markdown(
        f'<div style="text-align:center;">'
        f'<span class="{badge_cls}">{badge_lbl}</span><br>'
        f'<span style="color:{score_color(score)};font-weight:700;font-size:16px">'
        f'{score_band(score)}</span>'
        f'</div>', unsafe_allow_html=True
    )
    if rules:
        st.markdown("---")
        st.markdown("**⚠️ Hard rules triggered:**")
        for r in rules:
            st.markdown(f'<div class="rule-card">⚠ {r}</div>', unsafe_allow_html=True)

with r1c2:
    st.markdown('<p class="section-title">6-Month Financial Trend</p>', unsafe_allow_html=True)
    st.plotly_chart(income_expense_chart(active_raw), use_container_width=True,
                    config={"displayModeBar": False})

    # Key metrics row
    m1, m2, m3 = st.columns(3)
    m1.metric("Avg income",   f"₹{feat['income_mean']:,.0f}")
    m2.metric("Savings ratio",f"{feat['savings_ratio_avg']:.0%}")
    m3.metric("Deficit months", f"{feat['deficit_months']}/6")

with r1c3:
    st.markdown('<p class="section-title">Loan Eligibility</p>', unsafe_allow_html=True)
    if elig["max_loan"] > 0:
        st.markdown(
            f'<div class="loan-card">'
            f'<div class="loan-label">Maximum loan amount</div>'
            f'<div class="loan-amount">₹{elig["max_loan"]:,.0f}</div>'
            f'<div class="loan-detail">'
            f'Interest rate: <b>{elig["interest"]}% p.a.</b><br>'
            f'Max tenure: <b>{elig["tenure_months"]} months</b>'
            f'</div></div>', unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="loan-card" style="background:linear-gradient(135deg,#c62828,#b71c1c)">'
            '<div class="loan-label">Loan eligibility</div>'
            '<div class="loan-amount" style="font-size:28px">Not eligible</div>'
            '<div class="loan-detail">Score must be above 450 to qualify</div>'
            '</div>', unsafe_allow_html=True
        )

    st.markdown("---")
    st.markdown('<p class="section-title">Model agreement</p>', unsafe_allow_html=True)
    st.plotly_chart(model_confidence_chart(m_probs), use_container_width=True,
                    config={"displayModeBar": False})
    st.caption("Individual model scores — all three should agree for high confidence")


# ═══════════════════════════════════════════════════════════════
# ROW 1b — Uncertainty, calibration, SHAP, counterfactuals
# ═══════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown('<p class="section-title">Uncertainty, calibration & SHAP</p>', unsafe_allow_html=True)
u1, u2, u3 = st.columns(3)

def _shap_label(name):
    nm = {
        "bill_score": "Bill payment score",
        "savings_ratio_avg": "Avg savings ratio",
        "fraud_risk": "Fraud risk",
        "late_income_ratio": "Late vs early income",
        "expense_burstiness": "Expense burstiness",
        "net_cashflow_volatility": "Net cashflow vol.",
        "savings_claim_gap": "Savings claim gap",
    }
    return nm.get(name, name.replace("_", " "))

with u1:
    if disc is not None:
        st.metric("Across-model disagreement (std of p_default)", f"{disc:.3f}")
        st.caption(
            f"Agreement band: **{conf_band}** — lower std means the three base models agree."
        )
    if p_uncal is not None:
        st.caption(
            f"Stacked (pre-calibration) default p: **{p_uncal:.3f}** vs calibrated **{result['prob_default']:.3f}**"
        )
    if result.get("decision_threshold_note"):
        st.caption(result["decision_threshold_note"])

with u2:
    st.markdown("**SHAP — increases default risk**")
    if not shap_pos:
        st.caption("Install `shap` for per-applicant SHAP (see requirements.txt).")
    else:
        for fname, val in shap_pos:
            st.markdown(f"• {_shap_label(fname)}: `{val:+.3f}`")

with u3:
    st.markdown("**SHAP — decreases default risk**")
    if not shap_neg:
        st.caption("—")
    else:
        for fname, val in shap_neg:
            st.markdown(f"• {_shap_label(fname)}: `{val:+.3f}`")

if cfacts:
    st.markdown("**What-if scenarios (re-scored)**")
    cols = st.columns(min(len(cfacts), 3))
    for i, cf in enumerate(cfacts):
        with cols[i % len(cols)]:
            d = cf.get("delta", 0)
            st.info(
                f"{cf['label']}\n\n"
                f"Projected score: **{cf['credit_score']}** "
                f"({d:+d} vs current)"
            )


# ═══════════════════════════════════════════════════════════════
# ROW 2 — Signal radar + Feature importance
# ═══════════════════════════════════════════════════════════════
st.markdown("---")
r2c1, r2c2 = st.columns([1, 1.4])

with r2c1:
    st.markdown('<p class="section-title">Signal Analysis</p>', unsafe_allow_html=True)
    st.plotly_chart(signal_radar(feat), use_container_width=True,
                    config={"displayModeBar": False})
    st.caption("Each axis normalised 0–1 (outer = stronger). The shaded area is this applicant's profile.")

with r2c2:
    st.markdown('<p class="section-title">What drove this score — top features</p>',
                unsafe_allow_html=True)
    st.plotly_chart(feature_importance_chart(top_feats, feat), use_container_width=True,
                    config={"displayModeBar": False})
    st.caption("Feature importance from the ensemble (Random Forest + XGBoost average).")


# ═══════════════════════════════════════════════════════════════
# ROW 3 — How to improve + detailed signal breakdown
# ═══════════════════════════════════════════════════════════════
st.markdown("---")
r3c1, r3c2 = st.columns([1.1, 1])

with r3c1:
    st.markdown('<p class="section-title">How to improve your score</p>',
                unsafe_allow_html=True)
    if not tips:
        st.success("Great profile! All key signals are strong.")
    for tip_title, tip_val, tip_text in tips:
        st.markdown(
            f'<div class="tip-card">'
            f'<div class="tip-title">↑ {tip_title}</div>'
            f'<div class="tip-text">{tip_text}</div>'
            f'</div>', unsafe_allow_html=True
        )

with r3c2:
    st.markdown('<p class="section-title">Detailed signal breakdown</p>',
                unsafe_allow_html=True)

    def signal_row(label, value, fmt="pct", good_high=True, lo=0, hi=1):
        pct = (value - lo) / max(hi - lo, 0.001)
        pct = max(0, min(1, pct))
        bar_pct = int(pct * 100)
        if good_high:
            color = "#2e7d32" if pct > 0.6 else ("#f9a825" if pct > 0.35 else "#c62828")
        else:
            color = "#c62828" if pct > 0.6 else ("#f9a825" if pct > 0.35 else "#2e7d32")

        if fmt == "pct":   display = f"{value:.0%}"
        elif fmt == "inr": display = f"₹{value:,.0f}"
        elif fmt == "num": display = f"{value:.2f}"
        elif fmt == "int": display = str(int(value))
        else:              display = str(value)

        st.markdown(
            f'<div style="margin-bottom:10px">'
            f'<div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:3px">'
            f'<span style="color:#555">{label}</span>'
            f'<span style="font-weight:600;color:{color}">{display}</span></div>'
            f'<div style="background:#f0f0f0;border-radius:4px;height:7px">'
            f'<div style="width:{bar_pct}%;background:{color};height:100%;border-radius:4px"></div>'
            f'</div></div>', unsafe_allow_html=True
        )

    signal_row("Bill payment score",  feat["bill_score"],          "num", True,  0.30, 1.0)
    signal_row("Savings ratio (avg)", feat["savings_ratio_avg"],   "pct", True, -0.1, 0.4)
    signal_row("Expense ratio (avg)", feat["expense_ratio_avg"],   "pct", False, 0.5, 1.1)
    signal_row("Income trend (slope)",feat["income_slope"],        "num", True, -0.2, 0.15)
    signal_row("Fraud risk",          feat["fraud_risk"],          "pct", False, 0.0, 1.0)
    signal_row("Behavior mismatch",   feat["behavior_mismatch"],   "num", False, 0.0, 1.0)
    signal_row("Reference score",     feat["reference_score"],     "num", True,  0.3, 1.0)
    signal_row("Job stability (yrs)", feat["job_stability_years"], "int", True,  0,   9)
    signal_row("Balance-to-income",   feat["balance_to_income"],   "num", True,  0,   2)
    signal_row("Deficit months",      feat["deficit_months"],      "int", False, 0,   6)


# ═══════════════════════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════════════════════
st.markdown("---")
st.caption(
    "CreditIQ — Academic demo project. "
    "Stacked ensemble (LR + RF + booster) with isotonic calibration, cost-sensitive threshold, "
    "SHAP explanations, and sequence-based features. Score range 300–900. Not for commercial use."
)
