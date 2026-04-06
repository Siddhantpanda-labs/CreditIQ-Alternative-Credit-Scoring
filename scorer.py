"""
scorer.py
---------
Stateless scoring engine. Takes a dict of raw user inputs,
runs the full pipeline, returns a structured result dict.
Used by app.py — no Streamlit imports here.
"""

import numpy as np
import pickle, os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "ensemble.pkl")

# ── Load once at module import ─────────────────────────────────────────────
_artifacts = None

def _load():
    global _artifacts
    if _artifacts is None:
        with open(MODEL_PATH, "rb") as f:
            _artifacts = pickle.load(f)
    return _artifacts


# ── Feature engineering (mirrors clean_dataset.py logic) ──────────────────
def engineer_features(raw: dict) -> dict:
    """
    raw keys expected:
      income_m1..6, expense_m1..6,
      balance, bill_score, upi_txn, claimed_saver,
      actual_savings_ratio, behavior_mismatch,
      reference_score, job_stability_years, fraud_risk
    Returns full feature dict matching FEATURE_COLS.
    """
    months = np.arange(1, 7)

    incomes  = np.array([max(raw[f"income_m{i}"],  0) for i in range(1, 7)], dtype=float)
    expenses = np.array([max(raw[f"expense_m{i}"], 0) for i in range(1, 7)], dtype=float)

    income_mean  = incomes.mean()
    expense_mean = expenses.mean()

    def slope(vals):
        m = vals.mean()
        if m == 0: return 0.0
        s = float(np.polyfit(months, vals, 1)[0])
        return round(s / m, 6)

    def volatility(vals):
        m = vals.mean()
        if m == 0: return 0.0
        return round(float(vals.std() / m), 6)

    income_slope      = slope(incomes)
    income_volatility = volatility(incomes)
    income_m6_vs_m1   = round((incomes[5] - incomes[0]) / max(incomes[0], 1), 4)
    expense_slope     = slope(expenses)
    expense_volatility= volatility(expenses)
    savings_trend     = round(income_slope - expense_slope, 6)
    expense_ratio_avg = round(expense_mean / max(income_mean, 1), 4)
    savings_ratio_avg = round(1 - expense_ratio_avg, 4)
    balance_to_income = round(raw["balance"] / max(income_mean, 1), 4)
    deficit_months    = int(sum(expenses[i] > incomes[i] for i in range(6)))

    feat = {
        "balance":              raw["balance"],
        "bill_score":           raw["bill_score"],
        "upi_txn":              raw["upi_txn"],
        "claimed_saver":        raw["claimed_saver"],
        "actual_savings_ratio": raw["actual_savings_ratio"],
        "behavior_mismatch":    raw["behavior_mismatch"],
        "reference_score":      raw["reference_score"],
        "job_stability_years":  raw["job_stability_years"],
        "fraud_risk":           raw["fraud_risk"],
        "income_mean":          round(income_mean, 2),
        "income_slope":         income_slope,
        "income_volatility":    income_volatility,
        "income_m6_vs_m1":      income_m6_vs_m1,
        "expense_mean":         round(expense_mean, 2),
        "expense_slope":        expense_slope,
        "expense_volatility":   expense_volatility,
        "savings_trend":        savings_trend,
        "expense_ratio_avg":    expense_ratio_avg,
        "savings_ratio_avg":    savings_ratio_avg,
        "balance_to_income":    balance_to_income,
        "deficit_months":       deficit_months,
    }
    return feat


# ── Hard rule engine ───────────────────────────────────────────────────────
def apply_rules(feat: dict) -> list:
    """Returns list of triggered rule strings (empty = no hard violations)."""
    triggered = []
    if feat["expense_ratio_avg"] > 1.0:
        triggered.append("Expenses exceed income on average")
    if feat["bill_score"] < 0.35:
        triggered.append("Bill payment score critically low")
    if feat["fraud_risk"] > 0.75:
        triggered.append("High fraud / anomaly risk detected")
    if feat["deficit_months"] >= 5:
        triggered.append("In deficit for 5+ of last 6 months")
    if feat["savings_ratio_avg"] < -0.05:
        triggered.append("Persistent negative savings ratio")
    return triggered


# ── Score → 300-900 normalisation ─────────────────────────────────────────
def to_credit_score(prob_default: float) -> int:
    """Map probability of default [0,1] to credit score [300,900]."""
    score = 900 - (prob_default ** 0.6) * 600
    return int(np.clip(score, 300, 900))


# ── Loan eligibility ───────────────────────────────────────────────────────
def loan_eligibility(credit_score: int, income_mean: float, expense_ratio: float) -> dict:
    disposable = income_mean * max(1 - expense_ratio, 0)
    if credit_score >= 750:
        multiplier, rate, tenure = 36, 10.5, 60
    elif credit_score >= 650:
        multiplier, rate, tenure = 24, 13.5, 48
    elif credit_score >= 550:
        multiplier, rate, tenure = 12, 17.0, 36
    elif credit_score >= 450:
        multiplier, rate, tenure = 6,  22.0, 24
    else:
        multiplier, rate, tenure = 0,  0,    0

    max_loan = round(disposable * multiplier / 1000) * 1000 if multiplier > 0 else 0
    return {
        "max_loan":   max_loan,
        "interest":   rate,
        "tenure_months": tenure,
    }


# ── Improvement tips ───────────────────────────────────────────────────────
def improvement_tips(feat: dict, importance: dict) -> list:
    tips = []

    if feat["bill_score"] < 0.7:
        tips.append(("Bill payments", feat["bill_score"],
            "Pay all utility, rent, and subscription bills on time every month. "
            "Even 3 consecutive on-time months can lift your score noticeably."))

    if feat["savings_ratio_avg"] < 0.15:
        tips.append(("Savings ratio", feat["savings_ratio_avg"],
            "Try to save at least 15–20% of income. Cut discretionary spending "
            "or increase income. This is the single strongest score driver."))

    if feat["behavior_mismatch"] > 0.5:
        tips.append(("Data consistency", feat["behavior_mismatch"],
            "Your declared saving habits don't match your actual financial data. "
            "Consistent behavior over 3–6 months will close this gap."))

    if feat["fraud_risk"] > 0.4:
        tips.append(("Fraud / anomaly risk", feat["fraud_risk"],
            "Sudden income spikes without matching balance growth look suspicious. "
            "Maintain stable, predictable financial patterns."))

    if feat["income_slope"] < 0:
        tips.append(("Income trend", feat["income_slope"],
            "Your income has been declining over the last 6 months. "
            "Stabilising income before applying will significantly improve your score."))

    if feat["deficit_months"] >= 2:
        tips.append(("Deficit months", feat["deficit_months"],
            f"You spent more than you earned in {feat['deficit_months']} of the last "
            "6 months. Reducing expenses to stay below income every month is critical."))

    if feat["reference_score"] < 0.5:
        tips.append(("Social references", feat["reference_score"],
            "Add 2–3 verifiable personal or professional references. "
            "This adds a trust signal when financial data is thin."))

    if feat["job_stability_years"] < 2:
        tips.append(("Employment stability", feat["job_stability_years"],
            "Lenders favour applicants with 2+ years at the same job or business. "
            "Avoid switching jobs before applying."))

    # Sort by importance of the underlying feature
    imp_map = {
        "Bill payments":        importance.get("bill_score", 0),
        "Savings ratio":        importance.get("savings_ratio_avg", 0),
        "Data consistency":     importance.get("behavior_mismatch", 0),
        "Fraud / anomaly risk": importance.get("fraud_risk", 0),
        "Income trend":         importance.get("income_slope", 0),
        "Deficit months":       importance.get("deficit_months", 0),
        "Social references":    importance.get("reference_score", 0),
        "Employment stability": importance.get("job_stability_years", 0),
    }
    tips.sort(key=lambda t: imp_map.get(t[0], 0), reverse=True)
    return tips[:5]


# ── Main scoring function ──────────────────────────────────────────────────
def score_applicant(raw: dict) -> dict:
    """
    Main entry point. Takes raw input dict, returns full result dict.
    """
    arts = _load()
    feat      = engineer_features(raw)
    feat_cols = arts["feature_cols"]

    X = np.array([[feat[c] for c in feat_cols]])
    X_sc = arts["scaler"].transform(X)

    p_lr  = arts["lr"].predict_proba(X_sc)[0, 1]
    p_rf  = arts["rf"].predict_proba(X)[0, 1]
    p_xgb = arts["xgb"].predict_proba(X)[0, 1]
    prob_default = 0.25 * p_lr + 0.35 * p_rf + 0.40 * p_xgb

    hard_rules = apply_rules(feat)
    if hard_rules:
        prob_default = min(prob_default + 0.15 * len(hard_rules), 0.95)

    credit_score = to_credit_score(prob_default)
    threshold    = arts["threshold"]
    decision     = "APPROVE" if prob_default < threshold and not hard_rules else "REJECT"

    importance   = arts["feature_importance"]

    # Top contributing features (by importance × normalised feature value)
    feat_vals    = {c: feat[c] for c in feat_cols}
    contrib      = {c: importance[c] for c in feat_cols}
    top_features = sorted(contrib.items(), key=lambda x: x[1], reverse=True)[:8]

    eligibility  = loan_eligibility(credit_score, feat["income_mean"],
                                    feat["expense_ratio_avg"])
    tips         = improvement_tips(feat, importance)

    return {
        "credit_score":   credit_score,
        "prob_default":   round(prob_default, 4),
        "decision":       decision,
        "hard_rules":     hard_rules,
        "feature_values": feat_vals,
        "top_features":   top_features,
        "eligibility":    eligibility,
        "improvement_tips": tips,
        "model_probs":    {"LR": round(p_lr,4), "RF": round(p_rf,4),
                           arts["xgb_name"]: round(p_xgb,4)},
        "importance":     importance,
        "feature_cols":   feat_cols,
    }
