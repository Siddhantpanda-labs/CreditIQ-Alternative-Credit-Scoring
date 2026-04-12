"""
scorer.py
---------
Stateless scoring engine. Takes a dict of raw user inputs,
runs the full pipeline, returns a structured result dict.
Used by app.py — no Streamlit imports here.
"""

from __future__ import annotations

import os
import pickle

import numpy as np

from feature_signals import extended_signals_from_monthly

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "ensemble.pkl")

_artifacts = None


def _load():
    global _artifacts
    if _artifacts is None:
        with open(MODEL_PATH, "rb") as f:
            _artifacts = pickle.load(f)
    return _artifacts


def engineer_features(raw: dict) -> dict:
    months = np.arange(1, 7)

    incomes = np.array([max(raw[f"income_m{i}"], 0) for i in range(1, 7)], dtype=float)
    expenses = np.array([max(raw[f"expense_m{i}"], 0) for i in range(1, 7)], dtype=float)

    income_mean = incomes.mean()
    expense_mean = expenses.mean()

    def slope(vals):
        m = vals.mean()
        if m == 0:
            return 0.0
        s = float(np.polyfit(months, vals, 1)[0])
        return round(s / m, 6)

    def volatility(vals):
        m = vals.mean()
        if m == 0:
            return 0.0
        return round(float(vals.std() / m), 6)

    income_slope = slope(incomes)
    income_volatility = volatility(incomes)
    income_m6_vs_m1 = round((incomes[5] - incomes[0]) / max(incomes[0], 1), 4)
    expense_slope = slope(expenses)
    expense_volatility = volatility(expenses)
    savings_trend = round(income_slope - expense_slope, 6)
    expense_ratio_avg = round(expense_mean / max(income_mean, 1), 4)
    savings_ratio_avg = round(1 - expense_ratio_avg, 4)
    balance_to_income = round(raw["balance"] / max(income_mean, 1), 4)
    deficit_months = int(sum(expenses[i] > incomes[i] for i in range(6)))

    feat = {
        "balance": raw["balance"],
        "bill_score": raw["bill_score"],
        "upi_txn": raw["upi_txn"],
        "claimed_saver": raw["claimed_saver"],
        "actual_savings_ratio": raw["actual_savings_ratio"],
        "behavior_mismatch": raw["behavior_mismatch"],
        "reference_score": raw["reference_score"],
        "job_stability_years": raw["job_stability_years"],
        "fraud_risk": raw["fraud_risk"],
        "income_mean": round(income_mean, 2),
        "income_slope": income_slope,
        "income_volatility": income_volatility,
        "income_m6_vs_m1": income_m6_vs_m1,
        "expense_mean": round(expense_mean, 2),
        "expense_slope": expense_slope,
        "expense_volatility": expense_volatility,
        "savings_trend": savings_trend,
        "expense_ratio_avg": expense_ratio_avg,
        "savings_ratio_avg": savings_ratio_avg,
        "balance_to_income": balance_to_income,
        "deficit_months": deficit_months,
    }
    feat.update(
        extended_signals_from_monthly(
            incomes,
            expenses,
            raw["actual_savings_ratio"],
            savings_ratio_avg,
        )
    )
    return feat


def apply_rules(feat: dict, arts: dict) -> list:
    """Hard rules; cutoffs from training quantiles when artifact_version >= 2."""
    triggered = []
    rt = arts.get("rule_thresholds") or {}
    v = int(arts.get("artifact_version", 1))

    exp_max = float(rt.get("expense_ratio_max", 1.0))
    if feat["expense_ratio_avg"] > exp_max:
        triggered.append("Expenses exceed income on average")

    bill_min = float(rt.get("bill_score_min", 0.35)) if v >= 2 else 0.35
    if feat["bill_score"] < bill_min:
        triggered.append("Bill payment score critically low (data-driven cutoff)")

    fraud_max = float(rt.get("fraud_risk_max", 0.75)) if v >= 2 else 0.75
    if feat["fraud_risk"] > fraud_max:
        triggered.append("High fraud / anomaly risk detected (data-driven cutoff)")

    def_min = int(rt.get("deficit_months_min", 5)) if v >= 2 else 5
    if feat["deficit_months"] >= def_min:
        triggered.append(f"In deficit for {def_min}+ of last 6 months")

    sav_cut = float(rt.get("savings_ratio_hard", -0.05)) if v >= 2 else -0.05
    if feat["savings_ratio_avg"] < sav_cut:
        triggered.append("Persistent weak / negative savings pattern")

    return triggered


def to_credit_score(prob_default: float) -> int:
    score = 900 - (prob_default**0.6) * 600
    return int(np.clip(score, 300, 900))


def loan_eligibility(credit_score: int, income_mean: float, expense_ratio: float) -> dict:
    disposable = income_mean * max(1 - expense_ratio, 0)
    if credit_score >= 750:
        multiplier, rate, tenure = 36, 10.5, 60
    elif credit_score >= 650:
        multiplier, rate, tenure = 24, 13.5, 48
    elif credit_score >= 550:
        multiplier, rate, tenure = 12, 17.0, 36
    elif credit_score >= 450:
        multiplier, rate, tenure = 6, 22.0, 24
    else:
        multiplier, rate, tenure = 0, 0, 0

    max_loan = round(disposable * multiplier / 1000) * 1000 if multiplier > 0 else 0
    return {
        "max_loan": max_loan,
        "interest": rate,
        "tenure_months": tenure,
    }


def improvement_tips(feat: dict, importance: dict) -> list:
    tips = []

    if feat["bill_score"] < 0.7:
        tips.append(
            (
                "Bill payments",
                feat["bill_score"],
                "Pay all utility, rent, and subscription bills on time every month. "
                "Even 3 consecutive on-time months can lift your score noticeably.",
            )
        )

    if feat["savings_ratio_avg"] < 0.15:
        tips.append(
            (
                "Savings ratio",
                feat["savings_ratio_avg"],
                "Try to save at least 15–20% of income. Cut discretionary spending "
                "or increase income. This is the single strongest score driver.",
            )
        )

    if feat["behavior_mismatch"] > 0.5:
        tips.append(
            (
                "Data consistency",
                feat["behavior_mismatch"],
                "Your declared saving habits don't match your actual financial data. "
                "Consistent behavior over 3–6 months will close this gap.",
            )
        )

    if feat["fraud_risk"] > 0.4:
        tips.append(
            (
                "Fraud / anomaly risk",
                feat["fraud_risk"],
                "Sudden income spikes without matching balance growth look suspicious. "
                "Maintain stable, predictable financial patterns.",
            )
        )

    if feat["income_slope"] < 0:
        tips.append(
            (
                "Income trend",
                feat["income_slope"],
                "Your income has been declining over the last 6 months. "
                "Stabilising income before applying will significantly improve your score.",
            )
        )

    if feat["deficit_months"] >= 2:
        tips.append(
            (
                "Deficit months",
                feat["deficit_months"],
                f"You spent more than you earned in {feat['deficit_months']} of the last "
                "6 months. Reducing expenses to stay below income every month is critical.",
            )
        )

    if feat["reference_score"] < 0.5:
        tips.append(
            (
                "Social references",
                feat["reference_score"],
                "Add 2–3 verifiable personal or professional references. "
                "This adds a trust signal when financial data is thin.",
            )
        )

    if feat["job_stability_years"] < 2:
        tips.append(
            (
                "Employment stability",
                feat["job_stability_years"],
                "Lenders favour applicants with 2+ years at the same job or business. "
                "Avoid switching jobs before applying.",
            )
        )

    imp_map = {
        "Bill payments": importance.get("bill_score", 0),
        "Savings ratio": importance.get("savings_ratio_avg", 0),
        "Data consistency": importance.get("behavior_mismatch", 0),
        "Fraud / anomaly risk": importance.get("fraud_risk", 0),
        "Income trend": importance.get("income_slope", 0),
        "Deficit months": importance.get("deficit_months", 0),
        "Social references": importance.get("reference_score", 0),
        "Employment stability": importance.get("job_stability_years", 0),
    }
    tips.sort(key=lambda t: imp_map.get(t[0], 0), reverse=True)
    return tips[:5]


def _predict_probabilities(X: np.ndarray, arts: dict) -> tuple[float, float, float, float, float]:
    """Returns p_lr, p_rf, p_xgb, prob_uncalibrated_stacked, prob_calibrated."""
    X_sc = arts["scaler"].transform(X)
    p_lr = float(arts["lr"].predict_proba(X_sc)[0, 1])
    p_rf = float(arts["rf"].predict_proba(X)[0, 1])
    p_xgb = float(arts["xgb"].predict_proba(X)[0, 1])

    if int(arts.get("artifact_version", 1)) >= 2:
        P = np.array([[p_lr, p_rf, p_xgb]])
        p_stack = float(arts["meta"].predict_proba(P)[0, 1])
        p_cal = float(arts["isotonic"].predict([p_stack])[0])
        return p_lr, p_rf, p_xgb, p_stack, p_cal

    p_stack = 0.25 * p_lr + 0.35 * p_rf + 0.40 * p_xgb
    return p_lr, p_rf, p_xgb, p_stack, p_stack


def _shap_explanations(X: np.ndarray, feat_cols: list, arts: dict) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """Returns top positive and top negative SHAP values for default class (approx)."""
    try:
        import shap
    except ImportError:
        return [], []

    try:
        explainer = shap.TreeExplainer(arts["xgb"])
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]
        row = np.asarray(sv).reshape(-1)
        if row.shape[0] != len(feat_cols):
            return [], []
        pairs = list(zip(feat_cols, row.tolist()))
        pairs_by_mag = sorted(pairs, key=lambda x: abs(x[1]), reverse=True)
        pos = [(a, b) for a, b in pairs_by_mag if b > 0][:5]
        neg = [(a, b) for a, b in pairs_by_mag if b < 0][:5]
        return pos, neg
    except Exception:
        return [], []


def _counterfactual_scenarios(raw: dict, base_score: int, arts: dict) -> list[dict]:
    """Re-score simple what-if tweaks (same pipeline)."""
    outs = []
    # Stronger bill payment habit
    r1 = dict(raw)
    if r1.get("bill_score", 1) < 0.88:
        r1["bill_score"] = min(0.95, float(r1["bill_score"]) + 0.15)
        f1 = engineer_features(r1)
        X1 = np.array([[f1[c] for c in arts["feature_cols"]]])
        *_, p_cal1 = _predict_probabilities(X1, arts)
        hr1 = apply_rules(f1, arts)
        if hr1:
            p_cal1 = min(p_cal1 + 0.15 * len(hr1), 0.95)
        s1 = to_credit_score(p_cal1)
        outs.append(
            {
                "label": "If bill payment score improved (+0.15)",
                "credit_score": s1,
                "delta": s1 - base_score,
            }
        )

    # Trim discretionary spend ~10% all months
    r2 = dict(raw)
    for i in range(1, 7):
        k = f"expense_m{i}"
        r2[k] = max(0, float(r2[k]) * 0.9)
    f2 = engineer_features(r2)
    X2 = np.array([[f2[c] for c in arts["feature_cols"]]])
    *_, p_cal2 = _predict_probabilities(X2, arts)
    hr2 = apply_rules(f2, arts)
    if hr2:
        p_cal2 = min(p_cal2 + 0.15 * len(hr2), 0.95)
    s2 = to_credit_score(p_cal2)
    if s2 != base_score:
        outs.append(
            {
                "label": "If monthly expenses were ~10% lower for 6 months",
                "credit_score": s2,
                "delta": s2 - base_score,
            }
        )

    return outs[:3]


def score_applicant(raw: dict) -> dict:
    arts = _load()
    feat = engineer_features(raw)
    feat_cols = arts["feature_cols"]

    X = np.array([[feat[c] for c in feat_cols]])
    p_lr, p_rf, p_xgb, p_stack_uncal, prob_default = _predict_probabilities(X, arts)

    hard_rules = apply_rules(feat, arts)
    if hard_rules:
        prob_default = min(prob_default + 0.15 * len(hard_rules), 0.95)

    credit_score = to_credit_score(prob_default)
    threshold = float(arts["threshold"])
    decision = "APPROVE" if prob_default < threshold and not hard_rules else "REJECT"

    importance = arts["feature_importance"]
    feat_vals = {c: feat[c] for c in feat_cols}
    contrib = {c: importance.get(c, 0.0) for c in feat_cols}
    top_features = sorted(contrib.items(), key=lambda x: x[1], reverse=True)[:8]

    eligibility = loan_eligibility(credit_score, feat["income_mean"], feat["expense_ratio_avg"])
    tips = improvement_tips(feat, importance)

    probs_vec = np.array([p_lr, p_rf, p_xgb], dtype=float)
    model_disagreement = float(np.std(probs_vec))
    model_range = float(np.max(probs_vec) - np.min(probs_vec))

    shap_pos, shap_neg = _shap_explanations(X, feat_cols, arts)
    counterfactuals = _counterfactual_scenarios(raw, credit_score, arts)

    out = {
        "credit_score": credit_score,
        "prob_default": round(prob_default, 4),
        "prob_default_uncalibrated": round(p_stack_uncal, 4),
        "decision": decision,
        "hard_rules": hard_rules,
        "feature_values": feat_vals,
        "top_features": top_features,
        "eligibility": eligibility,
        "improvement_tips": tips,
        "model_probs": {
            "LR": round(p_lr, 4),
            "RF": round(p_rf, 4),
            arts["xgb_name"]: round(p_xgb, 4),
        },
        "importance": importance,
        "feature_cols": feat_cols,
        "model_disagreement": round(model_disagreement, 4),
        "model_range": round(model_range, 4),
        "confidence_band": "high" if model_disagreement < 0.08 else ("medium" if model_disagreement < 0.15 else "low"),
        "shap_positive": shap_pos,
        "shap_negative": shap_neg,
        "counterfactuals": counterfactuals,
    }
    if int(arts.get("artifact_version", 1)) >= 2:
        out["threshold_f1"] = round(float(arts.get("threshold_f1", threshold)), 4)
        out["decision_threshold_note"] = (
            f"Threshold tuned with cost FP={arts.get('cost_fp', 1)} vs FN={arts.get('cost_fn', 5)}x on calibrated scores."
        )
    return out
