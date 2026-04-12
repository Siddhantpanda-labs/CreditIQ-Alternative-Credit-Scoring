"""
train_model.py
--------------
Trains credit scoring pipeline:
  - Extended sequence / behaviour features (from monthly series)
  - Base models: Logistic Regression (scaled), Random Forest, XGBoost / GradientBoosting
  - Meta-learner (stacking) on base default probabilities, trained on OOF predictions
  - Isotonic calibration on OOF stacked scores (reduces probability miscalibration)
  - Cost-sensitive decision threshold on calibrated training scores
  - Data-driven hard-rule cutoffs from training quantiles
Saves models/ensemble.pkl
"""

from __future__ import annotations

import os
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from feature_signals import add_extended_columns

warnings.filterwarnings("ignore")

# ── Try XGBoost, fall back to GradientBoosting ────────────────────────────
try:
    from xgboost import XGBClassifier

    def make_xgb():
        return XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
        )

    xgb_name = "XGBoost"
except ImportError:

    def make_xgb():
        return GradientBoostingClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
        )

    xgb_name = "GradientBoosting"


print(f"Booster: {xgb_name}")

# ── Load data + extended features ─────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "advanced_credit_dataset_cleaned.csv")
df = pd.read_csv(DATA_PATH)
df = add_extended_columns(df)
print(f"Loaded: {df.shape[0]} rows, {df.shape[1]} cols | default rate: {df['default'].mean():.1%}")

DROP_COLS = (
    [f"income_m{i}" for i in range(1, 7)]
    + [f"expense_m{i}" for i in range(1, 7)]
    + ["default"]
)
FEATURE_COLS = [c for c in df.columns if c not in DROP_COLS]

X = df[FEATURE_COLS].values.astype(np.float64)
y = df["default"].values.astype(np.int64)

print(f"Features used ({len(FEATURE_COLS)}): {FEATURE_COLS}")

X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, np.arange(len(X)), test_size=0.2, stratify=y, random_state=42
)
train_df = df.iloc[idx_train].reset_index(drop=True)

# ── OOF base predictions (for meta-learner, no leakage) ─────────────────
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros((len(X_train), 3))

for tr_idx, va_idx in skf.split(X_train, y_train):
    X_tr, X_va = X_train[tr_idx], X_train[va_idx]
    y_tr = y_train[tr_idx]

    sc_f = StandardScaler().fit(X_tr)
    lr_f = LogisticRegression(C=0.5, max_iter=1000, random_state=42, class_weight="balanced")
    lr_f.fit(sc_f.transform(X_tr), y_tr)

    rf_f = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    rf_f.fit(X_tr, y_tr)

    xgb_f = make_xgb()
    xgb_f.fit(X_tr, y_tr)

    oof[va_idx, 0] = lr_f.predict_proba(sc_f.transform(X_va))[:, 1]
    oof[va_idx, 1] = rf_f.predict_proba(X_va)[:, 1]
    oof[va_idx, 2] = xgb_f.predict_proba(X_va)[:, 1]

meta = LogisticRegression(max_iter=3000, random_state=42)
meta.fit(oof, y_train)

oof_meta_p = meta.predict_proba(oof)[:, 1]
isotonic = IsotonicRegression(out_of_bounds="clip")
isotonic.fit(oof_meta_p, y_train)

# ── Refit bases on full training set ─────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
lr = LogisticRegression(C=0.5, max_iter=1000, random_state=42, class_weight="balanced")
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=5,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1,
)
xgb_model = make_xgb()

lr.fit(X_train_sc, y_train)
rf.fit(X_train, y_train)
xgb_model.fit(X_train, y_train)


def base_prob_matrix(X_raw: np.ndarray) -> np.ndarray:
    X_sc = scaler.transform(X_raw)
    return np.column_stack(
        [
            lr.predict_proba(X_sc)[:, 1],
            rf.predict_proba(X_raw)[:, 1],
            xgb_model.predict_proba(X_raw)[:, 1],
        ]
    )


def stacked_uncalibrated(X_raw: np.ndarray) -> np.ndarray:
    return meta.predict_proba(base_prob_matrix(X_raw))[:, 1]


def stacked_calibrated(X_raw: np.ndarray) -> np.ndarray:
    return isotonic.predict(stacked_uncalibrated(X_raw))


p_cal_train = stacked_calibrated(X_train)
p_cal_test = stacked_calibrated(X_test)

# ── Threshold: cost-sensitive on calibrated train scores ─────────────────
COST_FP = 1.0
COST_FN = 5.0
best_t, best_cost = 0.5, float("inf")
for t in np.linspace(0.02, 0.98, 97):
    pred = (p_cal_train >= t).astype(int)
    fp = int(((pred == 1) & (y_train == 0)).sum())
    fn = int(((pred == 0) & (y_train == 1)).sum())
    cost = COST_FP * fp + COST_FN * fn
    if cost < best_cost:
        best_cost = cost
        best_t = float(t)

threshold_cost = best_t

# F1-optimal on calibrated train (reference)
prec, rec, thr = precision_recall_curve(y_train, p_cal_train)
f1 = 2 * prec * rec / (prec + rec + 1e-9)
best_f1_idx = int(np.argmax(f1[:-1]))
threshold_f1 = float(thr[best_f1_idx]) if len(thr) > best_f1_idx else threshold_cost

threshold = threshold_cost

y_pred = (p_cal_test >= threshold).astype(int)

print("\n" + "=" * 50)
print("STACKED + CALIBRATED EVALUATION")
print("=" * 50)
print(f"ROC-AUC   : {roc_auc_score(y_test, p_cal_test):.4f}")
print(f"Avg Prec  : {average_precision_score(y_test, p_cal_test):.4f}")
print(f"Threshold (cost FP={COST_FP}, FN={COST_FN}x): {threshold:.4f}")
print(f"Threshold (F1 ref on train): {threshold_f1:.4f}")
print(classification_report(y_test, y_pred, target_names=["No Default", "Default"]))

# ── Data-driven rule cutoffs (training quantiles) ─────────────────────────
q5_sav = float(train_df["savings_ratio_avg"].quantile(0.05))
rule_thresholds = {
    "bill_score_min": float(train_df["bill_score"].quantile(0.05)),
    "fraud_risk_max": float(train_df["fraud_risk"].quantile(0.90)),
    "deficit_months_min": int(max(3, np.ceil(train_df["deficit_months"].quantile(0.85)))),
    "savings_ratio_hard": float(min(q5_sav, -0.05)),
    "expense_ratio_max": 1.0,
}

# ── Feature importance (RF + tree booster average) ────────────────────────
rf_imp = rf.feature_importances_
xgb_imp = xgb_model.feature_importances_
avg_imp = 0.5 * rf_imp + 0.5 * xgb_imp
feature_importance = dict(zip(FEATURE_COLS, avg_imp.tolist()))

# ── Save artifacts ────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODEL_DIR, exist_ok=True)

artifacts = {
    "artifact_version": 2,
    "lr": lr,
    "rf": rf,
    "xgb": xgb_model,
    "scaler": scaler,
    "meta": meta,
    "isotonic": isotonic,
    "feature_cols": FEATURE_COLS,
    "threshold": threshold,
    "threshold_f1": threshold_f1,
    "cost_fp": COST_FP,
    "cost_fn": COST_FN,
    "feature_importance": feature_importance,
    "xgb_name": xgb_name,
    "rule_thresholds": rule_thresholds,
}

with open(os.path.join(MODEL_DIR, "ensemble.pkl"), "wb") as f:
    pickle.dump(artifacts, f)

print("\nSaved -> models/ensemble.pkl")
print("Training complete. Run: streamlit run app.py")
