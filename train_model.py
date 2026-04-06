"""
train_model.py
--------------
Trains the full credit scoring ensemble:
  - Logistic Regression
  - Random Forest
  - XGBoost (or GradientBoosting if xgboost not installed)
Saves: models/ensemble.pkl, models/scaler.pkl, models/feature_cols.pkl
Run once before launching the Streamlit app.
"""

import os, pickle, warnings
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (roc_auc_score, classification_report,
                             precision_recall_curve, average_precision_score)
warnings.filterwarnings("ignore")

# ── Try XGBoost, fall back to GradientBoosting ────────────────────────────
try:
    from xgboost import XGBClassifier
    xgb_model = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        use_label_encoder=False, eval_metric="logloss",
        random_state=42
    )
    xgb_name = "XGBoost"
except ImportError:
    xgb_model = GradientBoostingClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, random_state=42
    )
    xgb_name = "GradientBoosting"

print(f"Booster: {xgb_name}")

# ── Load data ──────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), "data",
                         "advanced_credit_dataset_cleaned.csv")
df = pd.read_csv(DATA_PATH)
print(f"Loaded: {df.shape[0]} rows, {df.shape[1]} cols | default rate: {df['default'].mean():.1%}")

# ── Feature selection ──────────────────────────────────────────────────────
# Use derived features + key behavioral/social signals
# Drop raw monthly cols to avoid redundancy (we have slope/mean instead)
DROP_COLS = (
    [f"income_m{i}"  for i in range(1, 7)] +
    [f"expense_m{i}" for i in range(1, 7)] +
    ["default"]
)
FEATURE_COLS = [c for c in df.columns if c not in DROP_COLS]

X = df[FEATURE_COLS].values
y = df["default"].values

print(f"Features used ({len(FEATURE_COLS)}): {FEATURE_COLS}")

# ── Train / test split ─────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ── Build individual models ────────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

lr = LogisticRegression(C=0.5, max_iter=1000, random_state=42, class_weight="balanced")
rf = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=5,
                             random_state=42, class_weight="balanced", n_jobs=-1)

lr.fit(X_train_sc, y_train)
rf.fit(X_train, y_train)
xgb_model.fit(X_train, y_train)

# ── Soft-voting ensemble ───────────────────────────────────────────────────
# Weights: XGB strongest, RF second, LR third
def ensemble_predict_proba(X_raw):
    X_sc = scaler.transform(X_raw)
    p_lr  = lr.predict_proba(X_sc)[:, 1]
    p_rf  = rf.predict_proba(X_raw)[:, 1]
    p_xgb = xgb_model.predict_proba(X_raw)[:, 1]
    return 0.25 * p_lr + 0.35 * p_rf + 0.40 * p_xgb

proba_train = ensemble_predict_proba(X_train)
proba_test  = ensemble_predict_proba(X_test)

# ── Find optimal threshold (max F1) ───────────────────────────────────────
precision, recall, thresholds = precision_recall_curve(y_train, proba_train)
f1_scores = 2 * precision * recall / (precision + recall + 1e-9)
best_threshold = float(thresholds[np.argmax(f1_scores[:-1])])

y_pred = (proba_test >= best_threshold).astype(int)

print("\n" + "=" * 50)
print("ENSEMBLE EVALUATION")
print("=" * 50)
print(f"ROC-AUC   : {roc_auc_score(y_test, proba_test):.4f}")
print(f"Avg Prec  : {average_precision_score(y_test, proba_test):.4f}")
print(f"Threshold : {best_threshold:.4f}")
print(classification_report(y_test, y_pred, target_names=["No Default", "Default"]))

# ── Feature importance (from RF + XGB, averaged) ──────────────────────────
rf_imp  = rf.feature_importances_
xgb_imp = xgb_model.feature_importances_
avg_imp = 0.5 * rf_imp + 0.5 * xgb_imp
feature_importance = dict(zip(FEATURE_COLS, avg_imp.tolist()))

# ── Save artifacts ─────────────────────────────────────────────────────────
os.makedirs(os.path.join(os.path.dirname(__file__), "models"), exist_ok=True)
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

artifacts = {
    "lr":               lr,
    "rf":               rf,
    "xgb":              xgb_model,
    "scaler":           scaler,
    "feature_cols":     FEATURE_COLS,
    "threshold":        best_threshold,
    "feature_importance": feature_importance,
    "xgb_name":         xgb_name,
}

with open(os.path.join(MODEL_DIR, "ensemble.pkl"), "wb") as f:
    pickle.dump(artifacts, f)

print("\nSaved -> models/ensemble.pkl")
print("Training complete. Run: streamlit run app.py")
