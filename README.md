# CreditIQ — Alternative Credit Scoring Demo

AI-powered credit scoring for applicants without a traditional credit history.
Semester project demo built with Streamlit + Scikit-learn + XGBoost.

---

## Setup (one time)

```bash
# 1. Clone / download this folder
cd credit_score_project

# 2. Install dependencies
pip install -r requirements.txt

# 3. Put your cleaned dataset in the data/ folder
mkdir -p data
# Copy advanced_credit_dataset_cleaned.csv into data/

# 4. Train the model (creates models/ensemble.pkl)
python train_model.py

# 5. Launch the demo
streamlit run app.py
```

The app opens at http://localhost:8501

---

## Model enhancements (audit follow-through)

| Area | What changed |
|------|----------------|
| Calibration | Isotonic regression on out-of-fold stacked scores |
| Stacking | Meta logistic regression on `[p_lr, p_rf, p_xgb]` trained on OOF predictions |
| Uncertainty | Std and range across base default probabilities + a simple confidence band |
| Time / behaviour | Extra signals: late income ratio, income shock, MoM volatility, expense burstiness, net cashflow volatility, savings claim gap |
| Explainability | Per-applicant SHAP from the tree booster; simple what-if re-scores |
| Decision | Cost-sensitive threshold (tunable FP vs FN weights) on **calibrated** probabilities |
| Rules | Hard-rule cutoffs (`bill_score`, `fraud_risk`, `deficit_months`, savings floor) from training quantiles |
| Ops hooks | `monitoring.py` — PSI helper + retrain checklist (batch / notebook use) |

Re-run `python train_model.py` after pulling changes so `models/ensemble.pkl` matches the new `feature_cols`.

---

## Deploy on Streamlit Community Cloud

The app needs `models/ensemble.pkl` in the repo (this project includes it after training) so the cloud instance does not need to run `train_model.py`.

1. Push this repository to GitHub (see below).
2. Go to [Streamlit Community Cloud](https://streamlit.io/cloud) and sign in with GitHub.
3. Click **New app** → pick the **CreditIQ-Alternative-Credit-Scoring** repository and **main** branch.
4. Set **Main file path** to `app.py`.
5. Click **Deploy**. Streamlit installs `requirements.txt` and runs `streamlit run app.py`.

If the build fails, open **Manage app → Logs** and confirm Python can import `xgboost`, `plotly`, and `shap` (they are listed in `requirements.txt`).

---

## Push to GitHub (first time)

```bash
cd credit_score_project
git init
git branch -M main
git add .
git commit -m "Initial commit: CreditIQ demo"
git remote add origin https://github.com/Siddhantpanda-labs/CreditIQ-Alternative-Credit-Scoring.git
git push -u origin main
```

Use a [personal access token](https://github.com/settings/tokens) or GitHub CLI when prompted for a password.

---

## Project structure

```
credit_score_project/
├── app.py              ← Streamlit demo (run this)
├── scorer.py           ← Scoring engine (feature engineering + prediction)
├── train_model.py      ← Model training script (run once)
├── requirements.txt
├── data/
│   └── advanced_credit_dataset_cleaned.csv
└── models/
    └── ensemble.pkl    ← Generated after training
```

---

## What the demo shows

| Section | What it displays |
|---|---|
| Credit score gauge | 300–900 score with colour bands |
| Approve / Reject badge | Decision with hard rule explanations |
| 6-month trend chart | Income vs expenses over time |
| Loan eligibility | Max amount, interest rate, tenure |
| Model agreement | All 3 models shown separately |
| Signal radar | 7 key signals as a spider chart |
| Feature importance | Top 8 drivers of this specific score |
| How to improve | Top 5 personalised tips ranked by impact |
| Signal breakdown | Every signal as a colour-coded bar |

---

## Tech stack

- **scikit-learn** — Logistic Regression, Random Forest
- **XGBoost** — Gradient boosting (strongest model)
- **Streamlit** — Interactive web demo
- **Plotly** — Gauge, radar, bar, and line charts

---

## Quick presets (for demo day)

Use the three preset buttons in the sidebar:
- ✅ Strong — excellent applicant, high score
- ⚠️ Fair — borderline, partially approved
- ❌ Risky — multiple hard rule violations, rejected
