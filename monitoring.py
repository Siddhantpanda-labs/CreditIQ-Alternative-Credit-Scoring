"""
monitoring.py — lightweight hooks for drift / performance checks (demo / extension).

Not wired into Streamlit by default. Use from notebooks or batch jobs:

  from monitoring import psi, simple_drift_report

Typical production setup would log scores + labels to a warehouse and run this weekly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """
    Population Stability Index between reference `expected` and current `actual`.
    Values < 0.1 often treated as stable; > 0.25 as worth investigating.
    """
    expected = np.asarray(expected, dtype=float).ravel()
    actual = np.asarray(actual, dtype=float).ravel()
    qs = np.unique(np.quantile(expected, np.linspace(0, 1, buckets + 1)))
    if len(qs) < 2:
        return 0.0
    exp_hist, _ = np.histogram(expected, bins=qs)
    act_hist, _ = np.histogram(actual, bins=qs)
    exp_pct = np.maximum(exp_hist / max(len(expected), 1), 1e-6)
    act_pct = np.maximum(act_hist / max(len(actual), 1), 1e-6)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def simple_drift_report(ref_df: pd.DataFrame, new_df: pd.DataFrame, numeric_cols: list[str]) -> dict:
    """Return PSI per column for quick dashboards."""
    out = {}
    for c in numeric_cols:
        if c not in ref_df.columns or c not in new_df.columns:
            continue
        out[c] = round(psi(ref_df[c].values, new_df[c].values), 4)
    return out


def retrain_checklist() -> list[str]:
    """Human-readable checklist when connecting to a real retraining pipeline."""
    return [
        "Refresh labelled outcome data (defaults observed 6–12 months later).",
        "Rebuild extended features; run PSI vs previous training snapshot.",
        "Run train_model.py; compare ROC-PR on hold-out to prior champion.",
        "Bump artifact_version only after offline sign-off; deploy new ensemble.pkl.",
    ]
