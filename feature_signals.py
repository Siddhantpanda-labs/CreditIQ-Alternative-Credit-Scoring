"""
Shared sequence / behaviour signals from 6-month income & expense series.
Used by train_model (vectorised on DataFrame) and scorer.engineer_features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def income_expense_arrays_from_df(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    inc = np.column_stack([df[f"income_m{i}"].astype(float).values for i in range(1, 7)])
    exp = np.column_stack([df[f"expense_m{i}"].astype(float).values for i in range(1, 7)])
    return inc, exp


def compute_extended_signals(inc: np.ndarray, exp: np.ndarray) -> dict[str, np.ndarray]:
    """Vectorised over rows (last axis = month)."""
    inc = np.maximum(inc, 0.0)
    exp = np.maximum(exp, 0.0)
    inc_mean = inc.mean(axis=1)
    exp_mean = exp.mean(axis=1)
    first3_inc = inc[:, :3].mean(axis=1)
    last3_inc = inc[:, 3:].mean(axis=1)
    late_income_ratio = last3_inc / np.maximum(first3_inc, 1e-6)
    income_shock_down = np.maximum(0.0, (inc[:, 0] - inc.min(axis=1)) / np.maximum(inc[:, 0], 1.0))
    diffs = np.diff(inc, axis=1)
    income_mom_volatility = diffs.std(axis=1) / np.maximum(inc_mean, 1e-6)
    expense_burstiness = (exp.max(axis=1) - exp.min(axis=1)) / np.maximum(exp_mean, 1e-6)
    net = inc - exp
    net_cashflow_volatility = net.std(axis=1) / np.maximum(inc_mean, 1e-6)
    return {
        "late_income_ratio": np.round(late_income_ratio, 6),
        "income_shock_down": np.round(income_shock_down, 6),
        "income_mom_volatility": np.round(income_mom_volatility, 6),
        "expense_burstiness": np.round(expense_burstiness, 6),
        "net_cashflow_volatility": np.round(net_cashflow_volatility, 6),
    }


def add_extended_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Mutates a copy of df with new columns."""
    out = df.copy()
    inc, exp = income_expense_arrays_from_df(out)
    for k, v in compute_extended_signals(inc, exp).items():
        out[k] = v
    if "actual_savings_ratio" in out.columns and "savings_ratio_avg" in out.columns:
        out["savings_claim_gap"] = (
            (out["actual_savings_ratio"].astype(float) - out["savings_ratio_avg"].astype(float))
            .abs()
            .round(6)
        )
    else:
        out["savings_claim_gap"] = 0.0
    return out


def extended_signals_from_monthly(
    incomes: np.ndarray,
    expenses: np.ndarray,
    actual_savings_ratio: float,
    savings_ratio_avg: float,
) -> dict:
    """Single-row dict for scorer (numpy 1d length 6)."""
    inc = np.maximum(np.asarray(incomes, dtype=float).reshape(1, -1), 0.0)
    exp = np.maximum(np.asarray(expenses, dtype=float).reshape(1, -1), 0.0)
    sig = compute_extended_signals(inc, exp)
    row = {k: float(v[0]) for k, v in sig.items()}
    row["savings_claim_gap"] = round(abs(float(actual_savings_ratio) - float(savings_ratio_avg)), 6)
    return row
