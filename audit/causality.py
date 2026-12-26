"""Automatic look-ahead / causality checker for A-share strategies (adapted from EP013)."""

from __future__ import annotations

from typing import Callable
import numpy as np
import pandas as pd


def check_strategy_causality(
    signal_fn: Callable[[pd.DataFrame], pd.Series],
    df: pd.DataFrame,
    points: int = 10,
    tol: float = 1e-9,
) -> dict:
    """
    Compare signal_fn(full_df).iloc[t] vs signal_fn(df.iloc[:t+1]).iloc[t] across `points` timestamps.
    Any mismatch proves look-ahead leakage (negative shift, centered window, or full-sample normalization).
    """
    full = pd.Series(np.asarray(signal_fn(df.copy()), dtype="float64"))
    n = len(df)
    if n < 120:
        return {"passed": False, "n_compared": 0, "max_diff": 0.0, "leaked": "insufficient_bars"}

    idxs = np.linspace(int(n * 0.45), n - 2, points).astype(int)
    max_diff = 0.0
    n_cmp = 0
    leaked = None

    for t in idxs:
        vf = full.iloc[t]
        if not np.isfinite(vf):
            continue
        n_cmp += 1
        trunc = pd.Series(np.asarray(signal_fn(df.iloc[: t + 1].copy()), dtype="float64"))
        vt = trunc.iloc[t]
        if not np.isfinite(vt):
            leaked = (int(t), "NaN on truncated slice")
            break
        diff = abs(float(vf) - float(vt))
        max_diff = max(max_diff, diff)
        if diff > tol:
            leaked = (int(t), f"full={vf} != trunc={vt}")
            break

    return {
        "passed": leaked is None and n_cmp >= min(5, points),
        "n_compared": n_cmp,
        "max_diff": max_diff,
        "leaked": leaked,
    }
