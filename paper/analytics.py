"""Institutional Memory Analytics: Strategy x Market Regime performance & error attribution."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from config.settings import PAPER_DB_PATH


def generate_review_report(db_path: Path = PAPER_DB_PATH) -> dict:
    """
    Analyze closed trades in trade_journal to answer:
    1. In which market regimes do we make or lose money?
    2. Which strategies actually have positive expectancy?
    3. Where do errors come from (DATA / STRATEGY / EXECUTION / RISK)?
    """
    with sqlite3.connect(str(db_path)) as con:
        df = pd.read_sql_query(
            "SELECT * FROM trade_journal WHERE status = 'CLOSED'",
            con,
        )

    if df.empty:
        return {
            "total_closed_trades": 0,
            "message": "No closed trades recorded yet.",
            "by_strategy_regime": [],
            "error_breakdown": {},
        }

    df["is_win"] = df["net_pnl"] > 0
    total_trades = len(df)
    win_rate = float(df["is_win"].mean() * 100.0)
    total_pnl = float(df["net_pnl"].sum())
    expectancy = float(df["net_pnl"].mean())

    grouped = (
        df.groupby(["strategy_name", "market_regime"], dropna=False)
        .agg(
            trades=("id", "count"),
            win_rate_pct=("is_win", lambda s: round(float(s.mean() * 100.0), 1)),
            total_pnl=("net_pnl", lambda s: round(float(s.sum()), 2)),
            avg_pnl=("net_pnl", lambda s: round(float(s.mean()), 2)),
            avg_return_pct=("return_pct", lambda s: round(float(s.mean()), 2)),
        )
        .reset_index()
    )

    err_counts = df["error_attribution"].fillna("NONE").value_counts().to_dict()

    return {
        "total_closed_trades": total_trades,
        "overall_win_rate_pct": round(win_rate, 1),
        "total_net_pnl_rmb": round(total_pnl, 2),
        "expectancy_rmb": round(expectancy, 2),
        "by_strategy_regime": grouped.to_dict(orient="records"),
        "error_breakdown": err_counts,
    }
