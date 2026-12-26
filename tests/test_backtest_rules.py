"""Unit tests for A-share backtest rules (T+1, limit-up/down, hard stop-loss, fees)."""

import pandas as pd

from backtest.engine import run_backtest
from config.settings import PROFILES


def _make_df(rows: list[tuple[str, float, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"date": d, "open": o, "high": h, "low": l, "close": c, "volume": 100000.0, "amount": 1000000.0}
            for d, o, h, l, c in rows
        ]
    )


def test_t_plus_1_prevents_same_day_sell():
    # Bar 0 signals buy; Bar 1 buys at open AND signals sell; Bar 2 must execute sell (not Bar 1)
    df = _make_df(
        [
            ("2026-01-05", 1.00, 1.01, 0.99, 1.00),
            ("2026-01-06", 1.00, 1.02, 0.99, 1.01),
            ("2026-01-07", 1.05, 1.06, 1.04, 1.05),
        ]
    )
    signals = pd.Series([1, -1, 0])
    res = run_backtest(df, signals, PROFILES["star50_etf"], "t1_test", "588000", initial_capital=100_000.0)
    assert res.trade_count == 1
    assert res.trades[0].entry_date == "2026-01-06"
    assert res.trades[0].exit_date == "2026-01-07"
    assert res.trades[0].holding_days == 1


def test_hard_stop_loss_8_pct_triggers():
    # Standard 8% stop-loss triggers on Bar 2 when low drops >= 8% below entry
    df = _make_df(
        [
            ("2026-01-05", 10.00, 10.10, 9.90, 10.00),
            ("2026-01-06", 10.00, 10.10, 9.95, 10.05),  # Buy at ~10.00
            ("2026-01-07", 9.80, 9.85, 9.00, 9.10),     # Low 9.00 <= 10.00 * 0.92 (9.20)
            ("2026-01-08", 9.10, 9.20, 9.00, 9.10),
        ]
    )
    signals = pd.Series([1, 0, 0, 0])
    res = run_backtest(df, signals, PROFILES["star50_etf"], "stop_test", "588000", initial_capital=100_000.0)
    assert res.trade_count == 1
    assert res.trades[0].exit_reason == "hard_stop"
    assert res.trades[0].exit_date == "2026-01-07"


def test_limit_up_blocks_entry():
    # Bar 1 opens at +20% limit-up (one-word board): buy must be blocked
    df = _make_df(
        [
            ("2026-01-05", 10.00, 10.00, 10.00, 10.00),
            ("2026-01-06", 12.00, 12.00, 12.00, 12.00),
            ("2026-01-07", 12.10, 12.20, 11.90, 12.00),
        ]
    )
    signals = pd.Series([1, 0, 0])
    res = run_backtest(df, signals, PROFILES["star50_etf"], "limit_up_test", "588000", initial_capital=100_000.0)
    assert res.trade_count == 0
    assert res.final_equity == 100_000.0


def test_emotional_stock_profile_has_wider_stop():
    p_std = PROFILES["standard_stock"]
    p_emo = PROFILES["emotional_stock"]
    assert p_std.stop_loss_pct == 0.08
    assert p_emo.stop_loss_pct >= 0.10
    # Account risk remains capped at 2% for both
    assert p_emo.max_account_risk_pct == 0.02
