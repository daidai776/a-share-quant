"""Unit tests for V2 practical upgrades: ledger realized/net P&L, calendar tips, 5m T-clock, anomaly radar, V2 screener."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.indicators import compute_indicators
from analysis.microstructure import analyze_5m_t_clock, compute_anomaly_radar
from backtest.strategies import STRATEGY_REGISTRY, active_ma_pullback_v2_signals
from data.intraday import get_settlement_calendar_tip
from paper.ledger import PaperLedger
from scanner.v2_screener import evaluate_v2_candidate, is_main_board_stock


def test_ledger_realized_and_net_account_pnl(tmp_path: Path) -> None:
    db = tmp_path / "test_ledger.db"
    led = PaperLedger(db_path=db, initial_capital=100_000.0)
    led.open_paper_position(
        "600519", "stock", "standard_stock", 100, 150.0, 0.08,
        "2026-12-20", "vcp_breakout", "unit test", enforce=False, apply_slippage=False,
    )
    led.close_paper_position("600519", 140.0, "2026-12-25", error_attribution="STRATEGY", apply_slippage=False)
    led.open_paper_position(
        "603259", "stock", "standard_stock", 100, 150.0, 0.08,
        "2026-12-25", "vcp_breakout", "unit test 2", enforce=False, apply_slippage=False,
    )
    s = led.get_summary({"603259": 158.0})
    assert s["realized_pnl_total"] < -1000.0  # -1000 price diff minus buy & sell fees
    assert s["unrealized_pnl_total"] == 800.0
    # True net account P&L combines realized loss + open unrealized gain (< 0 despite +800 open floating gain!)
    assert s["net_account_pnl"] < 0.0
    assert abs(s["net_account_pnl"] - (s["total_equity"] - 100_000.0)) < 0.05


def test_settlement_calendar_pre_holiday_cashout_and_thursday() -> None:
    # 2026-12-30 (Wed) before 2027-01-01..03 3-day New Year break -> Cash-out day + 4-day reverse repo
    c_wed = get_settlement_calendar_tip(date(2026, 12, 30))
    assert c_wed["is_cashout_day"] is True
    assert c_wed["repo_interest_days"] >= 4
    assert "出金日" in c_wed["tag"]

    # 2026-12-31 (Thu) last trading day before New Year -> 1-day repo only
    c_thu_nye = get_settlement_calendar_tip(date(2026, 12, 31))
    assert c_thu_nye["is_cashout_day"] is False
    assert c_thu_nye["repo_interest_days"] == 1

    # Regular Thursday (2026-12-17) -> 3-day weekend reverse repo
    c_reg_thu = get_settlement_calendar_tip(date(2026, 12, 17))
    assert c_reg_thu["is_cashout_day"] is False
    assert c_reg_thu["repo_interest_days"] == 3


def test_5m_t_clock_identifies_morning_peak_and_afternoon_trough() -> None:
    rows = []
    times = ["09:35", "09:50", "10:10", "10:40", "11:20", "13:15", "13:35", "14:20", "14:55"]
    # Simulate 10 trading days where daily peak hits at 10:10 (160) and afternoon trough hits at 13:35 (155)
    prices = [155.0, 157.5, 160.0, 158.0, 157.0, 156.2, 155.0, 156.0, 156.8]
    for d_idx in range(1, 11):
        dt_prefix = f"2026-12-{d_idx:02d}"
        for tm, px in zip(times, prices):
            rows.append({"dt": f"{dt_prefix} {tm}:00", "open": px - 0.2, "high": px, "low": px - 0.3, "close": px - 0.1})
    res = analyze_5m_t_clock(pd.DataFrame(rows))
    assert res["status"] == "ok"
    assert res["days_analyzed"] == 10
    assert res["top_peak_window"] == "10:05-10:45"
    assert res["early_1045_peak_share_pct"] == 100.0
    assert res["avg_intraday_pullback_pct"] < -3.0
    assert "严禁追高" in res["t_guidance"]


def test_anomaly_radar_and_ma250_detection() -> None:
    # 260 bars rising steadily, then surging +145% over last 30 days -> DANGER anomaly + above MA250
    px = np.concatenate([np.linspace(10.0, 12.0, 230), np.linspace(12.2, 30.0, 30)])
    df = pd.DataFrame({
        "date": pd.date_range("2025-12-01", periods=260, freq="B").strftime("%Y-%m-%d"),
        "open": px * 0.99, "high": px * 1.01, "low": px * 0.98, "close": px,
        "volume": np.full(260, 1e6), "amount": np.full(260, 5e8),
    })
    d = compute_indicators(df)
    assert "ma250" in d.columns and pd.notna(d["ma250"].iloc[-1])
    rad = compute_anomaly_radar(d, "002268", asset_type="stock")
    assert rad["anomaly_level"] == "DANGER"
    assert rad["ma250_tag"].startswith("★")

    # Stock sitting ~6% underneath MA250 -> ma250_warn True
    px2 = np.concatenate([np.full(220, 25.0), np.linspace(19.0, 22.8, 40)])
    df2 = df.copy()
    df2["close"] = px2
    rad2 = compute_anomaly_radar(df2, "002819", asset_type="stock")
    assert rad2["ma250_warn"] is True
    assert "年线压顶" in rad2["ma250_tag"]


def test_v2_mainboard_filter_and_candidate_eval_and_strategy_signal() -> None:
    assert is_main_board_stock("sh603662") is True
    assert is_main_board_stock("sz003021") is True
    assert is_main_board_stock("sh688030") is False
    assert is_main_board_stock("sz300258") is False
    assert is_main_board_stock("bj920982") is False

    # Construct 260 daily bars with an uptrend, 1 limit-up 8 days ago, and a shrinking-volume pullback to MA20
    bars = []
    px = 50.0
    for i in range(260):
        if i == 251:
            px = round(px * 1.10, 2)  # +10% limit-up
            hsl, amt_wan = 14.5, 95000.0
        elif i >= 255:
            px = round(px * 0.982, 2)  # pullback toward rising MA20
            hsl, amt_wan = (3.5, 26000.0) if i == 259 else (5.5, 52000.0)
        else:
            px = round(px * 1.002, 2)
            hsl, amt_wan = 6.0, 62000.0
        bars.append([f"2026-{(i//28)+1:02d}-{(i%28)+1:02d}", px * 0.995, px, px * 1.01, px * 0.99, 100000, "", hsl, amt_wan])

    cand = evaluate_v2_candidate("sh603662", "测试传感", -1.8, 3.8, 4.5, 160.0, 40.0, bars)
    assert cand is not None
    assert cand["above_all_ma"] is True
    assert cand["lu_20d_count"] >= 1
    assert cand["vol_shrink_ratio"] < 0.9

    # Ensure active_pullback_v2 is registered and runs cleanly without error
    assert "active_pullback_v2" in STRATEGY_REGISTRY
    df_sig = pd.DataFrame({
        "open": [b[1] for b in bars], "close": [b[2] for b in bars],
        "high": [b[3] for b in bars], "low": [b[4] for b in bars],
        "volume": [float(b[8]) for b in bars], "amount": [float(b[8]) * 1e4 for b in bars],
    })
    sig = active_ma_pullback_v2_signals(df_sig)
    assert len(sig) == 260
