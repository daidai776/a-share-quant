"""Unit tests for PaperLedger lifecycle, review analytics, and market scanner filters."""

import pandas as pd
import pytest

from paper.analytics import generate_review_report
from paper.ledger import PaperLedger
from scanner.market_scanner import filter_spot_universe


def test_paper_ledger_lifecycle_and_t_plus_1(tmp_path):
    db_file = tmp_path / "test_paper.db"
    ledger = PaperLedger(db_path=db_file, initial_capital=100_000.0)

    ledger.open_paper_position(
        symbol="588000",
        asset_type="etf",
        profile_name="star50_etf",
        shares=10000,
        price=1.40,
        stop_loss_pct=0.08,
        trade_date="2026-12-22",
        strategy_name="VolumeBreakout(20d)",
        buy_thesis="Test thesis",
        sector="宽基科技",
        market_regime="震荡市",
    )

    # Same-day close must raise T+1 error
    with pytest.raises(ValueError, match="T\\+1 violation"):
        ledger.close_paper_position("588000", exit_price=1.45, trade_date="2026-12-22")

    # Next-day close succeeds and feeds institutional memory
    closed = ledger.close_paper_position(
        "588000",
        exit_price=1.48,
        trade_date="2026-12-23",
        error_attribution="NONE",
        review_notes="Clean execution",
    )
    assert closed["net_pnl"] > 0

    report = generate_review_report(db_path=db_file)
    assert report["total_closed_trades"] == 1
    assert report["overall_win_rate_pct"] == 100.0
    assert report["by_strategy_regime"][0]["strategy_name"] == "VolumeBreakout(20d)"
    assert report["by_strategy_regime"][0]["market_regime"] == "震荡市"


def test_candidate_correlation_calculation():
    s1 = pd.Series([0.01, -0.02, 0.015, 0.005, -0.01] * 4)
    s2 = pd.Series([0.02, -0.04, 0.03, 0.01, -0.02] * 4)
    corrs = PaperLedger.compute_candidate_correlations(s1, {"588000": s2})
    assert corrs["588000"] == 1.0


def test_scanner_filters_st_illiquid_and_limit_up():
    spot = pd.DataFrame(
        [
            {"代码": "sh600519", "名称": "贵州茅台", "最新价": 1500.0, "涨跌幅": 2.1, "成交额": 3e9},
            {"代码": "sh600001", "名称": "*ST退市", "最新价": 1.5, "涨跌幅": 3.0, "成交额": 5e8},
            {"代码": "sz300750", "名称": "宁德时代", "最新价": 250.0, "涨跌幅": 19.9, "成交额": 5e9},  # 20% limit-up
            {"代码": "sh688981", "名称": "中芯国际", "最新价": 90.0, "涨跌幅": 4.5, "成交额": 4e9},
            {"代码": "sh603000", "名称": "低流动性", "最新价": 10.0, "涨跌幅": 2.0, "成交额": 1e6},
        ]
    )
    res = filter_spot_universe(spot, asset_type="stock", min_amount=1e8, exclude_limit_up=True)
    syms = set(res["代码_clean"])
    assert syms == {"600519", "688981"}
