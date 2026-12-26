"""System-level tests: symbol routing, trading calendar, risk gate, ledger, structure, statistics, red-team."""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from analysis.indicators import compute_indicators
from analysis.waves import zigzag_pivots
from backtest.stats import strategy_verdict, trade_stats
from config.settings import PROFILES, profile_for_symbol
from data.provenance import cross_validate_ohlcv, exchange_prefix, expected_last_bar
from paper.ledger import PaperLedger
from review.redteam import finalize, independent_recompute, run_redteam
from risk.gate import RiskViolation, evaluate_entry


def _synthetic(n=260, seed=1):
    rng = np.random.default_rng(seed)
    c = 10 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, n)))
    o = c * (1 + rng.normal(0, 0.003, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.006, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.006, n)))
    dates = pd.bdate_range("2025-01-01", periods=n).strftime("%Y-%m-%d")
    return pd.DataFrame({"date": dates, "open": o, "high": h, "low": l, "close": c,
                         "volume": rng.uniform(1e6, 2e6, n), "amount": rng.uniform(2e8, 3e8, n)})


def test_exchange_prefix_routes_correctly():
    assert exchange_prefix("000001", "stock") == "sz"      # 平安银行 (Shenzhen) — not the SSE index
    assert exchange_prefix("000300", "index") == "sh"
    assert exchange_prefix("399006", "index") == "sz"
    assert exchange_prefix("588000", "etf") == "sh"
    assert exchange_prefix("159915", "etf") == "sz"
    assert exchange_prefix("600519", "stock") == "sh" and exchange_prefix("688981", "stock") == "sh"
    assert exchange_prefix("300750", "stock") == "sz"
    with pytest.raises(ValueError):
        exchange_prefix("830799", "stock")


def test_expected_last_bar():
    assert expected_last_bar(datetime(2026, 12, 26, 10, 0)) == "2026-12-25"   # Saturday
    assert expected_last_bar(datetime(2026, 12, 25, 16, 0)) == "2026-12-25"   # Friday after close
    assert expected_last_bar(datetime(2026, 12, 25, 14, 0)) == "2026-12-24"   # Friday intraday
    assert expected_last_bar(datetime(2026, 12, 28, 9, 0)) == "2026-12-25"    # Monday pre-open


def test_profile_for_symbol_limit_bands():
    assert PROFILES[profile_for_symbol("588000", "etf")].limit_pct == 0.20
    assert PROFILES[profile_for_symbol("510300", "etf")].limit_pct == 0.10
    assert PROFILES[profile_for_symbol("688981", "stock")].limit_pct == 0.20
    assert PROFILES[profile_for_symbol("600519", "stock")].limit_pct == 0.10


def test_cross_validation_detects_divergence_and_missing():
    a = pd.DataFrame({"date": ["d1", "d2", "d3"], "close": [1.0, 1.1, 1.2]})
    assert cross_validate_ohlcv(a, a.copy())[0] == "true"
    b = a.copy(); b.loc[1, "close"] = 1.5
    assert cross_validate_ohlcv(a, b)[0] == "failed"
    assert cross_validate_ohlcv(a, a.iloc[0:0])[0] == "false"


def test_risk_gate_sizing_and_limits(tmp_path):
    led = PaperLedger(tmp_path / "t.db")
    s = led.get_summary()
    prof = PROFILES["broad_etf"]
    g = evaluate_entry(s, "510300", 1.40, prof, "宽基")
    assert g.allowed_shares == 14200                      # 2000 / (1.4 * 0.10) floored to a lot
    assert g.details["max_loss_at_stop_with_gap_rmb"] <= 2000
    half = evaluate_entry(s, "510300", 1.40, prof, "宽基", correlations={"X": 0.9})
    assert half.allowed_shares == 7100                    # correlated holding halves the position
    s2 = dict(s, drawdown_pct=-16.0)
    assert any("熔断" in v for v in evaluate_entry(s2, "510300", 1.40, prof, "宽基").violations)
    s3 = dict(s, sector_weights_pct={"科技": 40.0}, market_value=40000.0, cash=60000.0)
    g3 = evaluate_entry(s3, "512480", 1.0, prof, "科技")
    assert not g3.ok and g3.details["binding_constraint"] == "行业上限"


def test_ledger_enforces_gate_and_tracks_nav(tmp_path):
    led = PaperLedger(tmp_path / "t.db")
    with pytest.raises(RiskViolation):
        led.open_paper_position("510300", "etf", "broad_etf", 30000, 1.40, 0.08, "2026-12-22", "volume_breakout", "x", sector="宽基")
    r = led.open_paper_position("510300", "etf", "broad_etf", 10000, 1.40, 0.08, "2026-12-22", "volume_breakout", "x", sector="宽基", target_price=1.6)
    assert r["fill_price"] > 1.40                          # slippage applied
    with pytest.raises(RiskViolation):                     # no adding to the same name
        led.open_paper_position("510300", "etf", "broad_etf", 100, 1.40, 0.08, "2026-12-23", "volume_breakout", "x", sector="宽基")
    assert led.check_stops({"510300": 1.20})[0]["type"] == "STOP_HIT"
    assert led.check_stops({"510300": 1.65})[0]["type"] == "TARGET_HIT"
    s = led.mark_to_market({"510300": 1.30}, "2026-12-23")
    assert s["drawdown_pct"] < 0 and s["max_drawdown_pct_history"] < 0
    out = led.close_paper_position("510300", 1.30, "2026-12-24", "STRATEGY", "stopped out")
    assert out["net_pnl"] < 0 and led.get_summary()["open_positions"] == []


def test_zigzag_confirms_alternating_pivots():
    close = [10, 12, 15, 13, 11, 12, 16, 14, 12]
    df = pd.DataFrame({"date": [f"d{i}" for i in range(len(close))], "high": close, "low": close, "close": close})
    pv = zigzag_pivots(df, 0.15)
    assert [(p["type"], p["price"]) for p in pv] == [("L", 10), ("H", 15), ("L", 11), ("H", 16)]


def test_stats_and_verdicts():
    rng = np.random.default_rng(0)
    r = list(rng.normal(3, 8, 200)); groups = [f"Q{i % 40}" for i in range(200)]
    st = trade_stats(r, groups)
    assert st["ci_method"] == "cluster_bootstrap_by_quarter" and st["mean_ci95_low"] < st["mean_pct"] < st["mean_ci95_high"]
    assert strategy_verdict({"n": 10, "mean_pct": 5}, 1, 1)[0] == "insufficient"
    assert strategy_verdict({"n": 100, "mean_pct": -1}, 1, 1)[0] == "rejected"
    assert strategy_verdict({"n": 100, "mean_pct": 1, "mean_ci95_low": -0.5}, 1, 1)[0] == "unproven"
    assert strategy_verdict({"n": 100, "mean_pct": 2, "mean_ci95_low": 0.5}, 1, 1, 1.0, 1.0)[0] == "validated"
    assert strategy_verdict({"n": 100, "mean_pct": 2, "mean_ci95_low": 0.5}, 1, 1, -1.0, 1.0)[0] == "unproven"


def test_independent_recompute_matches_research_indicators():
    raw = _synthetic()
    d = compute_indicators(raw)
    rec = independent_recompute(raw)
    for k in ("close", "ma20", "ma60", "ma120", "rsi14", "atr14"):
        assert rec[k] == pytest.approx(float(d.iloc[-1][k]), rel=1e-9)


def _fake_ctx(cross_verified="true", stale=False):
    raw = _synthetic(); d = compute_indicators(raw)
    prov = {"cross_verified": cross_verified, "is_stale": stale, "notes": "t", "last_bar_date": raw["date"].iloc[-1],
            "expected_last_bar": raw["date"].iloc[-1], "patched_bars": 0, "adjust": "none"}
    return {"symbol": "TEST00", "asset_type": "etf", "frame": d, "last": d.iloc[-1], "provenance": prov,
            "profile": PROFILES["broad_etf"], "trend_state": "震荡", "regime": {"regime": "震荡"},
            "rs_60d_vs_csi300_pct": 0.0, "fundamentals": {"status": "n/a_for_etf"}}


def test_redteam_vetoes_unverified_or_stale_data_and_cannot_be_overridden():
    dec = {"verdict_code": "ENTER", "verdict": "入场候选", "primary_setup": None, "strategy_status": "validated", "gate": None, "levels": None}
    for kw in ({"cross_verified": "false"}, {"cross_verified": "failed"}, {"stale": True}):
        red = run_redteam(_fake_ctx(**kw), dec)
        assert red["verdict"] == "VETO" and any(f["category"] == "DATA" for f in red["findings"])
    fin = finalize({**dec, "gate": {"allowed_shares": 5000}}, {"verdict": "VETO"})
    assert fin["code"] == "WATCH_VETO" and fin["final_shares"] == 0
    cau = finalize({**dec, "gate": {"allowed_shares": 5000}}, {"verdict": "CAUTION"})
    assert cau["final_shares"] == 2500


def test_holiday_calendar_skips_national_day():
    # Oct 1-7, 2025 is Mainland China National Day holiday -> expected_last_bar on Oct 2 must be Sep 30
    assert expected_last_bar(datetime(2025, 10, 2, 16, 0)) == "2025-09-30"


def test_redteam_flags_st_and_high_valuation():
    dec = {"verdict_code": "ENTER", "verdict": "入场候选", "primary_setup": None, "strategy_status": "validated", "gate": None, "levels": None}
    ctx_st = {**_fake_ctx(), "asset_type": "stock", "fundamentals": {"status": "ok", "valuation": {"status": "ok", "is_st": True, "pe_ttm": 20.0, "pe_5y_percentile": 50.0}}}
    red_st = run_redteam(ctx_st, dec)
    assert red_st["verdict"] == "VETO" and any("ST" in f["message"] for f in red_st["findings"])

    ctx_hi = {**_fake_ctx(), "asset_type": "stock", "fundamentals": {"status": "ok", "valuation": {"status": "ok", "is_st": False, "pe_ttm": 80.0, "pe_5y_percentile": 92.0}}}
    red_hi = run_redteam(ctx_hi, dec)
    assert any("高分位" in f["message"] for f in red_hi["findings"])


def test_intraday_trading_hours_check():
    from data.intraday import is_a_share_trading_now
    assert is_a_share_trading_now(datetime(2026, 12, 25, 10, 15)) is True
    assert is_a_share_trading_now(datetime(2026, 12, 25, 12, 0)) is False  # lunch break
    assert is_a_share_trading_now(datetime(2026, 12, 26, 10, 15)) is False  # Saturday
    assert is_a_share_trading_now(datetime(2025, 10, 2, 10, 15)) is False  # National Day


def test_intraday_stop_and_breakout_alerts(monkeypatch, tmp_path):
    from data.intraday import IntradayQuote
    from monitor import intraday as mon
    from config import settings

    db_file = tmp_path / "intra.db"
    monkeypatch.setattr(settings, "PAPER_DB_PATH", db_file)
    monkeypatch.setattr(mon, "ALERTS_DIR", tmp_path / "alerts")
    monkeypatch.setattr(mon, "ALERTS_LOG", tmp_path / "alerts" / "log.jsonl")
    monkeypatch.setattr(mon, "PaperLedger", lambda: PaperLedger(db_path=db_file))

    led = PaperLedger(db_path=db_file)
    led.open_paper_position("588000", "etf", "star50_etf", 5000, 1.40, 0.08, "2026-12-22", "volume_breakout", "t", sector="科技")

    fake_q = IntradayQuote(
        symbol="588000", name="科创50ETF", asset_type="etf", price=1.25, prev_close=1.33,
        open=1.32, high=1.33, low=1.24, chg_pct=-6.02, amount_rmb=5e9,
        quote_timestamp="2026-12-25 14:30:00", freshness="realtime_snapshot",
        source="tencent_qt+sina_hq", cross_verified="true", source_diff_pct=0.0,
    )
    monkeypatch.setattr(mon, "fetch_intraday_quotes", lambda items: [fake_q])
    monkeypatch.setattr(mon, "_baseline_levels", lambda sym, atype: {"ma20": 1.40, "high_20d": 1.50, "low_20d": 1.28})

    res = mon.evaluate_intraday([("588000", "etf")], notify=False, dedup_today=True)
    types = {a["alert_type"] for a in res["alerts"]}
    assert "STOP_HIT" in types
    assert "BREAKDOWN_20D" in types
    assert "INTRADAY_SPIKE" in types


