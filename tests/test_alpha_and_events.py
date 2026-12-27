"""Tests for new high-value data integration (60m waves, unlock/LHB red-team) and Alpha engines."""

import numpy as np
import pandas as pd

from analysis.indicators import compute_indicators
from analysis.waves import multi_timeframe_structure
from audit.causality import check_strategy_causality
from backtest.etf_rotation import compute_rotation_factors, select_rotation_targets
from backtest.strategies import DEFAULT_PARAMS, STRATEGY_REGISTRY, donchian_turtle_signals, vcp_breakout_signals
from config.settings import PROFILES
from data.provenance import adjust_etf_splits
from review.redteam import run_redteam


def _make_bars(n: int = 220, seed: int = 99) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = 10.0 * np.exp(np.cumsum(rng.normal(0.001, 0.015, n)))
    o = c * (1 + rng.normal(0, 0.003, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.007, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.007, n)))
    dates = pd.bdate_range("2025-01-02", periods=n).strftime("%Y-%m-%d")
    return pd.DataFrame({"date": dates, "open": o, "high": h, "low": l, "close": c, "volume": rng.uniform(1e6, 3e6, n), "amount": rng.uniform(2e8, 4e8, n)})


def test_new_strategies_pass_causality_audit():
    df = _make_bars(240)
    for name, fn in [("donchian_turtle", donchian_turtle_signals), ("vcp_breakout", vcp_breakout_signals)]:
        res = check_strategy_causality(lambda d, f=fn, p=DEFAULT_PARAMS[name]: f(d, **p), df, points=8)
        assert res["passed"] is True and res["max_diff"] == 0.0, f"{name}: {res}"


def test_waves_accepts_60m_hourly_bars():
    daily = _make_bars(150)
    hourly = _make_bars(80, seed=7)
    hourly["date"] = pd.date_range("2026-11-01 10:30", periods=80, freq="4h").strftime("%Y-%m-%d %H:%M")
    res = multi_timeframe_structure(daily, asset_type="stock", hourly=hourly)
    assert res["hourly"]["timeframe"] == "hourly_60m"
    assert res["hourly"]["bars"] == 80
    assert "fib_levels" in res["hourly"] or res["hourly"]["pivots_confirmed"] < 3


def test_redteam_unlock_veto_and_lhb_caution(monkeypatch, tmp_path):
    from review import redteam as rt
    monkeypatch.setattr(rt, "PARQUET_DIR", tmp_path)
    raw = _make_bars(200)
    raw.to_parquet(tmp_path / "603307_stock_qfq.parquet", index=False)
    d = compute_indicators(raw)
    base_ctx = {
        "symbol": "603307", "asset_type": "stock", "frame": d, "last": d.iloc[-1],
        "provenance": {"cross_verified": "true", "is_stale": False, "notes": "ok", "last_bar_date": raw["date"].iloc[-1], "expected_last_bar": raw["date"].iloc[-1], "patched_bars": 0, "adjust": "qfq"},
        "profile": PROFILES["standard_stock"], "trend_state": "上升趋势", "regime": {"regime": "震荡"},
        "rs_60d_vs_csi300_pct": 5.0, "fundamentals": {"status": "ok", "valuation": {"status": "ok", "is_st": False, "pe_ttm": 20.0, "pe_5y_percentile": 40.0}},
    }
    dec = {"verdict_code": "ENTER", "verdict": "入场", "primary_setup": None, "strategy_status": "validated", "gate": None, "levels": None}

    # Big unlock (>=10%) -> VETO
    ctx_unlock = {**base_ctx, "events": {"unlocks": {"status": "ok", "max_upcoming_pct": 15.2}, "lhb_15d": {"status": "ok", "appearances": 0, "records": []}}}
    red_u = run_redteam(ctx_unlock, dec)
    assert red_u["verdict"] == "VETO" and any("解禁" in f["message"] for f in red_u["findings"])

    # Repeated LHB (>=2) -> CAUTION
    ctx_lhb = {**base_ctx, "events": {"unlocks": {"status": "ok", "max_upcoming_pct": 0.0}, "lhb_15d": {"status": "ok", "appearances": 2, "records": [{"date": "2026-12-15"}, {"date": "2026-12-23"}]}}}
    red_l = run_redteam(ctx_lhb, dec)
    assert red_l["verdict"] == "CAUTION" and any("龙虎榜" in f["message"] for f in red_l["findings"])


def test_etf_rotation_bear_market_switches_to_safe_haven():
    # All equity/defensive ETFs fail trend gate -> 100% allocated to safe haven 511010
    rows_bear = [
        {"symbol": "159915", "score": -0.5, "trend_ok": False, "bars_seen": 200},
        {"symbol": "510300", "score": -0.3, "trend_ok": False, "bars_seen": 200},
        {"symbol": "518880", "score": -0.1, "trend_ok": False, "bars_seen": 200},
        {"symbol": "511010", "score": 0.2, "trend_ok": True, "bars_seen": 200},
    ]
    w_bear = select_rotation_targets(rows_bear, top_k=2, safe_symbol="511010")
    assert w_bear == [("511010", 1.0)]

    # 1 equity passes trend gate -> 50% equity + 50% safe haven
    rows_mix = [
        {"symbol": "588000", "score": 1.2, "trend_ok": True, "bars_seen": 200},
        {"symbol": "510300", "score": 0.8, "trend_ok": True, "bars_seen": 30},  # <65 bars ineligible
        {"symbol": "511010", "score": 0.2, "trend_ok": True, "bars_seen": 200},
    ]
    w_mix = select_rotation_targets(rows_mix, top_k=2, safe_symbol="511010")
    assert w_mix == [("588000", 0.5), ("511010", 0.5)]


def test_adjust_etf_splits_respects_board_limits():
    # 1) 10%-board ETF (512480): 2-for-1 split (-51% open drop) -> factor=0.5, pre-split vol doubled, latest untouched
    df_split = pd.DataFrame([
        {"date": "2026-07-02", "open": 2.68, "high": 2.72, "low": 2.65, "close": 2.70, "volume": 1000.0, "amount": 2700.0},
        {"date": "2026-07-03", "open": 1.322, "high": 1.35, "low": 1.31, "close": 1.331, "volume": 2000.0, "amount": 2662.0},
    ])
    adj_s, ev_s = adjust_etf_splits(df_split, "512480")
    assert len(ev_s) == 1 and ev_s[0]["factor"] == 0.5
    assert abs(adj_s.at[0, "close"] - 1.35) < 1e-6
    assert abs(adj_s.at[0, "volume"] - 2000.0) < 1e-6
    assert abs(adj_s.at[1, "close"] - 1.331) < 1e-6

    # 2) 10%-board ETF (510500): non-integer large ex-dividend (-14.1%) -> adjusted continuously by r
    df_div = pd.DataFrame([
        {"date": "2022-08-26", "open": 7.20, "high": 7.25, "low": 7.18, "close": 7.22, "volume": 1000.0, "amount": 7220.0},
        {"date": "2022-08-29", "open": 6.20, "high": 6.32, "low": 6.18, "close": 6.30, "volume": 1200.0, "amount": 7560.0},
    ])
    adj_d, ev_d = adjust_etf_splits(df_div, "510500")
    assert len(ev_d) == 1
    assert abs(adj_d.at[0, "close"] - 6.20) < 1e-6
    assert abs(adj_d.at[1, "close"] - 6.30) < 1e-6

    # 3) 20%-board ETF (159915 post-2020-08-24): real +19.98% and -16.3% moves must NOT be touched
    df_20 = pd.DataFrame([
        {"date": "2024-09-30", "open": 2.10, "high": 2.24, "low": 2.08, "close": 2.232, "volume": 1000.0, "amount": 2232.0},
        {"date": "2024-10-08", "open": 2.678, "high": 2.678, "low": 2.50, "close": 2.678, "volume": 2000.0, "amount": 5356.0},
        {"date": "2024-10-09", "open": 2.242, "high": 2.40, "low": 2.20, "close": 2.30, "volume": 1800.0, "amount": 4140.0},
    ])
    adj_20, ev_20 = adjust_etf_splits(df_20, "159915")
    assert ev_20 == []
    assert abs(adj_20.at[0, "close"] - 2.232) < 1e-6


def test_etf_rotation_factors_causal():
    df = _make_bars(160, seed=42)
    full = compute_rotation_factors(df)
    for cut in (80, 100, 130, 159):
        sub = compute_rotation_factors(df.iloc[:cut].copy())
        assert bool(sub["trend_ok"].iloc[-1]) == bool(full["trend_ok"].iloc[cut - 1])
        s_sub = float(sub["score"].iloc[-1])
        s_full = float(full["score"].iloc[cut - 1])
        if np.isfinite(s_full):
            assert abs(s_sub - s_full) < 1e-12


def test_all_default_params_inside_strategy_grid():
    for name, (_, grid) in STRATEGY_REGISTRY.items():
        assert name in DEFAULT_PARAMS, f"Missing DEFAULT_PARAMS for {name}"
        defaults = DEFAULT_PARAMS[name]
        for k, v in defaults.items():
            assert k in grid, f"{name}: default key {k!r} not in grid {grid}"
            assert v in grid[k], f"{name}: default {k}={v!r} not in grid {grid[k]}"


def test_etf_rotation_vol_target_scales_high_vol_etf_to_safe_haven():
    rows = [
        {"symbol": "512480", "score": 1.5, "trend_ok": True, "bars_seen": 200, "ann_vol_20": 0.40},
        {"symbol": "510880", "score": 1.0, "trend_ok": True, "bars_seen": 200, "ann_vol_20": 0.08},
        {"symbol": "511010", "score": 0.1, "trend_ok": True, "bars_seen": 200, "ann_vol_20": 0.03},
    ]
    w = dict(select_rotation_targets(rows, top_k=2, safe_symbol="511010", target_ann_vol=0.10))
    assert abs(w["512480"] - 0.125) < 1e-6
    assert abs(w["510880"] - 0.5) < 1e-6
    assert abs(w["511010"] - 0.375) < 1e-6


def test_intraday_volume_progress_u_curve():
    from data.intraday import intraday_volume_progress

    assert abs(intraday_volume_progress("2026-12-28 09:30:00") - 0.03) < 1e-6
    assert abs(intraday_volume_progress("2026-12-28 10:30:00") - 0.41) < 1e-6
    assert abs(intraday_volume_progress("2026-12-28 11:30:00") - 0.57) < 1e-6
    assert abs(intraday_volume_progress("2026-12-28 12:15:00") - 0.57) < 1e-6
    assert abs(intraday_volume_progress("2026-12-28 14:00:00") - 0.76) < 1e-6
    assert abs(intraday_volume_progress("2026-12-28 15:30:00") - 1.00) < 1e-6


def test_dashboard_clean_json_handles_nan_and_inf():
    import json
    from dashboard.server import _clean_json

    cleaned = _clean_json({"a": float("nan"), "b": [float("inf"), float("-inf"), 1.5], "c": {"d": 2}})
    dumped = json.dumps(cleaned, allow_nan=False)
    parsed = json.loads(dumped)
    assert parsed == {"a": None, "b": [None, None, 1.5], "c": {"d": 2}}


def test_dashboard_load_latest_margin_schema(monkeypatch, tmp_path):
    import json
    from dashboard import server as ds

    sample = {"status": "ok", "date": "20261225", "sse_margin_yi": 11355.3, "chg_5d_pct": -1.5, "sentiment": "杠杆收缩(防御)"}
    (tmp_path / "margin_sse_20261227.json").write_text(json.dumps(sample, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(ds, "PARQUET_DIR", tmp_path)
    loaded = ds._load_latest_margin()
    assert loaded is not None and loaded["sse_margin_yi"] == 11355.3 and loaded["date"] == "20261225"
