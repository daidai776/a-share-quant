"""Unit tests for the 5-book classic TA modules: Candles, Fib/Gann waves, Dow confirmation, Classic Confluence."""

import numpy as np
import pandas as pd

from analysis.candles import compute_candle_flags, summarize_candles
from analysis.regime import classify_regime
from analysis.waves import summarize_structure
from backtest.strategies import classic_confluence_signals


def test_candlestick_patterns_detected():
    rows = [
        # baseline 20 flat bars for vol_ma20
        *[(f"2026-01-{i+1:02d}", 10.0, 10.1, 9.9, 10.0, 1000.0) for i in range(20)],
        # Bar 20: bearish day
        ("2026-02-01", 10.2, 10.3, 9.8, 9.9, 1000.0),
        # Bar 21: bullish engulfing (opens <= 9.9, closes >= 10.2)
        ("2026-02-02", 9.85, 10.4, 9.8, 10.35, 1500.0),
        # Bar 22: shooting star (long upper shadow, close near low)
        ("2026-02-03", 10.35, 11.2, 10.3, 10.38, 1500.0),
        # Bar 23: breakdown marubozu (-6%, heavy volume, full red body)
        ("2026-02-04", 10.35, 10.4, 9.70, 9.72, 2000.0),
    ]
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    flags = compute_candle_flags(df)
    assert bool(flags.loc[21, "bullish_engulfing"]) is True
    assert bool(flags.loc[22, "shooting_star"]) is True
    assert bool(flags.loc[23, "breakdown_marubozu"]) is True
    summ = summarize_candles(df)
    assert "breakdown_marubozu" in summ["bearish_keys"]


def test_waves_outputs_fib_and_gann_time_window():
    close = [10, 12, 15, 13, 11, 12, 16, 14, 12, 12.5, 13, 13.5, 14, 14.5, 15, 15.2, 15.5]
    df = pd.DataFrame({
        "date": [f"2026-01-{i+1:02d}" for i in range(len(close))],
        "open": close, "high": close, "low": close, "close": close, "volume": [1000] * len(close),
    })
    s = summarize_structure(df, 0.15, "daily")
    assert "fib_levels" in s and "0.500_gann" in s["fib_levels"]
    assert "gann_time" in s and "bars_since_pivot" in s["gann_time"]
    assert isinstance(s["above_gann_50"], bool)


def test_dow_dual_index_confirmation():
    dates = pd.bdate_range("2025-01-02", periods=150).strftime("%Y-%m-%d")
    up = pd.DataFrame({"date": dates, "close": np.linspace(3000, 4200, 150)})
    dn = pd.DataFrame({"date": dates, "close": np.linspace(2500, 1600, 150)})
    r_sync = classify_regime(up, secondary=up)
    assert "共振" in r_sync["dow_confirmation"]
    r_div = classify_regime(up, secondary=dn)
    assert "背离" in r_div["dow_confirmation"]


def test_classic_confluence_returns_valid_signal_series():
    rng = np.random.default_rng(11)
    n = 150
    c = 10 * np.exp(np.cumsum(rng.normal(0.002, 0.015, n)))
    o = c * 0.99
    h = np.maximum(o, c) * 1.005
    l = np.minimum(o, c) * 0.995
    df = pd.DataFrame({
        "date": pd.bdate_range("2025-01-02", periods=n).strftime("%Y-%m-%d"),
        "open": o, "high": h, "low": l, "close": c, "volume": rng.uniform(1e6, 3e6, n),
    })
    sig = classic_confluence_signals(df)
    assert len(sig) == n
    assert set(sig.unique()).issubset({-1, 0, 1})
