"""Objective Japanese Candlestick pattern detector (Steve Nison rules, vectorized & auditable)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_candle_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Compute boolean candlestick pattern columns aligned to df.index."""
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    v = df["volume"].astype(float)

    body = (c - o).abs()
    rng = (h - l).replace(0, np.nan)
    upper_shadow = h - np.maximum(o, c)
    lower_shadow = np.minimum(o, c) - l
    is_bull = c > o
    is_bear = c < o
    ret = c.pct_change()
    vol_ratio = v / v.rolling(20).mean().replace(0, np.nan)

    prev_o, prev_c = o.shift(1), c.shift(1)
    prev_bull = prev_c > prev_o
    prev_bear = prev_c < prev_o

    out = pd.DataFrame(index=df.index)
    # 1. Bullish Engulfing (看涨吞没 / 阳包阴)
    out["bullish_engulfing"] = prev_bear & is_bull & (o <= prev_c) & (c >= prev_o) & (body > (prev_o - prev_c).abs())
    # 2. Bearish Engulfing (看跌吞没 / 阴包阳)
    out["bearish_engulfing"] = prev_bull & is_bear & (o >= prev_c) & (c <= prev_o) & (body > (prev_c - prev_o).abs())
    # 3. Hammer / Long lower shadow (锤子线 / 长下影企稳)
    out["hammer"] = (lower_shadow >= 2.0 * body.clip(lower=c * 0.002)) & (upper_shadow <= rng * 0.15) & ((c - l) / rng >= 0.65)
    # 4. Shooting Star / Long upper shadow (流星线 / 避雷针)
    out["shooting_star"] = (upper_shadow >= 2.0 * body.clip(lower=c * 0.002)) & (lower_shadow <= rng * 0.15) & ((h - c) / rng >= 0.65)
    # 5. Breakdown Marubozu (放量长阴杀跌)
    out["breakdown_marubozu"] = is_bear & (ret <= -0.04) & (body / rng >= 0.70) & (vol_ratio >= 1.2)
    # 6. Strong Bullish Close (强阳收盘确认: 实体收在日内高位且无长上影)
    out["strong_bull_close"] = is_bull & (ret >= 0.015) & ((c - l) / rng >= 0.70) & (~out["shooting_star"])
    return out.fillna(False)


LABELS_CN = {
    "bullish_engulfing": "看涨吞没(阳包阴)",
    "bearish_engulfing": "看跌吞没(阴包阳)",
    "hammer": "锤子线(长下影企稳)",
    "shooting_star": "流星线(长上影避雷针)",
    "breakdown_marubozu": "放量长阴杀跌",
    "strong_bull_close": "强阳收盘确认",
}


def summarize_candles(df: pd.DataFrame) -> dict:
    """Summarize latest-bar and recent-3-bar candlestick signals."""
    flags = compute_candle_flags(df)
    last = flags.iloc[-1]
    latest_hits = [LABELS_CN[k] for k in LABELS_CN if bool(last[k])]
    bearish_latest = [k for k in ("bearish_engulfing", "shooting_star", "breakdown_marubozu") if bool(last[k])]
    bullish_latest = [k for k in ("bullish_engulfing", "hammer", "strong_bull_close") if bool(last[k])]

    recent_3 = []
    tail = flags.tail(3)
    dates = df["date"].tail(3).tolist()
    for dt, (_, row) in zip(dates, tail.iterrows()):
        hits = [LABELS_CN[k] for k in LABELS_CN if bool(row[k])]
        if hits:
            recent_3.append({"date": str(dt), "patterns": hits})

    return {
        "latest_date": str(df["date"].iloc[-1]),
        "latest_patterns": latest_hits,
        "bullish_keys": bullish_latest,
        "bearish_keys": bearish_latest,
        "recent_3_bars": recent_3,
    }
