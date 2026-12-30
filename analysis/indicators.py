"""Technical / quantitative indicator computation shared by snapshot, scanner and red-team."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtest.strategies import trend_momentum_signals, volume_breakout_pullback_signals


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy().reset_index(drop=True)
    c, h, l, v, amt = (d[k].astype(float) for k in ("close", "high", "low", "volume", "amount"))
    for n in (5, 10, 20, 60, 120, 250):
        d[f"ma{n}"] = c.rolling(n).mean()
    d["vol_ma20"] = v.rolling(20).mean()
    d["vol_ratio"] = v / d["vol_ma20"]
    d["amt_ma20"] = amt.rolling(20).mean()
    for n in (5, 20, 60):
        d[f"ret_{n}d"] = c.pct_change(n) * 100
    d["high_20d"], d["low_20d"] = h.rolling(20).max(), l.rolling(20).min()
    d["high_60d"], d["low_60d"] = h.rolling(60).max(), l.rolling(60).min()
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    d["rsi14"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    d["atr14"] = tr.rolling(14).mean()
    d["atr_pct"] = d["atr14"] / c * 100
    d["ret_1d"] = c.pct_change() * 100
    d["vol20_ann"] = c.pct_change().rolling(20).std() * np.sqrt(252) * 100
    d["dd_from_60d_high"] = (c / d["high_60d"] - 1) * 100
    d["sig_trend"] = trend_momentum_signals(d)
    d["sig_breakout"] = volume_breakout_pullback_signals(d)
    return d


def trend_state(row: pd.Series) -> str:
    """Objective trend label from the moving-average stack."""
    c, m20, m60, m120 = row["close"], row["ma20"], row["ma60"], row["ma120"]
    if pd.isna(m60):
        return "数据不足"
    if c > m20 > m60 and (pd.isna(m120) or m60 >= m120 * 0.98):
        return "上升趋势"
    if c > m60 and m20 >= m60:
        return "偏强震荡"
    if c < m20 < m60 and (pd.isna(m120) or c < m120):
        return "下降趋势"
    if c < m60:
        return "偏弱震荡"
    return "震荡"
