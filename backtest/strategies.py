"""Baseline transferable strategies for STAR 50 and general A-share testing."""

from __future__ import annotations

import pandas as pd


def trend_momentum_signals(
    df: pd.DataFrame,
    fast_ma: int = 10,
    slow_ma: int = 30,
    trend_ma: int = 60,
) -> pd.Series:
    """
    Dual-MA momentum with long-term trend filter.
    Buy (1) when fast_ma > slow_ma and close > trend_ma.
    Sell (-1) when fast_ma < slow_ma.
    """
    close = df["close"].astype(float)
    ma_fast = close.rolling(fast_ma).mean()
    ma_slow = close.rolling(slow_ma).mean()
    ma_trend = close.rolling(trend_ma).mean()

    sig = pd.Series(0, index=df.index, dtype=int)
    buy_cond = (ma_fast > ma_slow) & (ma_fast.shift(1) <= ma_slow.shift(1)) & (close > ma_trend)
    sell_cond = (ma_fast < ma_slow) & (ma_fast.shift(1) >= ma_slow.shift(1))
    sig[buy_cond] = 1
    sig[sell_cond] = -1
    return sig


def volume_breakout_pullback_signals(
    df: pd.DataFrame,
    lookback_high: int = 20,
    vol_ma_window: int = 20,
    vol_ratio: float = 1.3,
    exit_ma: int = 20,
) -> pd.Series:
    """
    Volume-confirmed breakout above N-day high, exiting on close below exit_ma.
    """
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    vol = df["volume"].astype(float)

    prev_high = high.shift(1).rolling(lookback_high).max()
    vol_ma = vol.shift(1).rolling(vol_ma_window).mean()
    ma_exit = close.rolling(exit_ma).mean()

    sig = pd.Series(0, index=df.index, dtype=int)
    buy_cond = (close > prev_high) & (vol > vol_ma * vol_ratio)
    sell_cond = close < ma_exit
    sig[buy_cond] = 1
    sig[sell_cond] = -1
    return sig


def pullback_in_uptrend_signals(
    df: pd.DataFrame,
    pull_ma: int = 20,
    trend_ma: int = 60,
    max_vol_ratio: float = 0.8,
    band: float = 0.02,
) -> pd.Series:
    """Shrinking-volume pullback to the rising MA20 inside an uptrend; exit below MA60 or 3% under MA20."""
    close = df["close"].astype(float)
    vol = df["volume"].astype(float)
    ma_p, ma_t = close.rolling(pull_ma).mean(), close.rolling(trend_ma).mean()
    vol_ratio = vol / vol.rolling(20).mean()
    uptrend = (ma_p > ma_t) & (ma_t > ma_t.shift(10)) & (close > ma_t)
    near = (close <= ma_p * (1 + band)) & (close >= ma_p * (1 - band))
    sig = pd.Series(0, index=df.index, dtype=int)
    sig[uptrend & near & (vol_ratio < max_vol_ratio)] = 1
    sig[(close < ma_t) | (close < ma_p * 0.97)] = -1
    return sig


def mean_reversion_signals(
    df: pd.DataFrame,
    rsi_buy: float = 30.0,
    rsi_exit: float = 50.0,
    long_ma: int = 120,
) -> pd.Series:
    """Oversold bounce: RSI14 below `rsi_buy` while still above a long-term MA; exit when RSI recovers."""
    close = df["close"].astype(float)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - 100 / (1 + gain / loss.replace(0, float("nan")))
    ma_long = close.rolling(long_ma).mean()
    sig = pd.Series(0, index=df.index, dtype=int)
    sig[(rsi < rsi_buy) & (close > ma_long * 0.9)] = 1
    sig[rsi > rsi_exit] = -1
    return sig


def classic_confluence_signals(
    df: pd.DataFrame,
    lookback_high: int = 20,
    vol_ratio: float = 1.3,
    exit_ma: int = 20,
) -> pd.Series:
    """
    5-Book Classic Confluence:
      - Dow trend: close > MA60 and MA20 > MA60
      - Murphy breakout: close > N-day high & volume > vol_ma20 * vol_ratio
      - Gann 50% rule: close > 60-day range midpoint (strong half)
      - Nison candle filter: bullish close without shooting-star rejection
      - Exit: close < exit_ma or breakdown_marubozu
    """
    from analysis.candles import compute_candle_flags

    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    vol = df["volume"].astype(float)

    ma20 = close.rolling(20).mean()
    ma60 = close.rolling(60).mean()
    prev_high = high.shift(1).rolling(lookback_high).max()
    vol_ma = vol.shift(1).rolling(20).mean()
    gann_mid_60 = (high.shift(1).rolling(60).max() + low.shift(1).rolling(60).min()) / 2.0
    ma_exit = close.rolling(exit_ma).mean()
    candles = compute_candle_flags(df)

    dow_ok = (close > ma60) & (ma20 > ma60)
    gann_ok = close > gann_mid_60
    candle_ok = (close > df["open"].astype(float)) & (~candles["shooting_star"])
    buy_cond = dow_ok & gann_ok & (close > prev_high) & (vol > vol_ma * vol_ratio) & candle_ok
    sell_cond = (close < ma_exit) | candles["breakdown_marubozu"]

    sig = pd.Series(0, index=df.index, dtype=int)
    sig[buy_cond] = 1
    sig[sell_cond] = -1
    return sig


def donchian_turtle_signals(
    df: pd.DataFrame,
    entry_n: int = 55,
    exit_n: int = 20,
) -> pd.Series:
    """
    Long-horizon Turtle Donchian dual-channel trend following (low turnover, large swings).
    Buy when close breaks above prior entry_n-day high; exit when close breaks below prior exit_n-day low.
    """
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)

    prev_entry_high = high.shift(1).rolling(entry_n).max()
    prev_exit_low = low.shift(1).rolling(exit_n).min()

    sig = pd.Series(0, index=df.index, dtype=int)
    sig[close > prev_entry_high] = 1
    sig[close < prev_exit_low] = -1
    return sig


def vcp_breakout_signals(
    df: pd.DataFrame,
    vol_short: int = 10,
    vol_long: int = 60,
    squeeze_ratio: float = 0.80,
    high_n: int = 15,
    exit_ma: int = 20,
) -> pd.Series:
    """
    Volatility Contraction Pattern (VCP) squeeze breakout:
    Require recent volatility contraction (vol_short <= vol_long * squeeze_ratio within past 5 bars)
    while above MA60, then enter on volume-confirmed breakout above prior high_n-day high.
    """
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    vol = df["volume"].astype(float)

    ret = close.pct_change()
    vol_s = ret.rolling(vol_short).std()
    vol_l = ret.rolling(vol_long).std().replace(0, float("nan"))
    squeezed = (vol_s <= vol_l * squeeze_ratio).astype(int).rolling(5).max() >= 1

    ma60 = close.rolling(60).mean()
    ma_exit = close.rolling(exit_ma).mean()
    prev_high = high.shift(1).rolling(high_n).max()
    vol_ma20 = vol.shift(1).rolling(20).mean()

    buy_cond = squeezed & (close > ma60) & (close > prev_high) & (vol > vol_ma20 * 1.2)
    sell_cond = close < ma_exit

    sig = pd.Series(0, index=df.index, dtype=int)
    sig[buy_cond] = 1
    sig[sell_cond] = -1
    return sig


def active_ma_pullback_v2_signals(
    df: pd.DataFrame,
    pull_ma: int = 20,
    max_vol_ratio: float = 0.85,
    min_wave_pct: float = 10.0,
    band: float = 0.03,
) -> pd.Series:
    """
    V2 Active Second-Wave MA Pullback (二波缩量踩线 + 年线MA250压顶排雷):
      - Prior 20-day impulse wave amplitude >= `min_wave_pct`% (active momentum gene)
      - Bull trend alignment: close > MA60, MA20 > MA60, rising MA20
      - MA250 overhead filter: either close >= MA250 (or MA250 unavailable), or MA250 is >10% away (not capping upside)
      - Shrinking-volume pullback to rising MA10/MA_pull (`vol < vol_ma5 * max_vol_ratio`, real pullback from 15d high)
      - Exit: close < MA20 * 0.965 or close < MA60
    """
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    vol = df["volume"].astype(float)

    ma10 = close.rolling(10).mean()
    ma_p = close.rolling(pull_ma).mean()
    ma60 = close.rolling(60).mean()
    ma250 = close.rolling(250).mean()

    vol_ma5 = vol.shift(1).rolling(5).mean().replace(0, float("nan"))
    vol_shrink = (vol / vol_ma5) <= max_vol_ratio

    wave_amp = (high.shift(1).rolling(20).max() / low.shift(1).rolling(25).min() - 1.0) * 100.0
    active_gene = wave_amp >= min_wave_pct

    dd15 = (close / high.shift(1).rolling(15).max() - 1.0) * 100.0
    real_pullback = (dd15 <= -3.0) & (dd15 >= -18.0)

    no_ma250_trap = ma250.isna() | (close >= ma250) | ((ma250 / close - 1.0) > 0.10)
    uptrend = (close > ma60) & (ma_p > ma60) & (ma_p >= ma_p.shift(5) * 0.997) & no_ma250_trap

    near_ma = (
        ((close - ma_p).abs() / ma_p <= band) | ((close - ma10).abs() / ma10 <= band * 0.85)
    ) & (close >= ma_p * 0.975)

    sig = pd.Series(0, index=df.index, dtype=int)
    sig[uptrend & active_gene & real_pullback & near_ma & vol_shrink] = 1
    sig[(close < ma_p * 0.965) | (close < ma60)] = -1
    return sig


STRATEGY_REGISTRY = {
    "trend_momentum": (trend_momentum_signals, {"fast_ma": [5, 10, 20], "slow_ma": [20, 30, 40], "trend_ma": [60]}),
    "volume_breakout": (volume_breakout_pullback_signals, {"lookback_high": [10, 20, 30], "vol_ratio": [1.0, 1.3, 1.6], "exit_ma": [20]}),
    "classic_confluence": (classic_confluence_signals, {"lookback_high": [10, 20, 30], "vol_ratio": [1.0, 1.3, 1.6], "exit_ma": [20]}),
    "donchian_turtle": (donchian_turtle_signals, {"entry_n": [40, 55, 70], "exit_n": [15, 20, 25]}),
    "vcp_breakout": (vcp_breakout_signals, {"squeeze_ratio": [0.75, 0.80, 0.85], "high_n": [15, 20], "exit_ma": [20]}),
    "pullback_uptrend": (pullback_in_uptrend_signals, {"pull_ma": [10, 20], "max_vol_ratio": [0.7, 0.9], "band": [0.02, 0.03]}),
    "active_pullback_v2": (active_ma_pullback_v2_signals, {"pull_ma": [15, 20], "max_vol_ratio": [0.75, 0.85, 0.95], "min_wave_pct": [8.0, 10.0, 12.0]}),
    "mean_reversion": (mean_reversion_signals, {"rsi_buy": [25.0, 30.0, 35.0], "rsi_exit": [50.0, 55.0]}),
}

# Default (centre-of-grid) parameters used for live signals
DEFAULT_PARAMS = {
    "trend_momentum": {"fast_ma": 10, "slow_ma": 30, "trend_ma": 60},
    "volume_breakout": {"lookback_high": 20, "vol_ratio": 1.3, "exit_ma": 20},
    "classic_confluence": {"lookback_high": 20, "vol_ratio": 1.3, "exit_ma": 20},
    "donchian_turtle": {"entry_n": 55, "exit_n": 20},
    "vcp_breakout": {"squeeze_ratio": 0.80, "high_n": 15, "exit_ma": 20},
    "pullback_uptrend": {"pull_ma": 20, "max_vol_ratio": 0.7, "band": 0.02},
    "active_pullback_v2": {"pull_ma": 20, "max_vol_ratio": 0.85, "min_wave_pct": 10.0},
    "mean_reversion": {"rsi_buy": 30.0, "rsi_exit": 50.0},
}
