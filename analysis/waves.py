"""Objective multi-timeframe swing structure (ZigZag). 

This is NOT an Elliott wave count (which is subjective). It reports confirmed swing pivots, the
HH/HL vs LH/LL structure, the last leg's retracement and the nearest structural support/resistance,
on monthly / weekly / daily bars. Hourly bars are not available from the free data sources.
"""

from __future__ import annotations

import pandas as pd

TF_THRESHOLDS = {"monthly": 0.15, "weekly": 0.10, "daily": 0.07}
INDEX_TF_THRESHOLDS = {"monthly": 0.10, "weekly": 0.06, "daily": 0.035}


def resample_ohlc(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    d = df.copy()
    d["dt"] = pd.to_datetime(d["date"])
    g = d.set_index("dt").resample(rule).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "amount": "sum"}
    ).dropna(subset=["close"])
    g["date"] = g.index.strftime("%Y-%m-%d")
    return g.reset_index(drop=True)


def zigzag_pivots(df: pd.DataFrame, threshold: float) -> list[dict]:
    """Confirmed swing pivots: a reversal of >= threshold from the running extreme confirms the prior one."""
    highs, lows, dates = df["high"].astype(float).tolist(), df["low"].astype(float).tolist(), df["date"].tolist()
    if len(df) < 3:
        return []
    pivots: list[dict] = []
    direction = 0  # 1 = tracking a high, -1 = tracking a low
    ext_i, ext_p = 0, highs[0]
    lo_i, lo_p = 0, lows[0]
    hi_i, hi_p = 0, highs[0]
    for i in range(1, len(df)):
        if direction == 0:
            if highs[i] > hi_p:
                hi_i, hi_p = i, highs[i]
            if lows[i] < lo_p:
                lo_i, lo_p = i, lows[i]
            if hi_p > 0 and lows[i] <= hi_p * (1 - threshold) and hi_i < i:
                pivots.append({"i": hi_i, "date": dates[hi_i], "price": hi_p, "type": "H"})
                direction, ext_i, ext_p = -1, i, lows[i]
            elif lo_p > 0 and highs[i] >= lo_p * (1 + threshold) and lo_i < i:
                pivots.append({"i": lo_i, "date": dates[lo_i], "price": lo_p, "type": "L"})
                direction, ext_i, ext_p = 1, i, highs[i]
        elif direction == 1:
            if highs[i] > ext_p:
                ext_i, ext_p = i, highs[i]
            elif lows[i] <= ext_p * (1 - threshold):
                pivots.append({"i": ext_i, "date": dates[ext_i], "price": ext_p, "type": "H"})
                direction, ext_i, ext_p = -1, i, lows[i]
        else:
            if lows[i] < ext_p:
                ext_i, ext_p = i, lows[i]
            elif highs[i] >= ext_p * (1 + threshold):
                pivots.append({"i": ext_i, "date": dates[ext_i], "price": ext_p, "type": "L"})
                direction, ext_i, ext_p = 1, i, highs[i]
    return pivots


def summarize_structure(df: pd.DataFrame, threshold: float, label: str) -> dict:
    pivots = zigzag_pivots(df, threshold)
    last_close = float(df["close"].iloc[-1])
    out: dict = {"timeframe": label, "threshold_pct": threshold * 100, "bars": len(df), "pivots_confirmed": len(pivots)}
    if len(pivots) < 3:
        out.update(structure="数据不足/结构未形成", last_pivots=pivots[-3:])
        return out
    highs = [p for p in pivots if p["type"] == "H"][-2:]
    lows = [p for p in pivots if p["type"] == "L"][-2:]
    if len(highs) == 2 and len(lows) == 2:
        hh, hl = highs[1]["price"] > highs[0]["price"], lows[1]["price"] > lows[0]["price"]
        lh, ll = highs[1]["price"] < highs[0]["price"], lows[1]["price"] < lows[0]["price"]
        structure = "上升结构(HH+HL)" if hh and hl else "下降结构(LH+LL)" if lh and ll else "收敛/扩张盘整"
    else:
        structure = "结构未充分形成"
    last, prev = pivots[-1], pivots[-2]
    leg = abs(last["price"] - prev["price"])
    retr = abs(last_close - last["price"]) / leg if leg else None
    if retr is not None and retr > 1.0:
        structure += ("【已收复前一波全部跌幅,尚待新高确认】" if last["type"] == "L" else "【已跌破前一波起点,结构受损】")

    # Fibonacci retracement / extension levels & Gann 50% midpoint + time-window check
    hi_leg = max(last["price"], prev["price"])
    lo_leg = min(last["price"], prev["price"])
    gann_50 = round((hi_leg + lo_leg) / 2.0, 4)
    if last["type"] == "H":
        # Retracing down from a confirmed High
        fib_382 = round(hi_leg - 0.382 * leg, 4)
        fib_618 = round(hi_leg - 0.618 * leg, 4)
        fib_ext_1618 = round(lo_leg + 1.618 * leg, 4)
    else:
        # Bouncing up from a confirmed Low
        fib_382 = round(lo_leg + 0.382 * leg, 4)
        fib_618 = round(lo_leg + 0.618 * leg, 4)
        fib_ext_1618 = round(hi_leg - 1.618 * leg, 4)

    bars_since = (len(df) - 1) - int(last["i"])
    gann_windows = (8, 13, 21, 34, 55, 89)
    nearest_win = min(gann_windows, key=lambda w: abs(bars_since - w))
    in_time_window = abs(bars_since - nearest_win) <= 1

    supports = [p["price"] for p in pivots if p["type"] == "L" and p["price"] < last_close]
    resists = [p["price"] for p in pivots if p["type"] == "H" and p["price"] > last_close]
    out.update(
        structure=structure,
        last_confirmed_pivot={"type": last["type"], "date": last["date"], "price": round(last["price"], 4)},
        current_move="自低点反弹中" if last["type"] == "L" else "自高点回落中",
        retracement_of_prior_leg=None if retr is None else round(retr, 3),
        fib_levels={"0.382": fib_382, "0.500_gann": gann_50, "0.618": fib_618, "ext_1.618": fib_ext_1618},
        above_gann_50=bool(last_close >= gann_50),
        gann_time={"bars_since_pivot": bars_since, "nearest_window": nearest_win, "in_window": in_time_window},
        nearest_support=round(max(supports), 4) if supports else None,
        nearest_resistance=round(min(resists), 4) if resists else None,
        recent_pivots=[{"type": p["type"], "date": p["date"], "price": round(p["price"], 4)} for p in pivots[-4:]],
    )
    return out


def multi_timeframe_structure(
    daily: pd.DataFrame,
    asset_type: str = "stock",
    hourly: pd.DataFrame | None = None,
) -> dict:
    thr = INDEX_TF_THRESHOLDS if asset_type == "index" else TF_THRESHOLDS
    hourly_res = (
        summarize_structure(hourly, 0.03, "hourly_60m")
        if (hourly is not None and len(hourly) >= 30)
        else {"timeframe": "hourly_60m", "structure": "未拉取60分钟K线(指数暂不支持)"}
    )
    return {
        "monthly": summarize_structure(resample_ohlc(daily, "ME"), thr["monthly"], "monthly"),
        "weekly": summarize_structure(resample_ohlc(daily, "W-FRI"), thr["weekly"], "weekly"),
        "daily": summarize_structure(daily, thr["daily"], "daily"),
        "hourly": hourly_res,
        "note": "客观摆动结构(ZigZag),不是主观艾略特浪计数; 指数日线阈值3.5%, 个股/ETF日线阈值7%, 60分钟阈值3%。",
    }
