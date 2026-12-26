"""Market regime from the CSI 300 benchmark (also used for relative-strength)."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from config.settings import BENCHMARK_INDEX
from data.provenance import load_and_verify_daily


SECONDARY_BENCHMARK = "399006"  # ChiNext Index for Dow Theory dual-index confirmation


def load_benchmark(years: int = 3, symbol: str = BENCHMARK_INDEX) -> tuple[pd.DataFrame | None, dict]:
    end = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now() - timedelta(days=365 * years)).strftime("%Y-%m-%d")
    try:
        df, prov = load_and_verify_daily(symbol, "index", start, end, verify=False)
        return df, prov.to_dict()
    except Exception as exc:  # noqa: BLE001
        return None, {"error": f"{type(exc).__name__}: {exc}"}


def _single_index_trend(bench: pd.DataFrame | None) -> str:
    if bench is None or len(bench) < 130:
        return "未知"
    c = bench["close"].astype(float)
    ma20, ma60, ma120 = c.rolling(20).mean(), c.rolling(60).mean(), c.rolling(120).mean()
    last = float(c.iloc[-1])
    if last > ma60.iloc[-1] > ma120.iloc[-1] and ma20.iloc[-1] > ma60.iloc[-1]:
        return "上升趋势"
    if last < ma60.iloc[-1] < ma120.iloc[-1]:
        return "下降趋势"
    return "震荡"


def classify_regime(bench: pd.DataFrame | None, secondary: pd.DataFrame | None = None) -> dict:
    if bench is None or len(bench) < 130:
        return {"regime": "未知", "reason": "基准指数数据不可用，无法判定市场环境"}
    c = bench["close"].astype(float)
    ma60, ma120 = c.rolling(60).mean(), c.rolling(120).mean()
    vol = c.pct_change().rolling(20).std().iloc[-1] * (252 ** 0.5) * 100
    last = float(c.iloc[-1])
    regime = _single_index_trend(bench)

    # Dow Theory dual-index confirmation (CSI 300 + ChiNext 399006)
    if secondary is None:
        secondary, _ = load_benchmark(years=2, symbol=SECONDARY_BENCHMARK)
    sec_regime = _single_index_trend(secondary)
    if regime == sec_regime and regime in ("上升趋势", "下降趋势"):
        dow_confirm = f"道氏双指数共振({regime})"
    elif sec_regime == "未知":
        dow_confirm = "次级指数暂缺(未做双指数确认)"
    else:
        dow_confirm = f"道氏指数背离(沪深300={regime}, 创业板指={sec_regime})"

    return {
        "regime": regime,
        "secondary_regime": sec_regime,
        "dow_confirmation": dow_confirm,
        "benchmark": f"沪深300({BENCHMARK_INDEX})",
        "benchmark_last_date": str(bench["date"].iloc[-1]),
        "close": round(last, 2), "ma60": round(float(ma60.iloc[-1]), 2), "ma120": round(float(ma120.iloc[-1]), 2),
        "ret_20d_pct": round(float(c.pct_change(20).iloc[-1] * 100), 2),
        "ret_60d_pct": round(float(c.pct_change(60).iloc[-1] * 100), 2),
        "realized_vol_ann_pct": round(float(vol), 1),
        "high_vol": bool(vol > 25),
    }


def relative_strength(asset: pd.DataFrame, bench: pd.DataFrame | None, n: int = 60) -> float | None:
    if bench is None:
        return None
    m = pd.merge(asset[["date", "close"]], bench[["date", "close"]], on="date", suffixes=("_a", "_b")).tail(n + 1)
    if len(m) < n + 1:
        return None
    return round(float((m["close_a"].iloc[-1] / m["close_a"].iloc[0] - m["close_b"].iloc[-1] / m["close_b"].iloc[0]) * 100), 2)
