"""Proactive full-market scanner.

Stage 1 (whole market, ~5,500 stocks + ~1,700 ETFs, one call each): compliance + liquidity filter on today's spot data.
Stage 2 (liquid pool): pull daily history, compute factors, tag setups, rank cross-sectionally.

Scope is honest: stage 2 covers the most liquid names (default 120 stocks + 40 ETFs) because free
data sources cannot serve 7,000 histories quickly; histories are cached per day so repeated scans are fast
and `--pool` can be raised. The output is a RESEARCH WATCHLIST, never a buy list.
"""

from __future__ import annotations

import socket
import time
from datetime import datetime, timedelta
from typing import Literal

import akshare as ak
import pandas as pd

from analysis.indicators import compute_indicators, trend_state
from analysis.regime import load_benchmark, relative_strength
from backtest.strategies import mean_reversion_signals, pullback_in_uptrend_signals
from backtest.validate import load_strategy_status
from config.settings import SCAN_DIR
from data.provenance import load_and_verify_daily

socket.setdefaulttimeout(20)


def classify_board(raw_code: str, asset_type: Literal["stock", "etf"]) -> str:
    code = raw_code.replace("sh", "").replace("sz", "").replace("bj", "")
    if asset_type == "etf":
        return "场内ETF"
    if code.startswith(("688", "689")):
        return "科创板"
    if code.startswith(("300", "301")):
        return "创业板"
    if code.startswith(("600", "601", "603", "605", "000", "001", "002", "003")):
        return "沪深主板"
    return "其他"


def filter_spot_universe(df: pd.DataFrame, asset_type: Literal["stock", "etf"], min_amount: float, exclude_limit_up: bool = True) -> pd.DataFrame:
    """Compliance & liquidity filter on a full-market spot snapshot."""
    out = df.copy()
    out["代码_clean"] = out["代码"].astype(str).str.replace(r"^(sh|sz|bj)", "", regex=True)
    out["board"] = out["代码"].astype(str).apply(lambda x: classify_board(x, asset_type))
    out = out[out["board"].isin(["沪深主板", "创业板", "科创板", "场内ETF"])].copy()
    out = out[~out["名称"].astype(str).str.contains("ST|退", na=False)].copy()
    for col in ["最新价", "涨跌幅", "成交额", "昨收", "今开", "最高", "最低"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["最新价", "涨跌幅", "成交额"])
    out = out[(out["最新价"] > 0) & (out["成交额"] >= min_amount)].copy()
    if exclude_limit_up:
        is20 = out["board"].isin(["科创板", "创业板"])
        out = out[~((is20 & (out["涨跌幅"] >= 19.5)) | (~is20 & (out["涨跌幅"] >= 9.7)))].copy()
    return out.reset_index(drop=True)


def _spot(asset_type: str) -> pd.DataFrame:
    fn = ak.stock_zh_a_spot_sina if asset_type == "stock" else (lambda: ak.fund_etf_category_sina(symbol="ETF基金"))
    last: Exception | None = None
    for wait in (0, 6, 12, 20):  # Sina occasionally throttles the paged spot endpoint and returns an empty page
        time.sleep(wait)
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last = exc
    raise RuntimeError(f"全市场行情接口连续失败({type(last).__name__})，稍后再试；系统不会用旧数据冒充") from last


def stage1(n_stock: int, n_etf: int) -> tuple[pd.DataFrame, dict]:
    st = filter_spot_universe(_spot("stock"), "stock", 3e8)
    etf = filter_spot_universe(_spot("etf"), "etf", 1e8)
    # money-market / bond / near-zero-vol ETFs are not trading candidates
    etf = etf[~etf["名称"].str.contains("货币|债|利率|现金|添益|日利|快线|理财", na=False)].copy()
    meta = {"stock_after_filter": len(st), "etf_after_filter": len(etf)}
    st = st.sort_values("成交额", ascending=False).head(n_stock).assign(asset_type="stock")
    etf = etf.sort_values("成交额", ascending=False).head(n_etf).assign(asset_type="etf")
    return pd.concat([st, etf], ignore_index=True), meta


def _features(sym: str, t: str, name: str, board: str, bench) -> dict | None:
    end = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now() - timedelta(days=400)).strftime("%Y-%m-%d")
    raw, prov = load_and_verify_daily(sym, t, start, end, verify=False)
    if len(raw) < 130:
        return None
    d = compute_indicators(raw)
    last = d.iloc[-1]
    setups = []
    if int(last["sig_breakout"]) == 1:
        setups.append("放量突破")
    if int(pullback_in_uptrend_signals(d).iloc[-1]) == 1:
        setups.append("缩量回踩")
    if int(last["sig_trend"]) == 1:
        setups.append("均线动量")
    if int(mean_reversion_signals(d).iloc[-1]) == 1:
        setups.append("超卖反弹")
    stack = int(last["close"] > last["ma20"]) + int(last["ma20"] > last["ma60"]) + int(last["ma60"] > last["ma120"]) + int(last["close"] > last["ma120"])
    return {
        "symbol": sym, "name": name, "type": t, "board": board, "close": round(float(last["close"]), 3),
        "last_bar": prov.last_bar_date, "stale": prov.is_stale, "trend": trend_state(last), "stack": stack,
        "ret_20d": round(float(last["ret_20d"]), 2), "ret_60d": round(float(last["ret_60d"]), 2),
        "rs_60d": relative_strength(raw, bench), "rsi14": round(float(last["rsi14"]), 1), "atr_pct": round(float(last["atr_pct"]), 2),
        "vol_ratio": round(float(last["vol_ratio"]), 2), "amt20_yi": round(float(last["amt_ma20"]) / 1e8, 2),
        "dd_from_60d_high": round(float(last["dd_from_60d_high"]), 1), "setups": "+".join(setups),
    }


def _pct_rank(s: pd.Series) -> pd.Series:
    return s.rank(pct=True)


def score(df: pd.DataFrame) -> pd.DataFrame:
    """Transparent score, ranked WITHIN asset type (stocks vs ETFs are not comparable):
    momentum 35, relative strength 25, trend structure 25, liquidity 5, calm 10; minus overheating / stale-data penalties."""
    d = df.copy()
    g = d.groupby("type")
    rank = lambda col: g[col].rank(pct=True)  # noqa: E731
    d["score"] = (
        35 * rank("ret_60d") + 25 * d["rs_60d"].fillna(d["ret_60d"]).groupby(d["type"]).rank(pct=True) + 25 * d["stack"] / 4
        + 5 * rank("amt20_yi") + 10 * (1 - rank("atr_pct"))
    )
    d.loc[d["rsi14"] > 78, "score"] -= 10
    d.loc[d["ret_20d"] > 50, "score"] -= 8      # parabolic 20-day run: chasing risk
    d.loc[d["stale"], "score"] -= 50
    d["score"] = d["score"].round(1)
    return d.sort_values("score", ascending=False).reset_index(drop=True)


def run_scan(n_stock: int = 120, n_etf: int = 40, top: int = 20, verbose: bool = True) -> dict:
    t0 = time.time()
    pool, meta = stage1(n_stock, n_etf)
    if verbose:
        print(f"Stage1: stocks passing filters={meta['stock_after_filter']}, ETFs={meta['etf_after_filter']}; deep pool={len(pool)}", flush=True)
    bench, _ = load_benchmark()
    rows, failed = [], []
    for i, r in pool.iterrows():
        try:
            f = _features(str(r["代码_clean"]), r["asset_type"], str(r["名称"]), r["board"], bench)
            if f:
                rows.append(f)
        except Exception as exc:  # noqa: BLE001
            failed.append({"symbol": str(r["代码_clean"]), "error": type(exc).__name__})
        if verbose and (i + 1) % 20 == 0:
            print(f"  stage2 {i + 1}/{len(pool)} ({time.time() - t0:.0f}s)", flush=True)
        time.sleep(0.15)
    if not rows:
        raise RuntimeError("Scan produced no usable rows")
    ranked = score(pd.DataFrame(rows))
    status = load_strategy_status().get("strategies", {})
    SCAN_DIR.mkdir(parents=True, exist_ok=True)
    path = SCAN_DIR / f"scan_{datetime.now().strftime('%Y%m%d')}.csv"
    ranked.to_csv(path, index=False, encoding="utf-8-sig")
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"), "universe": meta, "deep_pool": len(pool),
        "scored": len(ranked), "failed": failed, "csv": str(path), "seconds": round(time.time() - t0, 1),
        "strategy_validated": {k: v["verdict"] for k, v in status.items()},
        "top": ranked.head(top), "with_setup": ranked[ranked["setups"] != ""].head(top),
        "survivorship_note": "扫描只用于前瞻发现，使用当前上市标的；不可用其排名做历史回测",
    }
