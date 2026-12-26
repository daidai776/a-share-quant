"""Higher-value A-share data dimensions: 60m K-lines, restricted unlocks, LHB (龙虎榜), & margin sentiment."""

from __future__ import annotations

from datetime import datetime, timedelta
import json

import akshare as ak
import baostock as bs
import pandas as pd

from config.settings import PARQUET_DIR
from data.provenance import AssetType, exchange_prefix


def fetch_60m_bars(symbol: str, asset_type: AssetType, days: int = 75) -> pd.DataFrame:
    """Fetch 60-minute K-lines via BaoStock with same-day Parquet cache (supports stock & ETF)."""
    if asset_type == "index":
        return pd.DataFrame()
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    pq = PARQUET_DIR / f"{symbol}_{asset_type}_60m.parquet"
    meta = PARQUET_DIR / f"{symbol}_{asset_type}_60m.json"
    if pq.exists() and meta.exists():
        try:
            m = json.loads(meta.read_text(encoding="utf-8"))
            if m.get("fetched_date") == today:
                return pd.read_parquet(pq)
        except Exception:  # noqa: BLE001
            pass

    code = f"{exchange_prefix(symbol, asset_type)}.{symbol}"
    start = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    adj = "3" if asset_type == "etf" else "2"
    lg = bs.login()
    if lg.error_code != "0":
        return pd.DataFrame()
    try:
        rs = bs.query_history_k_data_plus(
            code, "date,time,open,high,low,close,volume,amount",
            start_date=start, end_date=today, frequency="60", adjustflag=adj,
        )
        rows = []
        while rs.next():
            rows.append(rs.get_row_data())
    finally:
        bs.logout()

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=rs.fields)
    t_str = df["time"].astype(str).str.slice(0, 12)
    df["date"] = (
        t_str.str.slice(0, 4) + "-" + t_str.str.slice(4, 6) + "-" + t_str.str.slice(6, 8)
        + " " + t_str.str.slice(8, 10) + ":" + t_str.str.slice(10, 12)
    )
    for col in ["open", "high", "low", "close", "volume", "amount"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])[["date", "open", "high", "low", "close", "volume", "amount"]].reset_index(drop=True)
    df.to_parquet(pq, index=False)
    meta.write_text(json.dumps({"fetched_date": today, "rows": len(df)}), encoding="utf-8")
    return df


def fetch_restricted_unlocks(symbol: str, horizon_days: int = 45) -> dict:
    """Check upcoming restricted share unlocks (限售股解禁排雷) for an A-share stock."""
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    today_dt = datetime.now().date()
    today_str = today_dt.isoformat()
    cache = PARQUET_DIR / f"{symbol}_unlock.json"
    if cache.exists():
        try:
            c = json.loads(cache.read_text(encoding="utf-8"))
            if c.get("fetched_date") == today_str:
                return c["data"]
        except Exception:  # noqa: BLE001
            pass

    try:
        df = ak.stock_restricted_release_queue_em(symbol=symbol)
        if df is None or df.empty:
            data = {"status": "ok", "upcoming": [], "max_upcoming_pct": 0.0, "horizon_days": horizon_days}
        else:
            df["dt"] = pd.to_datetime(df["解禁时间"], errors="coerce").dt.date
            df["pct_total"] = pd.to_numeric(df["占总市值比例"], errors="coerce").fillna(0.0) * 100.0
            cutoff = today_dt + timedelta(days=horizon_days)
            up = df[(df["dt"] >= today_dt) & (df["dt"] <= cutoff)]
            upcoming = [
                {
                    "date": str(r["dt"]),
                    "pct_total_cap": round(float(r["pct_total"]), 2),
                    "type": str(r.get("限售股类型", "")),
                }
                for _, r in up.iterrows()
            ]
            max_pct = max((x["pct_total_cap"] for x in upcoming), default=0.0)
            data = {"status": "ok", "upcoming": upcoming, "max_upcoming_pct": round(max_pct, 2), "horizon_days": horizon_days}
    except Exception as exc:  # noqa: BLE001
        data = {"status": "unavailable", "error": type(exc).__name__, "upcoming": [], "max_upcoming_pct": 0.0, "horizon_days": horizon_days}

    cache.write_text(json.dumps({"fetched_date": today_str, "data": data}, ensure_ascii=False), encoding="utf-8")
    return data


def fetch_recent_lhb(symbol: str, days: int = 15) -> dict:
    """Check recent Dragon-Tiger List (龙虎榜) appearances for speculative/hot-money detection."""
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")
    cache_pq = PARQUET_DIR / f"lhb_market_{today}.parquet"
    df = None
    if cache_pq.exists():
        try:
            df = pd.read_parquet(cache_pq)
        except Exception:  # noqa: BLE001
            df = None
    if df is None:
        try:
            df = ak.stock_lhb_detail_em(start_date=start, end_date=today)
            if df is not None and not df.empty:
                df.to_parquet(cache_pq, index=False)
        except Exception as exc:  # noqa: BLE001
            return {"status": "unavailable", "error": type(exc).__name__, "appearances": 0, "records": []}

    if df is None or df.empty:
        return {"status": "ok", "appearances": 0, "records": []}
    sub = df[df["代码"].astype(str) == symbol]
    recs = [
        {
            "date": str(r["上榜日"]),
            "net_buy_wan": round(float(pd.to_numeric(r.get("龙虎榜净买额", 0), errors="coerce") or 0) / 1e4, 1),
            "reason": str(r.get("上榜原因", ""))[:40],
        }
        for _, r in sub.iterrows()
    ]
    return {"status": "ok", "appearances": len(recs), "records": recs}


def fetch_market_margin_sentiment() -> dict:
    """Fetch SSE margin financing balance (沪市融资余额) trend as market leverage appetite indicator."""
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y%m%d")
    cache = PARQUET_DIR / f"margin_sse_{today}.json"
    if cache.exists():
        try:
            return json.loads(cache.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass

    start = (datetime.now() - timedelta(days=40)).strftime("%Y%m%d")
    try:
        df = ak.stock_margin_sse(start_date=start, end_date=today)
        if df is None or len(df) < 6:
            return {"status": "unavailable"}
        df["bal"] = pd.to_numeric(df["融资余额"], errors="coerce")
        df = df.dropna(subset=["bal"]).sort_values("信用交易日期").reset_index(drop=True)
        latest = float(df["bal"].iloc[-1])
        chg_5d = (latest / float(df["bal"].iloc[-6]) - 1.0) * 100.0
        state = "杠杆回流(偏暖)" if chg_5d > 0.8 else ("杠杆收缩(防御)" if chg_5d < -0.8 else "杠杆平稳")
        data = {
            "status": "ok",
            "date": str(df["信用交易日期"].iloc[-1]),
            "sse_margin_yi": round(latest / 1e8, 1),
            "chg_5d_pct": round(chg_5d, 2),
            "sentiment": state,
        }
        cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return data
    except Exception as exc:  # noqa: BLE001
        return {"status": "unavailable", "error": type(exc).__name__}
