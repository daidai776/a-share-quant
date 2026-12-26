"""Build the full research context for one asset (data + indicators + waves + regime + fundamentals + account)."""

from __future__ import annotations

from datetime import datetime, timedelta
import json

import akshare as ak
import baostock as bs
import pandas as pd

from analysis.candles import summarize_candles
from analysis.indicators import compute_indicators, trend_state
from analysis.regime import classify_regime, load_benchmark, relative_strength
from analysis.waves import multi_timeframe_structure
from config.settings import PARQUET_DIR, PROFILES, profile_for_symbol
from data.events_and_flows import fetch_60m_bars, fetch_market_margin_sentiment, fetch_recent_lhb, fetch_restricted_unlocks
from data.provenance import exchange_prefix, load_and_verify_daily
from paper.ledger import PaperLedger


def fetch_stock_valuation(symbol: str, years: int = 5) -> dict:
    """Fetch 5-year PE-TTM, PB-MRQ, turnover and ST flag via BaoStock, with same-day cache."""
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = PARQUET_DIR / f"{symbol}_valuation.json"
    today = datetime.now().strftime("%Y-%m-%d")
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("fetched_date") == today:
                return cached["data"]
        except Exception:  # noqa: BLE001
            pass

    code = f"{exchange_prefix(symbol, 'stock')}.{symbol}"
    start = (datetime.now() - timedelta(days=365 * years)).strftime("%Y-%m-%d")
    lg = bs.login()
    if lg.error_code != "0":
        return {"status": "unavailable", "error": f"BaoStock login failed: {lg.error_msg}"}
    try:
        rs = bs.query_history_k_data_plus(
            code, "date,turn,peTTM,pbMRQ,isST", start_date=start, end_date=today, frequency="d", adjustflag="2"
        )
        rows = []
        while rs.next():
            rows.append(rs.get_row_data())
    finally:
        bs.logout()

    if not rows:
        return {"status": "unavailable", "error": "empty"}
    df = pd.DataFrame(rows, columns=rs.fields)
    for col in ("turn", "peTTM", "pbMRQ", "isST"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    last = df.iloc[-1]
    pe_pos = df["peTTM"][df["peTTM"] > 0].dropna()
    pb_pos = df["pbMRQ"][df["pbMRQ"] > 0].dropna()
    pe_now = float(last["peTTM"]) if pd.notna(last["peTTM"]) else None
    pb_now = float(last["pbMRQ"]) if pd.notna(last["pbMRQ"]) else None
    pe_pct = round(float((pe_pos <= pe_now).mean() * 100), 1) if (pe_now and pe_now > 0 and len(pe_pos) > 20) else None
    pb_pct = round(float((pb_pos <= pb_now).mean() * 100), 1) if (pb_now and pb_now > 0 and len(pb_pos) > 20) else None

    data = {
        "status": "ok",
        "source": "baostock",
        "as_of": str(last["date"]),
        "pe_ttm": round(pe_now, 2) if pe_now is not None else None,
        "pe_5y_percentile": pe_pct,
        "pb_mrq": round(pb_now, 2) if pb_now is not None else None,
        "pb_5y_percentile": pb_pct,
        "turnover_pct": round(float(last["turn"]), 2) if pd.notna(last["turn"]) else None,
        "is_st": bool(int(last["isST"]) == 1) if pd.notna(last["isST"]) else False,
    }
    cache_path.write_text(json.dumps({"fetched_date": today, "data": data}, ensure_ascii=False), encoding="utf-8")
    return data


def fetch_stock_fundamentals(symbol: str) -> dict:
    """Quality metrics (Sina financial abstract) + 5Y valuation percentiles (BaoStock PE-TTM / PB-MRQ)."""
    val = fetch_stock_valuation(symbol)
    try:
        df = ak.stock_financial_abstract(symbol=symbol)
        periods = sorted([c for c in df.columns if str(c).isdigit()], reverse=True)
        if df.empty or not periods:
            return {"status": "partial", "error": "financial abstract empty", "valuation": val}
        latest = periods[0]
        wanted = ["净资产收益率(ROE)", "毛利率", "资产负债率", "营业总收入增长率", "归母净利润增长率", "经营现金流量净额", "归母净利润"]
        metrics: dict = {}
        for _, row in df.iterrows():
            name = str(row.get("指标", ""))
            for w in wanted:
                if w in name and name not in metrics:
                    metrics[name] = row[latest]
        return {"status": "ok", "report_period": latest, "metrics": metrics, "valuation": val}
    except Exception as exc:  # noqa: BLE001
        return {"status": "partial", "error": f"{type(exc).__name__}: {str(exc)[:80]}", "valuation": val}


def build_context(symbol: str, asset_type: str, profile_name: str | None = None, sector: str | None = None, years: int = 10) -> dict:
    profile_name = profile_name or profile_for_symbol(symbol, asset_type)
    profile = PROFILES[profile_name]
    end = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now() - timedelta(days=365 * years)).strftime("%Y-%m-%d")

    raw, prov = load_and_verify_daily(symbol, asset_type, start, end, verify=True)
    d = compute_indicators(raw)
    last = d.iloc[-1]
    bench, bench_prov = load_benchmark()
    regime = classify_regime(bench)

    ledger = PaperLedger()
    summary = ledger.get_summary()
    cand_ret = raw["close"].astype(float).pct_change()
    holding_rets: dict[str, pd.Series] = {}
    for p in summary["open_positions"]:
        if p["symbol"] != symbol:
            try:
                h, _ = load_and_verify_daily(p["symbol"], p["asset_type"], start, end, verify=False)
                holding_rets[p["symbol"]] = h["close"].astype(float).pct_change()
            except Exception:  # noqa: BLE001
                pass
    corr = PaperLedger.compute_candidate_correlations(cand_ret, holding_rets) if holding_rets else {}

    hourly_df = fetch_60m_bars(symbol, asset_type) if asset_type in ("stock", "etf") else None
    events = {
        "unlocks": fetch_restricted_unlocks(symbol) if asset_type == "stock" else {"status": "n/a_for_etf"},
        "lhb_15d": fetch_recent_lhb(symbol) if asset_type == "stock" else {"status": "n/a_for_etf"},
        "market_margin": fetch_market_margin_sentiment(),
    }

    return {
        "symbol": symbol, "asset_type": asset_type, "sector": sector or "unspecified",
        "profile": profile, "profile_name": profile_name,
        "provenance": prov.to_dict(), "benchmark_provenance": bench_prov,
        "raw": raw, "frame": d, "last": last,
        "trend_state": trend_state(last),
        "waves": multi_timeframe_structure(raw, asset_type=asset_type, hourly=hourly_df),
        "candles": summarize_candles(raw),
        "events": events,
        "regime": regime, "rs_60d_vs_csi300_pct": relative_strength(raw, bench),
        "fundamentals": fetch_stock_fundamentals(symbol) if asset_type == "stock" else {"status": "n/a_for_etf"},
        "ledger_summary": summary, "correlations_60d": corr,
    }
