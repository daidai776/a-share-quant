"""Local HTTP server backing the A-Share Quant Terminal dashboard (read-only; never executes live orders)."""

from __future__ import annotations

from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse
import webbrowser

import pandas as pd

from analysis.candles import summarize_candles
from analysis.indicators import compute_indicators
from analysis.microstructure import compute_anomaly_radar, fetch_intraday_t_clock
from analysis.regime import classify_regime
from analysis.waves import multi_timeframe_structure
from backtest.etf_rotation import get_current_rotation_picks
from config.settings import (
    LIVE_TRADING_ENABLED,
    PARQUET_DIR,
    REPORT_DIR,
    STORAGE_DIR,
)
from data.events_and_flows import fetch_60m_bars, fetch_market_margin_sentiment
from data.intraday import fetch_intraday_quotes, get_settlement_calendar_tip, is_a_share_trading_now
from data.provenance import AssetType, actual_adjust, load_and_verify_daily
from data.ths_sync import load_active_watchlist
from monitor.intraday import ALERTS_LOG, evaluate_intraday
from paper.ledger import PaperLedger
from scanner.v2_screener import run_v2_mainboard_screen

assert not LIVE_TRADING_ENABLED, "Dashboard refuses to run when LIVE_TRADING_ENABLED is True"

DASHBOARD_DIR = Path(__file__).resolve().parent
INDEX_HTML_PATH = DASHBOARD_DIR / "index.html"
STRATEGY_STATUS_PATH = STORAGE_DIR / "strategy_status.json"

_CACHE_LOCK = threading.Lock()
_CACHE: dict[str, tuple[float, Any]] = {}


def _clean_json(obj: Any) -> Any:
    """Recursively replace NaN/Inf and numpy scalars with strict JSON-safe Python values."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return _clean_json(obj.item())
        except Exception:  # noqa: BLE001
            pass
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    try:
        if pd.isna(obj):
            return None
    except Exception:  # noqa: BLE001
        pass
    return str(obj)


def _cached_call(key: str, ttl_sec: float, fn, force: bool = False) -> Any:
    now = time.monotonic()
    with _CACHE_LOCK:
        entry = _CACHE.get(key)
        if not force and entry and (now - entry[0]) < ttl_sec:
            return entry[1]
    val = fn()
    with _CACHE_LOCK:
        _CACHE[key] = (now, val)
    return val


def _load_local_regime() -> dict:
    p300 = PARQUET_DIR / "000300_index_none.parquet"
    p399 = PARQUET_DIR / "399006_index_none.parquet"
    try:
        b300 = pd.read_parquet(p300) if p300.exists() else None
        b399 = pd.read_parquet(p399) if p399.exists() else None
        if b300 is not None and not b300.empty:
            return classify_regime(b300, b399)
    except Exception:  # noqa: BLE001
        pass
    return {"regime": "未知", "dow_confirmation": "本地基准缓存未就绪"}


def _load_latest_margin() -> dict | None:
    try:
        files = sorted(PARQUET_DIR.glob("margin_sse_*.json"))
        if files:
            return json.loads(files[-1].read_text(encoding="utf-8"))
        return fetch_market_margin_sentiment()
    except Exception:  # noqa: BLE001
        return None


def _load_recent_alerts(limit: int = 15) -> list[dict]:
    if not ALERTS_LOG.exists():
        return []
    rows: list[dict] = []
    try:
        lines = ALERTS_LOG.read_text(encoding="utf-8").splitlines()
        for line in reversed(lines[-limit * 2 :]):
            try:
                rows.append(json.loads(line))
                if len(rows) >= limit:
                    break
            except Exception:  # noqa: BLE001
                continue
    except Exception:  # noqa: BLE001
        return []
    return rows


def build_overview_payload() -> dict:
    led = PaperLedger()
    summary = led.get_summary()
    open_positions = summary["open_positions"]
    cash = float(summary["cash"])
    watchlist = load_active_watchlist()

    intraday = evaluate_intraday(watchlist, notify=False, dedup_today=False)
    qmap = {q["symbol"]: q for q in intraday.get("quotes", [])}

    enriched_holdings: list[dict] = []
    total_mv = 0.0
    total_cost = 0.0
    for p in open_positions:
        sym = p["symbol"]
        q = qmap.get(sym, {})
        shares = int(p["shares"])
        avg_cost = float(p["avg_cost"])
        stop_px = float(p["stop_loss_price"])
        price = float(q.get("price") or avg_cost)
        mv = shares * price
        cost_basis = shares * avg_cost
        total_mv += mv
        total_cost += cost_basis
        pnl_rmb = mv - cost_basis
        pnl_pct = (price / avg_cost - 1.0) * 100.0 if avg_cost > 0 else 0.0
        dist_stop_pct = (price / stop_px - 1.0) * 100.0 if stop_px > 0 else 0.0
        anom_info: dict = {}
        try:
            adj_h = actual_adjust(p["asset_type"], "qfq")
            pq_h = PARQUET_DIR / f"{sym}_{p['asset_type']}_{adj_h}.parquet"
            if pq_h.exists():
                df_h = pd.read_parquet(pq_h)
                anom_info = compute_anomaly_radar(df_h, sym, asset_type=p["asset_type"])
        except Exception:  # noqa: BLE001
            anom_info = {}
        enriched_holdings.append({
            "symbol": sym,
            "name": q.get("name") or sym,
            "asset_type": p["asset_type"],
            "sector": p.get("sector") or "未分类",
            "profile_name": p.get("profile_name") or "standard_stock",
            "shares": shares,
            "avg_cost": round(avg_cost, 3),
            "stop_loss_price": round(stop_px, 3),
            "entry_date": p.get("entry_date"),
            "price": round(price, 3),
            "chg_pct": q.get("chg_pct", 0.0),
            "low": q.get("low"),
            "high": q.get("high"),
            "mv": round(mv, 2),
            "pnl_rmb": round(pnl_rmb, 2),
            "pnl_pct": round(pnl_pct, 2),
            "dist_to_stop_pct": round(dist_stop_pct, 2),
            "amount_yi": q.get("amount_yi"),
            "proj_amount_yi": q.get("proj_amount_yi"),
            "avg_amt_20d_yi": q.get("avg_amt_20d_yi"),
            "rt_vol_ratio": q.get("rt_vol_ratio"),
            "vol_tag": q.get("vol_tag", "未知"),
            "quote_timestamp": q.get("quote_timestamp", ""),
            "cross_verified": q.get("cross_verified", "false"),
            "anomaly_level": anom_info.get("anomaly_level", "SAFE"),
            "anomaly_label": anom_info.get("anomaly_label", ""),
            "min_room_pct": anom_info.get("min_room_pct"),
            "ma250_tag": anom_info.get("ma250_tag", ""),
            "ma250_warn": anom_info.get("ma250_warn", False),
        })

    total_equity = total_mv + cash
    for h in enriched_holdings:
        h["weight_pct"] = round(h["mv"] / total_equity * 100.0, 1) if total_equity > 0 else 0.0
    enriched_holdings.sort(key=lambda x: x["weight_pct"], reverse=True)

    holding_syms = {h["symbol"] for h in enriched_holdings}
    watchlist_quotes = [q for q in intraday.get("quotes", []) if q["symbol"] not in holding_syms]

    max_h = enriched_holdings[0] if enriched_holdings else None
    total_pnl_rmb = total_mv - total_cost
    total_pnl_pct = (total_pnl_rmb / total_cost * 100.0) if total_cost > 0 else 0.0
    init_cap = float(summary.get("initial_capital") or total_equity or 1.0)
    net_acct_pnl = total_equity - init_cap
    net_acct_pct = (total_equity / init_cap - 1.0) * 100.0 if init_cap > 0 else 0.0
    high_risk_count = sum(1 for h in enriched_holdings if h["dist_to_stop_pct"] <= 3.5)

    return _clean_json({
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "is_trading_hours": intraday.get("is_trading_hours", False),
        "live_trading_enabled": LIVE_TRADING_ENABLED,
        "calendar_tip": get_settlement_calendar_tip(),
        "market_turnover": intraday.get("market_turnover", {"status": "unavailable"}),
        "regime": _load_local_regime(),
        "margin": _load_latest_margin(),
        "account": {
            "initial_capital": round(init_cap, 2),
            "cash": round(cash, 2),
            "total_mv": round(total_mv, 2),
            "total_equity": round(total_equity, 2),
            "cash_pct": round(cash / total_equity * 100.0, 2) if total_equity > 0 else 0.0,
            "exposure_pct": round(total_mv / total_equity * 100.0, 2) if total_equity > 0 else 0.0,
            "total_pnl_rmb": round(total_pnl_rmb, 2),
            "total_pnl_pct": round(total_pnl_pct, 2),
            "realized_pnl_total": round(float(summary.get("realized_pnl_total", 0.0)), 2),
            "realized_pnl_today": round(float(summary.get("realized_pnl_today", 0.0)), 2),
            "net_account_pnl": round(net_acct_pnl, 2),
            "net_account_pct": round(net_acct_pct, 2),
            "closed_trades": int(summary.get("closed_trades", 0)),
            "max_single_weight_pct": max_h["weight_pct"] if max_h else 0.0,
            "max_single_symbol": f"{max_h['symbol']} {max_h['name']}" if max_h else "—",
            "high_risk_count": high_risk_count,
            "holdings_count": len(enriched_holdings),
        },
        "holdings": enriched_holdings,
        "watchlist_quotes": watchlist_quotes,
        "alerts": intraday.get("alerts", []),
        "recent_alerts": _load_recent_alerts(12),
    })


def build_strategies_payload() -> dict:
    status_data: dict = {"strategies": {}}
    if STRATEGY_STATUS_PATH.exists():
        status_data = json.loads(STRATEGY_STATUS_PATH.read_text(encoding="utf-8"))

    reports: list[dict] = []
    if REPORT_DIR.exists():
        items = [p for p in REPORT_DIR.iterdir() if p.is_file() and p.suffix.lower() in (".html", ".md")]
        items.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for p in items[:30]:
            st = p.stat()
            reports.append({
                "name": p.name,
                "kind": p.suffix.lower().lstrip("."),
                "size_kb": round(st.st_size / 1024.0, 1),
                "modified_at": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
            })

    return _clean_json({
        "generated_at": status_data.get("generated_at"),
        "basket_size": status_data.get("basket_size"),
        "caveats": status_data.get("caveats", []),
        "strategies": status_data.get("strategies", {}),
        "reports": reports,
    })


def build_quick_analyze_payload(symbol: str, asset_type: AssetType) -> dict:
    symbol = symbol.strip()
    if not symbol.isdigit() or len(symbol) != 6:
        raise ValueError("请输入 6 位数字代码")
    if asset_type not in ("stock", "etf", "index"):
        asset_type = "etf" if symbol.startswith(("5", "15", "16")) else "stock"

    adj = actual_adjust(asset_type, "qfq")
    pq = PARQUET_DIR / f"{symbol}_{asset_type}_{adj}.parquet"
    meta_path = PARQUET_DIR / f"{symbol}_{asset_type}_{adj}.json"
    df = None
    prov_info: dict = {}
    if pq.exists():
        try:
            df = pd.read_parquet(pq)
            if meta_path.exists():
                prov_info = json.loads(meta_path.read_text(encoding="utf-8")).get("provenance", {})
        except Exception:  # noqa: BLE001
            df = None

    if df is None or len(df) < 30:
        end = datetime.now().strftime("%Y-%m-%d")
        start = (datetime.now() - timedelta(days=365 * 2)).strftime("%Y-%m-%d")
        df, prov = load_and_verify_daily(symbol, asset_type, start, end, verify=False)
        prov_info = prov.to_dict()

    d = compute_indicators(df)
    p60 = PARQUET_DIR / f"{symbol}_{asset_type}_60m.parquet"
    h60 = None
    if p60.exists():
        try:
            h60 = pd.read_parquet(p60)
        except Exception:  # noqa: BLE001
            h60 = None
    if h60 is None and asset_type in ("stock", "etf"):
        try:
            h60, _ = fetch_60m_bars(symbol, asset_type, days=60)
        except Exception:  # noqa: BLE001
            h60 = None
    waves = multi_timeframe_structure(d, asset_type=asset_type, hourly=h60)
    candles = summarize_candles(d)

    quotes = fetch_intraday_quotes([(symbol, asset_type)])
    live_q = quotes[0].to_dict() if quotes else None

    val_path = PARQUET_DIR / f"{symbol}_valuation.json"
    valuation = json.loads(val_path.read_text(encoding="utf-8")) if val_path.exists() else None

    ul_path = PARQUET_DIR / f"{symbol}_unlock.json"
    unlock = json.loads(ul_path.read_text(encoding="utf-8")) if ul_path.exists() else None

    tail = d.tail(60).copy()
    bars = []
    prev_close = None
    for _, row in tail.iterrows():
        c = float(row["close"])
        chg = ((c / prev_close - 1.0) * 100.0) if (prev_close and prev_close > 0) else 0.0
        prev_close = c
        bars.append({
            "date": str(row["date"]),
            "open": round(float(row["open"]), 3),
            "high": round(float(row["high"]), 3),
            "low": round(float(row["low"]), 3),
            "close": round(c, 3),
            "volume": round(float(row["volume"]), 0),
            "amount_yi": round(float(row.get("amount", 0.0)) / 1e8, 2),
            "chg_pct": round(chg, 2),
            "ma5": row.get("ma5"),
            "ma20": row.get("ma20"),
            "ma60": row.get("ma60"),
            "ma250": row.get("ma250"),
        })

    last = d.iloc[-1]
    name = (live_q or {}).get("name") or symbol
    matching_reports = [
        p.name for p in sorted(REPORT_DIR.glob(f"{symbol}_*.md"), reverse=True)
    ] if REPORT_DIR.exists() else []
    anomaly_radar = compute_anomaly_radar(d, symbol, asset_type=asset_type)
    t_clock = fetch_intraday_t_clock(symbol, asset_type=asset_type) if asset_type in ("stock", "etf") else {"status": "unavailable"}

    return _clean_json({
        "symbol": symbol,
        "name": name,
        "asset_type": asset_type,
        "provenance": prov_info,
        "quote": live_q,
        "snapshot": {
            "close": round(float(last["close"]), 3),
            "ma5": round(float(last["ma5"]), 3) if pd.notna(last["ma5"]) else None,
            "ma10": round(float(last["ma10"]), 3) if pd.notna(last["ma10"]) else None,
            "ma20": round(float(last["ma20"]), 3) if pd.notna(last["ma20"]) else None,
            "ma60": round(float(last["ma60"]), 3) if pd.notna(last["ma60"]) else None,
            "ma120": round(float(last["ma120"]), 3) if pd.notna(last["ma120"]) else None,
            "ma250": round(float(last["ma250"]), 3) if pd.notna(last.get("ma250")) else None,
            "rsi14": round(float(last["rsi14"]), 1) if pd.notna(last["rsi14"]) else None,
            "atr_pct": round(float(last["atr_pct"]), 2) if pd.notna(last["atr_pct"]) else None,
            "vol_ratio": round(float(last["vol_ratio"]), 2) if pd.notna(last["vol_ratio"]) else None,
            "ret_5d": round(float(last["ret_5d"]), 2) if pd.notna(last["ret_5d"]) else None,
            "ret_20d": round(float(last["ret_20d"]), 2) if pd.notna(last["ret_20d"]) else None,
            "ret_60d": round(float(last["ret_60d"]), 2) if pd.notna(last["ret_60d"]) else None,
        },
        "anomaly_radar": anomaly_radar,
        "t_clock": t_clock,
        "waves": waves,
        "candles": candles,
        "valuation": (valuation or {}).get("data") if isinstance(valuation, dict) else None,
        "unlock": unlock,
        "bars": bars,
        "reports": matching_reports,
    })


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return  # Keep terminal clean

    def _send_json(self, payload: Any, status: int = 200) -> None:
        raw = json.dumps(_clean_json(payload), ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, html_bytes: bytes, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(html_bytes)))
        self.end_headers()
        self.wfile.write(html_bytes)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        force = qs.get("force", ["0"])[0] == "1"

        try:
            if path in ("/", "/index.html"):
                self._send_html(INDEX_HTML_PATH.read_bytes())
                return

            if path == "/api/overview":
                data = _cached_call("overview", 8.0, build_overview_payload, force=force)
                self._send_json(data)
                return

            if path == "/api/rotation":
                data = _cached_call("rotation", 300.0, lambda: get_current_rotation_picks(top_k=2), force=force)
                self._send_json(data)
                return

            if path == "/api/v2-screen":
                scope = qs.get("scope", ["main_only"])[0]
                if scope not in ("main_only", "all_a"):
                    scope = "main_only"
                data = _cached_call(
                    f"v2screen:{scope}",
                    180.0,
                    lambda: run_v2_mainboard_screen(board_scope=scope, top_n=20),  # type: ignore[arg-type]
                    force=force,
                )
                self._send_json(data)
                return

            if path == "/api/strategies":
                data = _cached_call("strategies", 15.0, build_strategies_payload, force=force)
                self._send_json(data)
                return

            if path == "/api/quick-analyze":
                sym = qs.get("symbol", ["588000"])[0]
                atype = qs.get("type", ["etf"])[0]
                cache_key = f"qa:{sym}:{atype}"
                data = _cached_call(cache_key, 20.0, lambda: build_quick_analyze_payload(sym, atype), force=force)  # type: ignore[arg-type]
                self._send_json(data)
                return

            if path == "/api/report":
                name = qs.get("name", [""])[0]
                if not name or Path(name).name != name or Path(name).suffix.lower() not in (".md", ".html"):
                    self._send_json({"error": "Invalid report name"}, status=400)
                    return
                target = REPORT_DIR / name
                if not target.exists() or not target.is_file():
                    self._send_json({"error": "Report not found"}, status=404)
                    return
                if target.suffix.lower() == ".html":
                    self._send_html(target.read_bytes())
                else:
                    self._send_json({"name": name, "content": target.read_text(encoding="utf-8")})
                return

            self._send_json({"error": f"Unknown route: {path}"}, status=404)
        except Exception as exc:  # noqa: BLE001
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=500)


def _watchdog_worker(stop_event: threading.Event, interval_sec: int = 10) -> None:
    """Background intraday watchdog firing Windows balloon alerts during A-share trading hours."""
    while not stop_event.is_set():
        try:
            if is_a_share_trading_now():
                res = evaluate_intraday(load_active_watchlist(), notify=True, dedup_today=True)
                for a in res.get("alerts", []):
                    if a.get("is_new"):
                        print(
                            f"  !! [{a['severity']}] {a['symbol']}({a['name']}) {a['alert_type']}: {a['message']}",
                            flush=True,
                        )
        except Exception as exc:  # noqa: BLE001
            print(f"[哨兵异常] {type(exc).__name__}: {exc}", flush=True)
        stop_event.wait(max(3, interval_sec))


def run_dashboard(
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = False,
    enable_watchdog: bool = True,
    watch_interval: int = 10,
) -> None:
    url = f"http://{host}:{port}"
    try:
        server = ThreadingHTTPServer((host, port), DashboardHandler)
    except OSError:
        print(f"A-Share Quant Terminal 已在运行中: {url}（直接复用现有实例）", flush=True)
        if open_browser:
            webbrowser.open(url)
        return

    stop_event = threading.Event()
    watchdog_txt = f"已开启({watch_interval}s)" if enable_watchdog else "未开启"
    if enable_watchdog:
        t = threading.Thread(target=_watchdog_worker, args=(stop_event, watch_interval), daemon=True)
        t.start()

    print(
        f"=== A-Share Quant Terminal 已启动: {url} | 盘中弹窗哨兵={watchdog_txt} | 仅研究与监控(LIVE_TRADING=False) ===",
        flush=True,
    )
    print("最小化此窗口即可后台持续盯盘，按 Ctrl+C 或关闭窗口停止服务。", flush=True)
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n看板与盘中哨兵服务已停止。", flush=True)
    finally:
        stop_event.set()
        server.server_close()
