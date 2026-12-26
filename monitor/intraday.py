"""Intraday watchdog & alert engine for open paper positions + core watchlist."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
import subprocess
import time

from analysis.indicators import compute_indicators
from config.settings import PARQUET_DIR, STORAGE_DIR, profile_for_symbol, PROFILES
from data.intraday import IntradayQuote, fetch_intraday_quotes, is_a_share_trading_now
from data.provenance import AssetType, actual_adjust, load_and_verify_daily
from paper.ledger import PaperLedger
import pandas as pd

ALERTS_DIR = STORAGE_DIR / "alerts"
ALERTS_LOG = ALERTS_DIR / "intraday_alerts.jsonl"
_BASELINE_CACHE: dict[str, dict] = {}


def send_windows_notification(title: str, message: str) -> None:
    """Trigger a non-blocking Windows balloon notification + terminal bell (best-effort)."""
    print("\a", end="", flush=True)
    ps_script = (
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$n = New-Object System.Windows.Forms.NotifyIcon; "
        "$n.Icon = [System.Drawing.SystemIcons]::Information; "
        "$n.Visible = $true; "
        f"$n.ShowBalloonTip(5000, '{title.replace(chr(39), '')}', '{message.replace(chr(39), '')}', [System.Windows.Forms.ToolTipIcon]::Warning); "
        "Start-Sleep -Seconds 2; $n.Dispose()"
    )
    try:
        subprocess.Popen(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:  # noqa: BLE001
        pass


def _load_seen_today() -> set[str]:
    if not ALERTS_LOG.exists():
        return set()
    today = datetime.now().strftime("%Y-%m-%d")
    seen: set[str] = set()
    for line in ALERTS_LOG.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
            if row.get("date") == today:
                seen.add(f"{row['symbol']}:{row['alert_type']}")
        except Exception:  # noqa: BLE001
            continue
    return seen


def _append_alerts(alerts: list[dict]) -> None:
    if not alerts:
        return
    ALERTS_DIR.mkdir(parents=True, exist_ok=True)
    with ALERTS_LOG.open("a", encoding="utf-8") as f:
        for a in alerts:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")


def _baseline_levels(symbol: str, asset_type: AssetType) -> dict:
    key = f"{symbol}:{asset_type}"
    if key in _BASELINE_CACHE:
        return _BASELINE_CACHE[key]
    adj = actual_adjust(asset_type, "qfq")
    pq = PARQUET_DIR / f"{symbol}_{asset_type}_{adj}.parquet"
    df = None
    if pq.exists():
        try:
            df = pd.read_parquet(pq).tail(120).reset_index(drop=True)
        except Exception:  # noqa: BLE001
            df = None
    if df is None or len(df) < 25:
        if symbol.startswith("16"):  # LOF funds are not in Sina ETF daily history endpoint
            _BASELINE_CACHE[key] = {}
            return {}
        end = datetime.now().strftime("%Y-%m-%d")
        start = (datetime.now() - timedelta(days=120)).strftime("%Y-%m-%d")
        try:
            df, _ = load_and_verify_daily(symbol, asset_type, start, end, verify=False)
        except Exception:  # noqa: BLE001
            _BASELINE_CACHE[key] = {}
            return {}
    if df is None or len(df) < 20:
        _BASELINE_CACHE[key] = {}
        return {}
    d = compute_indicators(df)
    last = d.iloc[-1]
    res = {
        "ma20": round(float(last["ma20"]), 4),
        "high_20d": round(float(last["high_20d"]), 4),
        "low_20d": round(float(last["low_20d"]), 4),
    }
    _BASELINE_CACHE[key] = res
    return res


def evaluate_intraday(
    watchlist: list[tuple[str, AssetType]],
    notify: bool = True,
    dedup_today: bool = True,
) -> dict:
    """Run one intraday snapshot check across open paper positions + watchlist and emit alerts."""
    led = PaperLedger()
    summary = led.get_summary()
    pos_map = {p["symbol"]: p for p in summary["open_positions"]}

    combined: dict[str, AssetType] = {p["symbol"]: p["asset_type"] for p in summary["open_positions"]}
    for sym, atype in watchlist:
        combined.setdefault(sym, atype)

    quotes: list[IntradayQuote] = fetch_intraday_quotes(list(combined.items()))
    seen = _load_seen_today() if dedup_today else set()
    today = datetime.now().strftime("%Y-%m-%d")
    alerts: list[dict] = []

    def emit(sym: str, name: str, atype_str: str, level: str, msg: str, price: float, ts: str) -> None:
        key = f"{sym}:{atype_str}"
        is_new = key not in seen
        alerts.append({
            "date": today,
            "timestamp": ts,
            "symbol": sym,
            "name": name,
            "alert_type": atype_str,
            "severity": level,
            "price": price,
            "message": msg,
            "is_new": is_new,
        })

    for q in quotes:
        if q.cross_verified == "failed":
            emit(q.symbol, q.name, "DATA_DIVERGENCE", "WARNING", f"腾讯与新浪盘中报价偏差 {q.source_diff_pct:.3%}", q.price, q.quote_timestamp)

        # 1. Open position stop-loss / near-stop / target alerts
        if q.symbol in pos_map:
            pos = pos_map[q.symbol]
            stop = float(pos["stop_loss_price"])
            target = pos.get("target_price")
            if q.price <= stop:
                emit(q.symbol, q.name, "STOP_HIT", "CRITICAL", f"现价 {q.price:.3f} 跌破硬止损位 {stop:.3f}，需人工执行风控退出!", q.price, q.quote_timestamp)
            elif q.price <= stop * 1.015:
                emit(q.symbol, q.name, "NEAR_STOP", "WARNING", f"现价 {q.price:.3f} 逼近硬止损位 {stop:.3f} (距止损 <1.5%)", q.price, q.quote_timestamp)
            if target and q.price >= float(target):
                emit(q.symbol, q.name, "TARGET_HIT", "INFO", f"现价 {q.price:.3f} 触及目标位 {float(target):.3f}，可按计划分批止盈", q.price, q.quote_timestamp)

        # 2. Watchlist breakout / breakdown / intraday spike alerts
        lv = _baseline_levels(q.symbol, q.asset_type)  # type: ignore[arg-type]
        if lv:
            if q.price > lv["high_20d"]:
                emit(q.symbol, q.name, "BREAKOUT_20D", "INFO", f"盘中突破20日高点 {lv['high_20d']:.3f} (现价 {q.price:.3f})", q.price, q.quote_timestamp)
            elif q.price < lv["low_20d"]:
                emit(q.symbol, q.name, "BREAKDOWN_20D", "WARNING", f"盘中跌破20日低点 {lv['low_20d']:.3f} (现价 {q.price:.3f})", q.price, q.quote_timestamp)

        prof = PROFILES[profile_for_symbol(q.symbol, q.asset_type)]
        spike_thr = 6.0 if prof.limit_pct >= 0.19 else 4.0
        if abs(q.chg_pct) >= spike_thr:
            direction = "急涨" if q.chg_pct > 0 else "急跌"
            emit(q.symbol, q.name, "INTRADAY_SPIKE", "WARNING", f"盘中{direction} {q.chg_pct:+.2f}% (现价 {q.price:.3f})", q.price, q.quote_timestamp)

    new_alerts = [a for a in alerts if a["is_new"]]
    _append_alerts(new_alerts)
    if notify and new_alerts:
        top_msg = "; ".join(f"{a['symbol']} {a['alert_type']}: {a['message']}" for a in new_alerts[:2])
        send_windows_notification("A股盘中量化预警", top_msg)

    return {
        "checked_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "is_trading_hours": is_a_share_trading_now(),
        "quotes": [q.to_dict() for q in quotes],
        "alerts": alerts,
        "new_alerts_count": len(new_alerts),
    }


def watch_loop(
    watchlist: list[tuple[str, AssetType]],
    interval_sec: int = 30,
    force: bool = False,
    max_ticks: int | None = None,
) -> None:
    """Continuous intraday monitoring loop (zero LLM token cost; triggers desktop alert on hit)."""
    ticks = 0
    print(f"=== 启动盘中实时盯盘哨兵 (轮询间隔 {interval_sec}s | 仅预警, 不接下单) ===", flush=True)
    while True:
        if not force and not is_a_share_trading_now():
            print(f"[{datetime.now().strftime('%H:%M:%S')}] 当前非A股连续交易时段，静默等待...", flush=True)
        else:
            res = evaluate_intraday(watchlist, notify=True, dedup_today=True)
            print(f"[{res['checked_at']}] 监控 {len(res['quotes'])} 只标的 | 本轮预警 {len(res['alerts'])} 条 (新增 {res['new_alerts_count']})", flush=True)
            for a in res["alerts"]:
                print(f"  !! [{a['severity']}] {a['symbol']}({a['name']}) {a['alert_type']}: {a['message']}", flush=True)
        ticks += 1
        if max_ticks is not None and ticks >= max_ticks:
            break
        time.sleep(interval_sec)
