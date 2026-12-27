"""Lightweight real-time / intraday snapshot fetcher (Tencent + Sina dual-source cross-check)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, time
import urllib.request

from data.provenance import AssetType, _is_cn_trading_day, exchange_prefix


@dataclass(frozen=True)
class IntradayQuote:
    symbol: str
    name: str
    asset_type: str
    price: float
    prev_close: float
    open: float
    high: float
    low: float
    chg_pct: float
    amount_rmb: float
    quote_timestamp: str
    freshness: str  # "realtime_snapshot" | "closed_snapshot"
    source: str
    cross_verified: str  # "true" | "false" | "failed"
    source_diff_pct: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def is_a_share_trading_now(now: datetime | None = None) -> bool:
    """True during Mainland A-share continuous trading hours (09:30-11:30, 13:00-15:00) on trading days."""
    now = now or datetime.now()
    if not _is_cn_trading_day(now.date()):
        return False
    t = now.time()
    return (time(9, 30) <= t <= time(11, 30)) or (time(13, 0) <= t <= time(15, 0))


_MORNING_U_CURVE: list[tuple[int, float]] = [
    (9 * 60 + 30, 0.03),
    (9 * 60 + 45, 0.15),
    (10 * 60, 0.26),
    (10 * 60 + 30, 0.41),
    (11 * 60, 0.50),
    (11 * 60 + 30, 0.57),
]
_AFTERNOON_U_CURVE: list[tuple[int, float]] = [
    (13 * 60, 0.57),
    (13 * 60 + 30, 0.66),
    (14 * 60, 0.76),
    (14 * 60 + 30, 0.85),
    (14 * 60 + 45, 0.92),
    (15 * 60, 1.00),
]


def _interp_curve(minute_of_day: float, pts: list[tuple[int, float]]) -> float:
    if minute_of_day <= pts[0][0]:
        return pts[0][1]
    if minute_of_day >= pts[-1][0]:
        return pts[-1][1]
    for i in range(1, len(pts)):
        x0, y0 = pts[i - 1]
        x1, y1 = pts[i]
        if minute_of_day <= x1:
            return y0 + (y1 - y0) * ((minute_of_day - x0) / (x1 - x0))
    return pts[-1][1]


def intraday_volume_progress(quote_ts: str | None = None, now: datetime | None = None) -> float:
    """Empirical A-share U-shaped cumulative intraday volume fraction at the given quote timestamp."""
    hh, mm = None, None
    if quote_ts and len(quote_ts) >= 16 and ":" in quote_ts:
        try:
            tpart = quote_ts.split(" ", 1)[-1]
            hh, mm = int(tpart[:2]), int(tpart[3:5])
        except Exception:  # noqa: BLE001
            hh, mm = None, None
    if hh is None or mm is None:
        ref = (now or datetime.now()).time()
        hh, mm = ref.hour, ref.minute

    mins = hh * 60 + mm
    if mins < 9 * 60 + 25 or mins >= 15 * 60:
        return 1.0
    if mins <= 11 * 60 + 30:
        return round(_interp_curve(mins, _MORNING_U_CURVE), 4)
    if mins < 13 * 60:
        return 0.57
    return round(_interp_curve(mins, _AFTERNOON_U_CURVE), 4)


def _fetch_tencent_raw(prefixed_codes: list[str]) -> dict[str, dict]:
    if not prefixed_codes:
        return {}
    url = "https://qt.gtimg.cn/q=" + ",".join(prefixed_codes)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        text = resp.read().decode("gbk", errors="replace")

    out: dict[str, dict] = {}
    for line in text.splitlines():
        if "=" not in line or "~" not in line:
            continue
        payload = line.split("=", 1)[1].strip().strip('";')
        parts = payload.split("~")
        if len(parts) < 38:
            continue
        code = parts[2]
        ts_raw = parts[30]  # YYYYMMDDHHMMSS
        ts_fmt = (
            f"{ts_raw[:4]}-{ts_raw[4:6]}-{ts_raw[6:8]} {ts_raw[8:10]}:{ts_raw[10:12]}:{ts_raw[12:14]}"
            if len(ts_raw) >= 14
            else ts_raw
        )
        out[code] = {
            "name": parts[1],
            "price": float(parts[3] or 0),
            "prev_close": float(parts[4] or 0),
            "open": float(parts[5] or 0),
            "high": float(parts[33] or 0),
            "low": float(parts[34] or 0),
            "chg_pct": float(parts[32] or 0),
            "amount_rmb": float(parts[37] or 0) * 10_000.0,
            "timestamp": ts_fmt,
        }
    return out


def _fetch_sina_raw(prefixed_codes: list[str]) -> dict[str, dict]:
    if not prefixed_codes:
        return {}
    url = "https://hq.sinajs.cn/list=" + ",".join(prefixed_codes)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        text = resp.read().decode("gbk", errors="replace")

    out: dict[str, dict] = {}
    for line in text.splitlines():
        if '="' not in line:
            continue
        left, right = line.split('="', 1)
        code = left.split("_")[-1][2:]  # strip sh/sz
        parts = right.rstrip('";').split(",")
        if len(parts) < 32:
            continue
        price = float(parts[3] or 0)
        prev = float(parts[2] or 0)
        chg = ((price / prev - 1.0) * 100.0) if prev > 0 else 0.0
        out[code] = {
            "name": parts[0],
            "open": float(parts[1] or 0),
            "prev_close": prev,
            "price": price,
            "high": float(parts[4] or 0),
            "low": float(parts[5] or 0),
            "chg_pct": round(chg, 2),
            "amount_rmb": float(parts[9] or 0),
            "timestamp": f"{parts[30]} {parts[31]}",
        }
    return out


def fetch_intraday_quotes(
    items: list[tuple[str, AssetType]],
    tolerance_pct: float = 0.005,
) -> list[IntradayQuote]:
    """Fetch real-time quotes for a list of (symbol, asset_type) and cross-check Tencent vs Sina."""
    if not items:
        return []
    prefixed = [exchange_prefix(sym, atype) + sym for sym, atype in items]
    tc_map, sina_map = {}, {}
    try:
        tc_map = _fetch_tencent_raw(prefixed)
    except Exception:  # noqa: BLE001
        pass
    try:
        sina_map = _fetch_sina_raw(prefixed)
    except Exception:  # noqa: BLE001
        pass

    freshness = "realtime_snapshot" if is_a_share_trading_now() else "closed_snapshot"
    quotes: list[IntradayQuote] = []
    for sym, atype in items:
        tc = tc_map.get(sym)
        sn = sina_map.get(sym)
        if not tc and not sn:
            continue
        pri = tc or sn
        src = "tencent_qt" if tc else "sina_hq"
        verified = "false"
        diff_pct: float | None = None
        if tc and sn and tc["price"] > 0 and sn["price"] > 0:
            src = "tencent_qt+sina_hq"
            diff_pct = round(abs(tc["price"] - sn["price"]) / sn["price"], 6)
            verified = "true" if diff_pct <= tolerance_pct else "failed"

        quotes.append(
            IntradayQuote(
                symbol=sym,
                name=pri["name"],
                asset_type=atype,
                price=pri["price"],
                prev_close=pri["prev_close"],
                open=pri["open"],
                high=pri["high"],
                low=pri["low"],
                chg_pct=pri["chg_pct"],
                amount_rmb=pri["amount_rmb"],
                quote_timestamp=pri["timestamp"],
                freshness=freshness,
                source=src,
                cross_verified=verified,
                source_diff_pct=diff_pct,
            )
        )
    return quotes


def fetch_market_breadth_turnover() -> dict:
    """Fetch real-time SSE + SZSE combined turnover and project full-day volume via U-curve."""
    quotes = fetch_intraday_quotes([("000001", "index"), ("399001", "index")])
    if not quotes:
        return {"status": "unavailable"}
    qmap = {q.symbol: q for q in quotes}
    sh = qmap.get("000001")
    sz = qmap.get("399001")
    sh_amt_yi = round(sh.amount_rmb / 1e8, 1) if sh else 0.0
    sz_amt_yi = round(sz.amount_rmb / 1e8, 1) if sz else 0.0
    total_amt_yi = round(sh_amt_yi + sz_amt_yi, 1)
    ts = max(q.quote_timestamp for q in quotes)
    progress = round(intraday_volume_progress(ts), 3)
    proj_total_yi = round(total_amt_yi / progress, 1) if progress > 0 else total_amt_yi
    proj_trillion = round(proj_total_yi / 10000.0, 2)
    tag = "增量放量" if proj_trillion >= 1.50 else ("地量萎缩" if proj_trillion <= 1.25 else "存量震荡")
    verified = "true" if all(q.cross_verified == "true" for q in quotes) else "false"
    return {
        "status": "ok",
        "sh_close": sh.price if sh else None,
        "sh_chg_pct": sh.chg_pct if sh else None,
        "sz_close": sz.price if sz else None,
        "sz_chg_pct": sz.chg_pct if sz else None,
        "sh_amt_yi": sh_amt_yi,
        "sz_amt_yi": sz_amt_yi,
        "total_amt_yi": total_amt_yi,
        "progress": progress,
        "proj_total_yi": proj_total_yi,
        "proj_trillion": proj_trillion,
        "tag": tag,
        "quote_timestamp": ts,
        "cross_verified": verified,
    }
