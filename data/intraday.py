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
