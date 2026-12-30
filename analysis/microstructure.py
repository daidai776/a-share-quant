"""Intraday 5-minute T-trade timing clock & 10/30-day regulatory severe-anomaly (严重异动) radar."""

from __future__ import annotations

from datetime import datetime
import json
import urllib.parse
import urllib.request

import pandas as pd

from config.settings import PARQUET_DIR
from data.provenance import AssetType, exchange_prefix

PEAK_BUCKETS = [
    ("09:30-10:00", "早盘急冲"),
    ("10:05-10:45", "十点半冲顶"),
    ("10:50-11:30", "午盘前冲高"),
    ("13:00-14:00", "午后开盘冲高"),
    ("14:05-15:00", "尾盘抢筹收高"),
]


def _bucket_for_time(hhmm: str) -> str:
    if hhmm <= "10:00":
        return "09:30-10:00"
    if hhmm <= "10:45":
        return "10:05-10:45"
    if hhmm <= "11:30":
        return "10:50-11:30"
    if hhmm <= "14:00":
        return "13:00-14:00"
    return "14:05-15:00"


def compute_anomaly_radar(
    df: pd.DataFrame,
    symbol: str,
    asset_type: AssetType = "stock",
    bench_df: pd.DataFrame | None = None,
) -> dict:
    """
    Compute SSE/SZSE 10-day (+100%) and 30-day (+200%) severe abnormal fluctuation (严重异动) headroom,
    plus MA250 (annual line) / MA120 overhead resistance warning.
    """
    if df is None or len(df) < 15:
        return {"status": "insufficient_data"}

    closes = df["close"].astype(float).reset_index(drop=True)
    c = float(closes.iloc[-1])
    ret_10d = ((c / float(closes.iloc[-11]) - 1.0) * 100.0) if len(closes) >= 11 else 0.0
    ret_30d = ((c / float(closes.iloc[-31]) - 1.0) * 100.0) if len(closes) >= 31 else ret_10d

    b_10d, b_30d = 0.0, 0.0
    if bench_df is not None and len(bench_df) >= 31:
        bc = bench_df["close"].astype(float).reset_index(drop=True)
        b_10d = (float(bc.iloc[-1]) / float(bc.iloc[-11]) - 1.0) * 100.0
        b_30d = (float(bc.iloc[-1]) / float(bc.iloc[-31]) - 1.0) * 100.0

    dev_10d = ret_10d - b_10d
    dev_30d = ret_30d - b_30d
    room_10d = round(100.0 - dev_10d, 1)
    room_30d = round(200.0 - dev_30d, 1)
    min_room = min(room_10d, room_30d)

    if asset_type != "stock":
        level, label = "SAFE", "ETF/指数无异动限制"
    elif min_room <= 25.0 or ret_30d >= 130.0:
        level, label = "DANGER", f"🚨 异动极值预警(余{min_room:+.1f}%)"
    elif min_room <= 55.0 or ret_30d >= 85.0:
        level, label = "WATCH", f"⚠ 异动关注(余{min_room:+.1f}%)"
    else:
        level, label = "SAFE", "安全无异动压力"

    ma60 = float(closes.tail(60).mean()) if len(closes) >= 60 else None
    ma120 = float(closes.tail(120).mean()) if len(closes) >= 120 else None
    ma250 = float(closes.tail(250).mean()) if len(closes) >= 250 else None

    ma250_tag = "数据不足250日"
    ma250_warn = False
    dist_ma250_pct = None
    if ma250 and ma250 > 0:
        dist_ma250_pct = round((c / ma250 - 1.0) * 100.0, 2)
        overhead_pct = round((ma250 / c - 1.0) * 100.0, 2)
        if c >= ma250 and (ma120 is None or c >= ma120) and (ma60 is None or c >= ma60):
            ma250_tag = "★全均线(含年线)之上"
        elif 0.0 < overhead_pct <= 9.0:
            ma250_tag = f"⚠年线压顶({ma250:.2f}, +{overhead_pct:.1f}%)"
            ma250_warn = True
        elif c >= ma250:
            ma250_tag = f"站上年线({ma250:.2f})"
        else:
            ma250_tag = f"年线下方({ma250:.2f}, +{overhead_pct:.1f}%)"

    return {
        "status": "ok",
        "symbol": symbol,
        "ret_10d_pct": round(ret_10d, 2),
        "ret_30d_pct": round(ret_30d, 2),
        "dev_10d_pct": round(dev_10d, 2),
        "dev_30d_pct": round(dev_30d, 2),
        "room_10d_pct": room_10d,
        "room_30d_pct": room_30d,
        "min_room_pct": round(min_room, 1),
        "anomaly_level": level,
        "anomaly_label": label,
        "ma250": round(ma250, 3) if ma250 else None,
        "dist_ma250_pct": dist_ma250_pct,
        "ma250_tag": ma250_tag,
        "ma250_warn": ma250_warn,
    }


def analyze_5m_t_clock(df_5m: pd.DataFrame) -> dict:
    """Pure statistical analyzer of 5-minute or 15-minute intraday bars for T-trade peak/trough timing."""
    if df_5m is None or df_5m.empty:
        return {"status": "unavailable", "days_analyzed": 0}

    d = df_5m.copy()
    d["date"] = d["dt"].astype(str).str.slice(0, 10)
    d["time"] = d["dt"].astype(str).str.slice(11, 16)
    for col in ("open", "high", "low", "close"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=["open", "high", "low", "close"])

    peak_counts = {k: 0 for k, _ in PEAK_BUCKETS}
    trough_counts = {k: 0 for k, _ in PEAK_BUCKETS}
    day_records: list[dict] = []

    for dt_str, g in d.groupby("date"):
        if len(g) < 6:
            continue
        g = g.sort_values("time").reset_index(drop=True)
        idx_hi = int(g["high"].idxmax())
        idx_lo = int(g["low"].idxmin())
        hi_px = float(g.loc[idx_hi, "high"])
        hi_tm = str(g.loc[idx_hi, "time"])
        lo_px = float(g.loc[idx_lo, "low"])
        lo_tm = str(g.loc[idx_lo, "time"])
        close_px = float(g.iloc[-1]["close"])

        after = g.loc[idx_hi:]
        idx_post_lo = int(after["low"].idxmin())
        post_lo_px = float(after.loc[idx_post_lo, "low"])
        post_lo_tm = str(after.loc[idx_post_lo, "time"])
        pullback_pct = (post_lo_px / hi_px - 1.0) * 100.0 if hi_px > 0 else 0.0

        pb = _bucket_for_time(hi_tm)
        tb = _bucket_for_time(post_lo_tm if idx_post_lo > idx_hi else lo_tm)
        peak_counts[pb] += 1
        trough_counts[tb] += 1

        day_records.append({
            "date": str(dt_str),
            "peak_price": round(hi_px, 3),
            "peak_time": hi_tm,
            "post_trough_price": round(post_lo_px, 3),
            "post_trough_time": post_lo_tm,
            "pullback_pct": round(pullback_pct, 2),
            "day_low_price": round(lo_px, 3),
            "day_low_time": lo_tm,
            "close": round(close_px, 3),
        })

    n_days = len(day_records)
    if n_days == 0:
        return {"status": "unavailable", "days_analyzed": 0}

    morning_peaks = peak_counts["09:30-10:00"] + peak_counts["10:05-10:45"] + peak_counts["10:50-11:30"]
    early_peaks = peak_counts["09:30-10:00"] + peak_counts["10:05-10:45"]
    morning_share = round(morning_peaks / n_days * 100.0, 1)
    early_share = round(early_peaks / n_days * 100.0, 1)
    avg_pb = round(sum(r["pullback_pct"] for r in day_records) / n_days, 2)

    top_peak_k = max(peak_counts, key=lambda k: peak_counts[k])
    top_trough_k = max(trough_counts, key=lambda k: trough_counts[k])

    buckets_out = [
        {
            "window": k,
            "label": lbl,
            "peak_days": peak_counts[k],
            "peak_pct": round(peak_counts[k] / n_days * 100.0, 1),
            "trough_days": trough_counts[k],
        }
        for k, lbl in PEAK_BUCKETS
    ]

    if early_share >= 55.0:
        guidance = (
            f"近{n_days}日有 {early_share}% 在早盘 10:45 前见全天最高点(高频 {top_peak_k})，见顶后平均回落 {avg_pb}%；"
            f"高抛锁定早盘急冲段，10:20前严禁追高，低吸优先看 {top_trough_k} 波谷。"
        )
    elif morning_share >= 65.0:
        guidance = (
            f"近{n_days}日有 {morning_share}% 在上午见顶(高频 {top_peak_k})，见顶后平均回落 {avg_pb}%；"
            f"做T宜上午冲高卖、下午 {top_trough_k} 回踩接。"
        )
    else:
        guidance = (
            f"近{n_days}日见顶分布较均衡(高频 {top_peak_k}，上午占比 {morning_share}%)，日内平均回撤 {avg_pb}%；"
            f"建议结合分时均价黄线右侧跟随。"
        )

    return {
        "status": "ok",
        "days_analyzed": n_days,
        "morning_peak_share_pct": morning_share,
        "early_1045_peak_share_pct": early_share,
        "avg_intraday_pullback_pct": avg_pb,
        "top_peak_window": top_peak_k,
        "top_trough_window": top_trough_k,
        "buckets": buckets_out,
        "recent_days": day_records[-6:],
        "t_guidance": guidance,
    }


def fetch_intraday_t_clock(symbol: str, asset_type: AssetType = "stock", bars_count: int = 768) -> dict:
    """Fetch recent 5m (Sina) or 15m (Tencent fallback) bars and compute the intraday T-trade clock."""
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    cache = PARQUET_DIR / f"{symbol}_{asset_type}_tclock.json"
    if cache.exists():
        try:
            c = json.loads(cache.read_text(encoding="utf-8"))
            if c.get("fetched_date") == today and c.get("data", {}).get("status") == "ok":
                return c["data"]
        except Exception:  # noqa: BLE001
            pass

    pref = exchange_prefix(symbol, asset_type) + symbol
    rows: list[dict] = []

    # Primary: Sina 5-minute K-lines (~16 trading days at 768 bars)
    try:
        qs = urllib.parse.urlencode({"symbol": pref, "scale": "5", "ma": "no", "datalen": str(bars_count)})
        url = f"https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData?{qs}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        if isinstance(payload, list):
            for b in payload:
                rows.append({
                    "dt": str(b["day"]),
                    "open": float(b["open"]),
                    "high": float(b["high"]),
                    "low": float(b["low"]),
                    "close": float(b["close"]),
                })
    except Exception:  # noqa: BLE001
        rows = []

    # Fallback: Tencent 15-minute K-lines (~20 trading days at 320 bars)
    if not rows:
        for host in ("https://proxy.finance.qq.com/ifzqgtimg", "https://ifzq.gtimg.cn"):
            try:
                qs = urllib.parse.urlencode({"param": f"{pref},m15,,320"})
                req = urllib.request.Request(
                    f"{host}/appstock/app/kline/mkline?{qs}",
                    headers={"User-Agent": "Mozilla/5.0", "Referer": "https://stockapp.finance.qq.com/"},
                )
                with urllib.request.urlopen(req, timeout=8) as resp:
                    j = json.loads(resp.read().decode("utf-8", errors="replace"))
                mbars = j.get("data", {}).get(pref, {}).get("m15", [])
                for b in mbars:
                    s = str(b[0])
                    dt = f"{s[:4]}-{s[4:6]}-{s[6:8]} {s[8:10]}:{s[10:12]}:00"
                    rows.append({
                        "dt": dt,
                        "open": float(b[1]),
                        "close": float(b[2]),
                        "high": float(b[3]),
                        "low": float(b[4]),
                    })
                if rows:
                    break
            except Exception:  # noqa: BLE001
                continue

    if not rows:
        return {"status": "unavailable", "days_analyzed": 0}

    data = analyze_5m_t_clock(pd.DataFrame(rows))
    if data.get("status") == "ok":
        cache.write_text(json.dumps({"fetched_date": today, "data": data}, ensure_ascii=False), encoding="utf-8")
    return data
