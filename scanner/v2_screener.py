"""V2 Main-Board Second-Wave Good-Chart Screener (二波缩量踩线 + 年线MA250压顶排雷 + 板块老大锚点).

Built from real A-share live trading constraints:
  - Default universe locked to Shanghai/Shenzhen Main Board (`600/601/603/605` + `000/001/002/003`), non-ST, non-suspended.
  - Liquidity & activity: 5-day avg turnover >= 3.0 亿 RMB, float mcap 25-700 亿, 15-day peak turnover >= 10%.
  - Momentum gene: 1 to 5 limit-ups in the past 20 trading days (excludes >= 6-board fading monsters).
  - Structure & MA250 filter: Close >= MA60, rising MA20, real pullback (-19% to -3.5%) from 15-day high,
    touching rising MA10/MA20 within ~3%, with explicit MA250 (annual line) overhead warning & 30-day anomaly headroom.
  - Automatic Sector Leader Anchor: binds today's highest consecutive-board leader (09:25 call-auction anchor) per industry.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import time
from typing import Literal
import urllib.parse
import urllib.request

from backtest.validate import load_strategy_status
from config.settings import SCAN_DIR

BoardScope = Literal["main_only", "all_a"]


def is_main_board_stock(prefixed_code: str) -> bool:
    """True for Shanghai (600/601/603/605) and Shenzhen (000/001/002/003) Main Board equities."""
    if len(prefixed_code) != 8:
        return False
    mkt, digits = prefixed_code[:2], prefixed_code[2:]
    if mkt == "sh":
        return digits.startswith(("600", "601", "603", "605"))
    if mkt == "sz":
        return digits.startswith(("000", "001", "002", "003"))
    return False


def evaluate_v2_candidate(
    code: str,
    name: str,
    chg_today: float,
    amt_today_yi: float,
    hsl_today: float,
    fmcap_yi: float,
    pe_ttm: float | None,
    bars: list[list],
) -> dict | None:
    """Pure candidate evaluator on daily qfq bars `[date, open, close, high, low, vol, div, hsl, amt_wan]`."""
    if len(bars) < 65:
        return None
    closes = [float(b[2]) for b in bars]
    highs = [float(b[3]) for b in bars]
    hsls = [float(b[7]) if len(b) > 7 and b[7] != "" else 0.0 for b in bars]
    amts = [float(b[8]) / 1e4 if len(b) > 8 and b[8] != "" else 0.0 for b in bars]
    dates = [str(b[0]) for b in bars]

    digits = code[2:]
    is_20cm = digits.startswith(("300", "301", "688", "689"))
    lu_thresh = 19.5 if is_20cm else 9.7

    lu20 = 0
    last_lu = ""
    for i in range(max(1, len(closes) - 20), len(closes)):
        if (closes[i] / closes[i - 1] - 1.0) * 100.0 >= lu_thresh:
            lu20 += 1
            last_lu = dates[i]
    if lu20 < 1 or lu20 >= 6:
        return None

    max_hsl15 = max(hsls[-15:]) if hsls[-15:] else hsl_today
    if max_hsl15 < 10.0:
        return None

    avg_amt5 = sum(amts[-5:]) / 5.0 if sum(amts[-5:]) > 0 else amt_today_yi
    if avg_amt5 < 3.0:
        return None

    c = closes[-1]
    ma5 = sum(closes[-5:]) / 5.0
    ma10 = sum(closes[-10:]) / 10.0
    ma20 = sum(closes[-20:]) / 20.0
    ma20_prev = sum(closes[-25:-5]) / 20.0
    ma60 = sum(closes[-60:]) / 60.0
    ma120 = sum(closes[-120:]) / 120.0 if len(closes) >= 120 else ma60
    ma250 = sum(closes[-250:]) / 250.0 if len(closes) >= 250 else ma120

    if not (c >= ma60 and ma20 >= ma20_prev * 0.997):
        return None

    above_all = (c >= ma120) and (c >= ma250)
    overhead_warn = ""
    if not above_all:
        d250_up = (ma250 / c - 1.0) * 100.0
        d120_up = (ma120 / c - 1.0) * 100.0
        if 0.0 < d250_up <= 9.0:
            overhead_warn = f"⚠年线压顶({ma250:.2f},+{d250_up:.1f}%)"
        elif 0.0 < d120_up <= 8.0:
            overhead_warn = f"⚠半年线压({ma120:.2f},+{d120_up:.1f}%)"

    d10 = (c / ma10 - 1.0) * 100.0
    d20 = (c / ma20 - 1.0) * 100.0
    h15 = max(highs[-15:])
    dd15 = (c / h15 - 1.0) * 100.0
    vol_shrink = (amts[-1] / avg_amt5) if (avg_amt5 > 0 and amts[-1] > 0) else 1.0

    near_ma = (abs(d10) <= 3.0 or abs(d20) <= 3.2) and (c >= ma20 * 0.975)
    if not (near_ma and -19.0 <= dd15 <= -3.5):
        return None

    ret30 = ((c / closes[-31] - 1.0) * 100.0) if len(closes) >= 31 else 0.0
    room30 = round(200.0 - ret30, 1)
    which_ma = "MA10" if abs(d10) <= abs(d20) else "MA20"
    ma_spread = (max(ma5, ma10, ma20) / min(ma5, ma10, ma20) - 1.0) * 100.0

    tier = 1 if above_all else (3 if overhead_warn else 2)
    rank_key = (
        tier,
        min(abs(d10), abs(d20)) + (0.0 if vol_shrink <= 0.85 else 1.1) - min(lu20, 3) * 0.3,
    )
    ma_tag = "★全均线(含年线)之上" if above_all else (overhead_warn or f"站MA60上(年线{ma250:.2f})")

    return {
        "symbol": digits,
        "prefixed": code,
        "name": name,
        "board": "沪深主板" if is_main_board_stock(code) else ("科创板" if digits.startswith("688") else "创业板"),
        "last_date": dates[-1],
        "close": round(c, 2),
        "chg_pct": round(chg_today, 2),
        "which_ma": which_ma,
        "ma10": round(ma10, 2),
        "ma20": round(ma20, 2),
        "ma60": round(ma60, 2),
        "ma250": round(ma250, 2),
        "dist_ma10_pct": round(d10, 2),
        "dist_ma20_pct": round(d20, 2),
        "ma_spread_pct": round(ma_spread, 1),
        "above_all_ma": above_all,
        "overhead_warn": overhead_warn,
        "ma_status_tag": ma_tag,
        "dd_15d_high_pct": round(dd15, 1),
        "vol_shrink_ratio": round(vol_shrink, 2),
        "amt_today_yi": round(amt_today_yi, 2),
        "avg_amt_5d_yi": round(avg_amt5, 2),
        "hsl_today_pct": round(hsl_today, 1),
        "max_hsl_15d_pct": round(max_hsl15, 1),
        "lu_20d_count": lu20,
        "last_lu_date": last_lu,
        "float_mcap_yi": round(fmcap_yi, 1),
        "pe_ttm": round(pe_ttm, 1) if pe_ttm is not None else None,
        "ret_30d_pct": round(ret30, 1),
        "anomaly_room_30d_pct": room30,
        "_rank_key": rank_key,
    }


def _http_json(url: str, params: dict, referer: str, timeout: float = 8.0) -> dict:
    full = f"{url}?{urllib.parse.urlencode(params)}" if params else url
    req = urllib.request.Request(full, headers={"User-Agent": "Mozilla/5.0", "Referer": referer})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _fetch_tencent_snapshot() -> dict[str, dict]:
    url = "https://proxy.finance.qq.com/cgi/cgi-bin/rank/hs/getBoardRankList"
    found: dict[str, dict] = {}
    total, offset = None, 0
    while total is None or offset < total:
        payload = _http_json(
            url,
            {
                "_appver": "11.17.0",
                "board_code": "aStock",
                "sort_type": "price",
                "direct": "down",
                "offset": offset,
                "count": 200,
            },
            referer="https://stockapp.finance.qq.com/",
            timeout=12.0,
        )
        d = payload.get("data") or {}
        total = int(d.get("total") or 0)
        batch = d.get("rank_list") or []
        if not batch:
            break
        for rec in batch:
            found[str(rec["code"])] = rec
        offset += len(batch) if (offset + len(batch)) >= total else 180
    return found


def _fetch_zt_leaders(trade_date_ymd: str) -> tuple[list[dict], dict[str, str]]:
    """Fetch today's consecutive-board sentiment echelon and map `{industry_name: '002212 天融信(4板)'}`."""
    echelon: list[dict] = []
    by_industry: dict[str, str] = {}
    try:
        payload = _http_json(
            "https://push2ex.eastmoney.com/getTopicZTPool",
            {
                "ut": "7eea3edcaed734bea9cbfc24409ed989",
                "dpt": "wz.ztzt",
                "Pageindex": 0,
                "pagesize": 200,
                "sort": "fbt:asc",
                "date": trade_date_ymd.replace("-", ""),
            },
            referer="https://quote.eastmoney.com/",
            timeout=6.0,
        )
        pool = (payload.get("data") or {}).get("pool") or []
        ranked = sorted(pool, key=lambda x: (-int(x.get("lbc", 1)), -float(x.get("fund", 0))))
        for x in ranked[:10]:
            echelon.append({
                "symbol": str(x.get("c", "")),
                "name": str(x.get("n", "")),
                "boards": int(x.get("lbc", 1)),
                "industry": str(x.get("hybk", "")),
                "seal_yi": round(float(x.get("fund", 0)) / 1e8, 2),
                "zhaban": int(x.get("zbc", 0)),
            })
        for x in ranked:
            hy = str(x.get("hybk", "")).strip()
            if hy and hy not in by_industry:
                by_industry[hy] = f"{x.get('c')} {x.get('n')}({x.get('lbc', 1)}板)"
    except Exception:  # noqa: BLE001
        pass
    return echelon, by_industry


def _attach_sector_and_leader(cand: dict, by_industry: dict[str, str]) -> None:
    industry_list: list[str] = []
    concepts: list[str] = []
    skip = ("融资", "沪股通", "深股通", "富时", "标普", "MSCI", "证金", "转融", "央视", "百元", "昨日", "机构重仓", "基金重仓")
    try:
        payload = _http_json(
            "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/stockinfo/plateNew",
            {"code": cand["prefixed"]},
            referer="https://stockapp.finance.qq.com/",
            timeout=4.0,
        )
        d = payload.get("data") or {}
        for p in d.get("plate") or []:
            nm = str(p.get("name") or "").strip()
            if nm:
                industry_list.append(nm)
        for c in d.get("concept") or []:
            nm = str(c.get("name") or "").strip()
            if nm and not any(s in nm for s in skip):
                if c.get("tag") == "走势最相关":
                    concepts.insert(0, nm)
                elif len(concepts) < 4:
                    concepts.append(nm)
    except Exception:  # noqa: BLE001
        pass

    sub_ind = industry_list[-1] if industry_list else ""
    cand["sector"] = (f"{sub_ind} · {concepts[0]}" if (sub_ind and concepts) else (sub_ind or "/".join(concepts[:2]) or "沪深主板"))
    cand["concepts"] = "/".join(concepts[:3])

    leader = ""
    for ind in reversed(industry_list):
        if ind in by_industry:
            leader = by_industry[ind]
            break
    if not leader:
        for h_key, h_val in by_industry.items():
            if any((ind[:2] in h_key or h_key[:2] in ind) for ind in industry_list) or any(c[:2] in h_key for c in concepts):
                leader = h_val
                break
    cand["sector_leader_anchor"] = leader or "盯本板块当日领涨高标/容量中军"


def run_v2_mainboard_screen(board_scope: BoardScope = "main_only", top_n: int = 20) -> dict:
    """Run the V2 active second-wave pullback screener on live full-market A-share data."""
    t0 = time.time()
    snap = _fetch_tencent_snapshot()
    pre: list[tuple] = []
    for code, rec in snap.items():
        if board_scope == "main_only":
            if not is_main_board_stock(code):
                continue
        else:
            if not (code.startswith("sh") or code.startswith("sz")):
                continue
        name = str(rec.get("name") or "").strip()
        if "ST" in name.upper() or "退" in name or rec.get("state") == "S":
            continue
        try:
            chg = float(rec["zdf"])
            amt_yi = float(rec["turnover"]) / 1e4
            hsl = float(rec["hsl"])
            fmcap = float(rec["ltsz"])
            pe = float(rec["pe_ttm"]) if rec.get("pe_ttm") not in (None, "", "-") else None
            chg20 = float(rec["zdf_d20"])
        except Exception:  # noqa: BLE001
            continue
        if amt_yi >= 2.2 and 25.0 <= fmcap <= 700.0 and -5.8 <= chg <= 3.8 and 3.0 <= chg20 <= 80.0:
            pre.append((code, name, chg, amt_yi, hsl, fmcap, pe))

    def _pull_and_eval(item: tuple) -> dict | None:
        code, name, chg, amt_yi, hsl, fmcap, pe = item
        bars = []
        for host in ("https://proxy.finance.qq.com/ifzqgtimg", "https://ifzq.gtimg.cn"):
            try:
                j = _http_json(
                    f"{host}/appstock/app/newfqkline/get",
                    {"param": f"{code},day,,,280,qfq"},
                    referer="https://stockapp.finance.qq.com/",
                    timeout=7.0,
                )
                node = (j.get("data") or {}).get(code) or {}
                bars = node.get("qfqday") or node.get("day") or []
                if bars:
                    break
            except Exception:  # noqa: BLE001
                continue
        if not bars:
            return None
        return evaluate_v2_candidate(code, name, chg, amt_yi, hsl, fmcap, pe, bars)

    matched: list[dict] = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_pull_and_eval, pre):
            if res:
                matched.append(res)

    matched.sort(key=lambda x: x["_rank_key"])
    for m in matched:
        m.pop("_rank_key", None)
    selected = matched[:top_n]

    as_of_date = selected[0]["last_date"] if selected else datetime.now().strftime("%Y-%m-%d")
    echelon, by_industry = _fetch_zt_leaders(as_of_date)
    for m in selected:
        _attach_sector_and_leader(m, by_industry)

    strat_status = load_strategy_status().get("strategies", {}).get("active_pullback_v2", {})
    SCAN_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = SCAN_DIR / f"v2_screen_{board_scope}_{as_of_date.replace('-', '')}.json"
    out = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "as_of_date": as_of_date,
        "board_scope": board_scope,
        "board_scope_label": "纯沪深主板 (60/00 · 匹配账户权限)" if board_scope == "main_only" else "全A股观察 (含科创/创业板)",
        "total_snapshot_count": len(snap),
        "prefiltered_count": len(pre),
        "matched_count": len(matched),
        "above_all_ma_count": sum(1 for m in matched if m["above_all_ma"]),
        "elapsed_sec": round(time.time() - t0, 1),
        "validation_badge": {
            "strategy": "active_pullback_v2",
            "verdict": strat_status.get("verdict", "unproven"),
            "reason": strat_status.get("reason", "尚未运行 11 年篮子验证"),
            "stats": strat_status.get("stats", {}),
        },
        "sentiment_echelon": echelon,
        "candidates": selected,
        "rules_summary": [
            "权限过滤: 默认锁定沪深主板(600/601/603/605/000/001/002/003)，剔除ST/停牌",
            "活跃涨停基因: 5日均成交额≥3亿 · 流通市值25~700亿 · 15日换手峰值≥10% · 近20日涨停1~5次(剔除≥6板退潮老妖)",
            "好图形回踩: Close≥MA60且MA20向上 · 较15日高点缩量回调-3.5%~-19% · 精准踩MA10/MA20(±3%)",
            "大均线与异动排雷: 优先★站稳全均线(含MA250年线)之上，自动标黄头顶9%内年线压顶与30日严重异动余量",
        ],
    }
    try:
        cache_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    return out
