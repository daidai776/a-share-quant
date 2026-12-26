"""Read-only Tonghuashun (同花顺) local watchlist & alert syncer.

Reads ONLY local watchlist files (`stockblock.ini`, `SelfStockInfo.json`, `alertlist.txt`).
Never reads credentials, Passport files, or broker account data.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from config.settings import STORAGE_DIR

THS_DEFAULT_ROOT = Path(os.environ.get("THS_ROOT", r"D:\同花顺软件\同花顺"))
WATCHLIST_PATH = STORAGE_DIR / "watchlist.json"

# Tonghuashun market ID -> our asset_type
MARKET_TO_TYPE = {
    "17": "stock",  # SSE stock
    "33": "stock",  # SZSE stock
    "20": "etf",    # SSE ETF
    "36": "etf",    # SZSE ETF / LOF
}


def find_ths_profile_dir(ths_root: Path = THS_DEFAULT_ROOT) -> Path:
    if not ths_root.exists():
        raise FileNotFoundError(f"未找到同花顺目录: {ths_root}")
    profiles = sorted(ths_root.glob("mx_*"))
    for p in profiles:
        if (p / "stockblock.ini").exists():
            return p
    raise FileNotFoundError(f"在 {ths_root} 下未找到包含 stockblock.ini 的用户配置目录")


def parse_stockblock(ini_path: Path) -> dict[str, list[dict]]:
    """Parse named blocks from stockblock.ini into {block_name: [{symbol, asset_type}]}."""
    text = ini_path.read_bytes().decode("gbk", errors="replace")
    section = ""
    name_map: dict[str, str] = {"CAF9": "核心关注(CAF9)"}
    blocks: dict[str, list[dict]] = {}

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            continue
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        if section == "BLOCK_NAME_MAP_TABLE":
            name_map[k] = v
        elif section == "BLOCK_STOCK_CONTEXT":
            # Skip encrypted/recent-history blobs; keep named blocks + CAF9
            if k not in name_map:
                continue
            items: list[dict] = []
            seen: set[str] = set()
            for token in v.split(","):
                if ":" not in token:
                    continue
                mkt, code = token.split(":", 1)
                atype = MARKET_TO_TYPE.get(mkt)
                if atype and len(code) == 6 and code.isdigit() and code not in seen:
                    seen.add(code)
                    items.append({"symbol": code, "asset_type": atype})
            if items:
                blocks[name_map[k]] = items
    return blocks


def parse_self_stock_json(json_path: Path) -> list[dict]:
    if not json_path.exists():
        return []
    raw = json.loads(json_path.read_text(encoding="utf-8", errors="ignore"))
    if not isinstance(raw, list):
        return []
    items: list[dict] = []
    seen: set[str] = set()
    for row in raw:
        mkt = str(row.get("M", ""))
        code = str(row.get("C", ""))
        atype = MARKET_TO_TYPE.get(mkt)
        if atype and len(code) == 6 and code.isdigit() and code not in seen:
            seen.add(code)
            items.append({"symbol": code, "asset_type": atype, "added_date": str(row.get("T", ""))})
    return items


def sync_ths_watchlist(
    ths_root: Path = THS_DEFAULT_ROOT,
    include_groups: tuple[str, ...] = ("核心关注(CAF9)", "指数标的"),
) -> dict:
    """Sync selected Tonghuashun blocks into storage/watchlist.json for daily & intraday monitoring."""
    prof_dir = find_ths_profile_dir(ths_root)
    blocks = parse_stockblock(prof_dir / "stockblock.ini")
    all_self = parse_self_stock_json(prof_dir / "SelfStockInfo.json")

    active: list[dict] = []
    seen: set[str] = set()
    for gname in include_groups:
        for item in blocks.get(gname, []):
            if item["symbol"] not in seen:
                seen.add(item["symbol"])
                active.append({**item, "group": gname})

    # Always include 588000 (STAR 50 ETF) if neither 588000 nor 588090 is present
    if "588000" not in seen and "588090" not in seen:
        active.insert(0, {"symbol": "588000", "asset_type": "etf", "group": "系统默认"})

    payload = {
        "source_dir": str(prof_dir),
        "active_watchlist": active,
        "all_blocks": blocks,
        "self_stock_count": len(all_self),
    }
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    WATCHLIST_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def load_active_watchlist(fallback: list[tuple[str, str]] | None = None) -> list[tuple[str, str]]:
    if WATCHLIST_PATH.exists():
        try:
            data = json.loads(WATCHLIST_PATH.read_text(encoding="utf-8"))
            items = [(x["symbol"], x["asset_type"]) for x in data.get("active_watchlist", [])]
            if items:
                return items
        except Exception:  # noqa: BLE001
            pass
    return fallback or [("588000", "etf"), ("510300", "etf"), ("159915", "etf"), ("603259", "stock"), ("600900", "stock")]
