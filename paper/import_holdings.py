"""Import mirror holdings from a local JSON file into the paper tracking ledger & watchlist.

Usage:
  1. Copy `examples/holdings_mirror.example.json` to `storage/holdings_mirror.json` (gitignored).
  2. Fill in your own positions locally and run:
       python -m paper.import_holdings
  3. Or test with fictional demo positions:
       python -m paper.import_holdings --example
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sqlite3

from config.settings import PAPER_DB_PATH, STORAGE_DIR
from data.ths_sync import WATCHLIST_PATH
from paper.ledger import PaperLedger

DEFAULT_MIRROR_PATH = STORAGE_DIR / "holdings_mirror.json"

EXAMPLE_HOLDINGS: list[tuple] = [
    # (symbol, asset_type, profile_name, sector, shares, avg_cost, stop_pct, entry_date, thesis)
    ("510300", "etf", "star50_etf", "宽基核心", 2000, 4.000, 0.08, "2026-01-15", "示例持仓(沪深300ETF)"),
    ("588000", "etf", "star50_etf", "科创成长", 5000, 1.200, 0.08, "2026-01-20", "示例持仓(科创50ETF)"),
]
EXAMPLE_CASH_AVAILABLE = 86000.0


def _load_holdings_payload(file_path: Path | None, use_example: bool) -> tuple[list[tuple], float]:
    if use_example:
        return EXAMPLE_HOLDINGS, EXAMPLE_CASH_AVAILABLE

    target = file_path or DEFAULT_MIRROR_PATH
    if not target.exists():
        raise FileNotFoundError(
            f"未找到持仓配置文件: {target}\n"
            "请先复制 examples/holdings_mirror.example.json 为 storage/holdings_mirror.json 并填入本地持仓，"
            "或使用 --example 导入虚构示例。"
        )

    payload = json.loads(target.read_text(encoding="utf-8"))
    rows = []
    for item in payload.get("holdings", []):
        rows.append((
            str(item["symbol"]),
            str(item["asset_type"]),
            str(item.get("profile_name", "standard_stock")),
            str(item.get("sector", "未分类")),
            int(item["shares"]),
            float(item["avg_cost"]),
            float(item.get("stop_pct", 0.08)),
            str(item.get("entry_date", datetime.now().strftime("%Y-%m-%d"))),
            str(item.get("thesis", "local_import")),
        ))
    cash = float(payload.get("cash_available", 0.0))
    return rows, cash


def import_mirror(file_path: Path | None = None, use_example: bool = False) -> None:
    holdings, cash_available = _load_holdings_payload(file_path, use_example)
    PaperLedger(PAPER_DB_PATH)
    cost_total = sum(h[4] * h[5] for h in holdings)
    base_capital = round(cost_total + cash_available, 2)
    now_iso = datetime.now().isoformat(timespec="seconds")

    with sqlite3.connect(str(PAPER_DB_PATH)) as con:
        con.execute("DELETE FROM positions")
        con.execute("DELETE FROM trade_journal WHERE status = 'OPEN'")
        con.execute(
            "UPDATE account_state SET initial_capital = ?, cash = ?, peak_equity = ?, updated_at = ? WHERE id = 1",
            (base_capital, cash_available, base_capital, now_iso),
        )
        for sym, atype, pname, sector, shares, cost, stop_pct, edate, thesis in holdings:
            stop_px = round(cost * (1.0 - stop_pct), 4)
            con.execute(
                """INSERT INTO positions
                (symbol, asset_type, profile_name, sector, shares, avg_cost, stop_loss_price, entry_date, buy_thesis, buy_fee, target_price)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0.0, NULL)""",
                (sym, atype, pname, sector, shares, cost, stop_px, edate, thesis),
            )
            con.execute(
                """INSERT INTO trade_journal
                (symbol, strategy_name, entry_date, entry_price, shares, market_regime, quant_signals, ai_judgment_notes, status)
                VALUES (?, 'mirror_import', ?, ?, ?, 'unknown', 'manual_import', ?, 'OPEN')""",
                (sym, edate, cost, shares, thesis),
            )

    if WATCHLIST_PATH.exists():
        wl = json.loads(WATCHLIST_PATH.read_text(encoding="utf-8"))
        active = wl.get("active_watchlist", [])
        seen = {x["symbol"] for x in active}
        for sym, atype, *_ in holdings:
            if sym not in seen:
                active.insert(0, {"symbol": sym, "asset_type": atype, "group": "当前持仓"})
                seen.add(sym)
        wl["active_watchlist"] = active
        WATCHLIST_PATH.write_text(json.dumps(wl, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Imported {len(holdings)} holdings into {PAPER_DB_PATH} (cost basis + cash = {base_capital:,.2f} RMB).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Import local holdings mirror JSON into the paper ledger.")
    parser.add_argument("--file", type=Path, default=None, help="Path to holdings JSON (default: storage/holdings_mirror.json)")
    parser.add_argument("--example", action="store_true", help="Import fictional example ETF positions")
    args = parser.parse_args()
    import_mirror(file_path=args.file, use_example=args.example)
