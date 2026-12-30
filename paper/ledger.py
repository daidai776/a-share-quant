"""SQLite paper-trading ledger: positions, risk-gated entries, daily NAV / drawdown, stop monitoring, journal."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from config.settings import DEFAULT_INITIAL_CAPITAL, PROFILES, FeeConfig, LIVE_TRADING_ENABLED, PAPER_DB_PATH
from risk.gate import RiskViolation, evaluate_entry

ErrorCategory = Literal["NONE", "DATA", "STRATEGY", "EXECUTION", "RISK"]


def _buy_fee(notional: float, fee: FeeConfig) -> float:
    return max(notional * fee.commission_rate, fee.min_commission) + notional * fee.transfer_fee_rate


def _sell_fee(notional: float, fee: FeeConfig, stamp_exempt: bool) -> float:
    stamp = 0.0 if stamp_exempt else notional * fee.stamp_duty_rate
    return max(notional * fee.commission_rate, fee.min_commission) + notional * fee.transfer_fee_rate + stamp


class PaperLedger:
    def __init__(self, db_path: Path = PAPER_DB_PATH, initial_capital: float = DEFAULT_INITIAL_CAPITAL) -> None:
        if LIVE_TRADING_ENABLED:
            raise RuntimeError("Safety violation: PaperLedger cannot run when LIVE_TRADING_ENABLED is True.")
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initial_capital = float(initial_capital)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    @staticmethod
    def _ensure_cols(con, table: str, cols: dict[str, str]) -> None:
        have = {r[1] for r in con.execute(f"PRAGMA table_info({table})").fetchall()}
        for name, ddl in cols.items():
            if name not in have:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")

    def _init_db(self) -> None:
        with self._connect() as con:
            con.execute("""CREATE TABLE IF NOT EXISTS account_state (
                id INTEGER PRIMARY KEY CHECK (id = 1), initial_capital REAL NOT NULL, cash REAL NOT NULL,
                peak_equity REAL NOT NULL DEFAULT 0, updated_at TEXT NOT NULL)""")
            con.execute("""CREATE TABLE IF NOT EXISTS positions (
                symbol TEXT PRIMARY KEY, asset_type TEXT NOT NULL, profile_name TEXT NOT NULL,
                sector TEXT NOT NULL DEFAULT 'unspecified', shares INTEGER NOT NULL, avg_cost REAL NOT NULL,
                stop_loss_price REAL NOT NULL, entry_date TEXT NOT NULL, buy_thesis TEXT NOT NULL,
                buy_fee REAL NOT NULL DEFAULT 0, target_price REAL)""")
            con.execute("""CREATE TABLE IF NOT EXISTS trade_journal (
                id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL, strategy_name TEXT NOT NULL,
                entry_date TEXT NOT NULL, exit_date TEXT, entry_price REAL NOT NULL, exit_price REAL,
                shares INTEGER NOT NULL, net_pnl REAL, return_pct REAL, market_regime TEXT, quant_signals TEXT,
                ai_judgment_notes TEXT, error_attribution TEXT, status TEXT NOT NULL)""")
            con.execute("""CREATE TABLE IF NOT EXISTS nav_history (
                date TEXT PRIMARY KEY, equity REAL NOT NULL, cash REAL NOT NULL, market_value REAL NOT NULL,
                drawdown_pct REAL NOT NULL)""")
            self._ensure_cols(con, "account_state", {"peak_equity": "REAL NOT NULL DEFAULT 0"})
            self._ensure_cols(con, "positions", {"sector": "TEXT NOT NULL DEFAULT 'unspecified'", "buy_fee": "REAL NOT NULL DEFAULT 0", "target_price": "REAL"})
            self._ensure_cols(con, "trade_journal", {"return_pct": "REAL"})
            if con.execute("SELECT COUNT(*) FROM account_state WHERE id = 1").fetchone()[0] == 0:
                con.execute(
                    "INSERT INTO account_state (id, initial_capital, cash, peak_equity, updated_at) VALUES (1, ?, ?, ?, ?)",
                    (self.initial_capital, self.initial_capital, self.initial_capital, datetime.now().isoformat(timespec="seconds")),
                )
            con.execute("UPDATE account_state SET peak_equity = initial_capital WHERE id = 1 AND peak_equity <= 0")

    # ------------------------------------------------------------------ views
    def get_summary(self, latest_prices: dict[str, float] | None = None) -> dict:
        prices = latest_prices or {}
        today_str = datetime.now().strftime("%Y-%m-%d")
        with self._connect() as con:
            acc = con.execute("SELECT initial_capital, cash, peak_equity, updated_at FROM account_state WHERE id = 1").fetchone()
            rows = con.execute(
                "SELECT symbol, asset_type, profile_name, sector, shares, avg_cost, stop_loss_price, entry_date, target_price FROM positions"
            ).fetchall()
            closed = con.execute("SELECT COUNT(*) FROM trade_journal WHERE status = 'CLOSED'").fetchone()[0]
            realized_total = con.execute(
                "SELECT COALESCE(SUM(net_pnl), 0.0) FROM trade_journal WHERE status = 'CLOSED'"
            ).fetchone()[0]
            realized_today = con.execute(
                "SELECT COALESCE(SUM(net_pnl), 0.0) FROM trade_journal WHERE status = 'CLOSED' AND exit_date = ?",
                (today_str,),
            ).fetchone()[0]
            max_dd = con.execute("SELECT MIN(drawdown_pct) FROM nav_history").fetchone()[0]
        positions, mv, etf_v, stock_v, sectors = [], 0.0, 0.0, 0.0, {}
        for sym, atype, pname, sector, shares, cost, stop, edate, target in rows:
            px = float(prices.get(sym, cost))
            val = shares * px
            mv += val
            etf_v += val if atype == "etf" else 0.0
            stock_v += val if atype != "etf" else 0.0
            sectors[sector] = sectors.get(sector, 0.0) + val
            positions.append({
                "symbol": sym, "asset_type": atype, "profile_name": pname, "sector": sector, "shares": shares,
                "avg_cost": cost, "mark_price": px, "market_value": round(val, 2),
                "unrealized_pnl": round((px - cost) * shares, 2), "stop_loss_price": stop, "target_price": target,
                "risk_at_stop_rmb": round(max((cost - stop) * shares, 0.0), 2), "entry_date": edate,
                "price_is_mark": sym in prices,
            })
        equity = float(acc[1]) + mv
        peak = max(float(acc[2]), equity)
        unrealized_total = sum(p["unrealized_pnl"] for p in positions)
        net_account_pnl = equity - float(acc[0])
        pct = lambda x: round(x / equity * 100, 2) if equity > 0 else 0.0  # noqa: E731
        return {
            "initial_capital": acc[0], "cash": round(acc[1], 2), "market_value": round(mv, 2), "total_equity": round(equity, 2),
            "peak_equity": round(peak, 2), "drawdown_pct": round((equity - peak) / peak * 100, 2) if peak > 0 else 0.0,
            "max_drawdown_pct_history": round(min(max_dd or 0.0, (equity - peak) / peak * 100 if peak else 0.0), 2),
            "total_return_pct": round((equity / acc[0] - 1) * 100, 2), "cash_ratio_pct": pct(float(acc[1])),
            "etf_weight_pct": pct(etf_v), "stock_weight_pct": pct(stock_v),
            "sector_weights_pct": {k: pct(v) for k, v in sectors.items()},
            "unrealized_pnl_total": round(float(unrealized_total), 2),
            "realized_pnl_total": round(float(realized_total or 0.0), 2),
            "realized_pnl_today": round(float(realized_today or 0.0), 2),
            "net_account_pnl": round(float(net_account_pnl), 2),
            "open_positions": positions, "closed_trades": closed, "updated_at": acc[3],
        }

    def mark_to_market(self, latest_prices: dict[str, float], date: str) -> dict:
        """Record the day's NAV (peak/drawdown tracked daily, not only at trade close)."""
        s = self.get_summary(latest_prices)
        with self._connect() as con:
            con.execute("UPDATE account_state SET peak_equity = ?, updated_at = ? WHERE id = 1",
                        (s["peak_equity"], datetime.now().isoformat(timespec="seconds")))
            con.execute("INSERT OR REPLACE INTO nav_history VALUES (?, ?, ?, ?, ?)",
                        (date, s["total_equity"], s["cash"], s["market_value"], s["drawdown_pct"]))
        return self.get_summary(latest_prices)

    def check_stops(self, latest_prices: dict[str, float]) -> list[dict]:
        """Positions whose mark price is at/below the hard stop or at/above the target."""
        alerts = []
        for p in self.get_summary(latest_prices)["open_positions"]:
            if not p["price_is_mark"]:
                continue
            if p["mark_price"] <= p["stop_loss_price"]:
                alerts.append({"symbol": p["symbol"], "type": "STOP_HIT", "mark": p["mark_price"], "level": p["stop_loss_price"]})
            elif p["target_price"] and p["mark_price"] >= p["target_price"]:
                alerts.append({"symbol": p["symbol"], "type": "TARGET_HIT", "mark": p["mark_price"], "level": p["target_price"]})
        return alerts

    # ------------------------------------------------------------------ trading
    def open_paper_position(
        self, symbol: str, asset_type: str, profile_name: str, shares: int, price: float, stop_loss_pct: float,
        trade_date: str, strategy_name: str, buy_thesis: str, sector: str = "unspecified",
        market_regime: str = "unspecified", quant_signals: str = "", ai_notes: str = "",
        fee_cfg: FeeConfig | None = None, enforce: bool = True, latest_prices: dict[str, float] | None = None,
        correlations: dict[str, float] | None = None, atr_pct: float | None = None, target_price: float | None = None,
        apply_slippage: bool = True,
    ) -> dict:
        fee_cfg = fee_cfg or FeeConfig()
        profile = PROFILES[profile_name]
        if abs(stop_loss_pct - profile.stop_loss_pct) > 1e-9:
            profile = replace(profile, stop_loss_pct=stop_loss_pct)
        if shares % profile.lot_size != 0:
            raise ValueError(f"shares must be a multiple of {profile.lot_size}")
        fill = round(price * (1 + fee_cfg.slippage_rate), 4) if apply_slippage else price
        if enforce:
            gate = evaluate_entry(self.get_summary(latest_prices), symbol, fill, profile, sector, atr_pct, correlations, shares)
            if gate.violations:
                raise RiskViolation("; ".join(gate.violations))
        notional = shares * fill
        fee = _buy_fee(notional, fee_cfg)
        with self._connect() as con:
            cash = con.execute("SELECT cash FROM account_state WHERE id = 1").fetchone()[0]
            if notional + fee > cash:
                raise ValueError(f"Insufficient paper cash: need {notional + fee:.2f}, have {cash:.2f}")
            stop_price = round(fill * (1.0 - stop_loss_pct), 4)
            con.execute("UPDATE account_state SET cash = ?, updated_at = ? WHERE id = 1",
                        (cash - notional - fee, datetime.now().isoformat(timespec="seconds")))
            con.execute("""INSERT OR REPLACE INTO positions
                (symbol, asset_type, profile_name, sector, shares, avg_cost, stop_loss_price, entry_date, buy_thesis, buy_fee, target_price)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (symbol, asset_type, profile_name, sector, shares, fill, stop_price, trade_date, buy_thesis, fee, target_price))
            con.execute("""INSERT INTO trade_journal (symbol, strategy_name, entry_date, entry_price, shares, market_regime,
                quant_signals, ai_judgment_notes, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OPEN')""",
                (symbol, strategy_name, trade_date, fill, shares, market_regime, quant_signals, ai_notes))
        return {"symbol": symbol, "shares": shares, "fill_price": fill, "fee": round(fee, 2), "stop_loss_price": stop_price}

    def close_paper_position(
        self, symbol: str, exit_price: float, trade_date: str, error_attribution: ErrorCategory = "NONE",
        review_notes: str = "", fee_cfg: FeeConfig | None = None, apply_slippage: bool = True,
    ) -> dict:
        fee_cfg = fee_cfg or FeeConfig()
        with self._connect() as con:
            pos = con.execute(
                "SELECT asset_type, profile_name, shares, avg_cost, entry_date, buy_fee FROM positions WHERE symbol = ?", (symbol,)
            ).fetchone()
            if pos is None:
                raise ValueError(f"No open paper position found for {symbol}.")
            atype, pname, shares, avg_cost, entry_date, buy_fee = pos
            if trade_date <= entry_date:
                raise ValueError(f"T+1 violation: cannot close {symbol} on {trade_date} (entered {entry_date}).")
            profile = PROFILES.get(pname)
            exempt = profile.stamp_duty_exempt if profile else (atype == "etf")
            fill = round(exit_price * (1 - fee_cfg.slippage_rate), 4) if apply_slippage else exit_price
            notional = shares * fill
            sell_fee = _sell_fee(notional, fee_cfg, exempt)
            net = (fill - avg_cost) * shares - sell_fee - buy_fee
            ret = net / (avg_cost * shares) * 100.0
            acc = con.execute("SELECT cash, peak_equity FROM account_state WHERE id = 1").fetchone()
            new_cash = float(acc[0]) + notional - sell_fee
            con.execute("UPDATE account_state SET cash = ?, peak_equity = ?, updated_at = ? WHERE id = 1",
                        (new_cash, max(float(acc[1]), new_cash), datetime.now().isoformat(timespec="seconds")))
            con.execute("DELETE FROM positions WHERE symbol = ?", (symbol,))
            con.execute("""UPDATE trade_journal SET exit_date = ?, exit_price = ?, net_pnl = ?, return_pct = ?,
                error_attribution = ?, ai_judgment_notes = COALESCE(ai_judgment_notes, '') || ?, status = 'CLOSED'
                WHERE id = (SELECT id FROM trade_journal WHERE symbol = ? AND status = 'OPEN' ORDER BY id DESC LIMIT 1)""",
                (trade_date, fill, round(net, 2), round(ret, 2), error_attribution,
                 f" | Review: {review_notes}" if review_notes else "", symbol))
        return {"symbol": symbol, "entry_date": entry_date, "exit_date": trade_date, "shares": shares, "avg_cost": avg_cost,
                "exit_price": fill, "net_pnl": round(net, 2), "return_pct": round(ret, 2), "error_attribution": error_attribution}

    @staticmethod
    def compute_candidate_correlations(candidate_returns: pd.Series, holding_returns: dict[str, pd.Series], window: int = 60) -> dict[str, float]:
        out: dict[str, float] = {}
        cand = candidate_returns.dropna().tail(window)
        for sym, ser in holding_returns.items():
            al = pd.concat([cand, ser.dropna().tail(window)], axis=1).dropna()
            out[sym] = round(float(al.iloc[:, 0].corr(al.iloc[:, 1])), 3) if len(al) >= 15 else float(np.nan)
        return out
