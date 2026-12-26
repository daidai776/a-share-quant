"""Defensive Cross-Asset ETF Momentum Rotation Engine (zero stock survivorship bias, stamp-duty exempt).

Core Alpha Rules (strictly causal shift(1)):
  - Universe: 7 Equity/Sector ETFs + 3 Defensive Cross-Asset ETFs (Gold 518880, Dividend 510880, Treasury 511010)
  - Score: volatility-adjusted momentum = 0.5 * (ret_20 / vol_20) + 0.5 * (ret_60 / vol_20)
  - Absolute trend gate (EP013 bear-market lesson): risk/equity ETFs must satisfy close > MA20 AND ret_20 > 0
  - Dynamic eligibility: only ETFs with >= 65 bars on that date may compete (zero pre-IPO ghost trades)
  - Rebalance every `rebalance_days` (default 10 trading days), hold top `top_k=2` equal-weight
  - Unfilled slots automatically rotate into Treasury ETF (511010) / cash during bear markets
"""

from __future__ import annotations

from datetime import datetime
from math import floor
import json

import numpy as np
import pandas as pd

from config.settings import FeeConfig, LIVE_TRADING_ENABLED
from data.provenance import _etf_limit_pct, load_and_verify_daily

assert not LIVE_TRADING_ENABLED

OFFENSIVE_ETFS: list[tuple[str, str]] = [
    ("159915", "创业板ETF"),
    ("588000", "科创50ETF"),
    ("510300", "沪深300ETF"),
    ("510500", "中证500ETF"),
    ("512480", "半导体ETF"),
    ("512010", "医药ETF"),
    ("512880", "证券ETF"),
]
DEFENSIVE_ETFS: list[tuple[str, str]] = [
    ("518880", "黄金ETF"),
    ("510880", "红利ETF"),
]
SAFE_HAVEN_ETF: tuple[str, str] = ("511010", "国债ETF")

ALL_ROTATION_ETFS = OFFENSIVE_ETFS + DEFENSIVE_ETFS + [SAFE_HAVEN_ETF]
RANKABLE_CODES = {s for s, _ in OFFENSIVE_ETFS + DEFENSIVE_ETFS}
NAME_MAP = {s: n for s, n in ALL_ROTATION_ETFS}


def compute_rotation_factors(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal volatility-adjusted momentum and absolute trend gate."""
    out = df.copy()
    c = out["close"].astype(float)
    ret_1 = c.pct_change()
    vol_20 = ret_1.rolling(20).std().replace(0.0, np.nan)
    out["ret_20"] = c.pct_change(20)
    out["ret_60"] = c.pct_change(60)
    out["ma20"] = c.rolling(20).mean()
    out["ma60"] = c.rolling(60).mean()
    out["ann_vol_20"] = vol_20 * np.sqrt(243.0)
    out["bars_seen"] = np.arange(1, len(out) + 1)
    # Score uses only current & past bars; execution shifts by 1 bar
    out["score"] = 0.5 * (out["ret_20"] / (vol_20 * np.sqrt(20.0))) + 0.5 * (out["ret_60"] / (vol_20 * np.sqrt(60.0)))
    out["trend_ok"] = (c > out["ma20"]) & (c > out["ma60"]) & (out["ret_20"] > 0.0)
    return out


def select_rotation_targets(
    snapshot_rows: list[dict],
    top_k: int = 2,
    safe_symbol: str = "511010",
    target_ann_vol: float = 0.10,
) -> list[tuple[str, float]]:
    """
    Pure target-weight selector given a single day's causal factor snapshot (already shifted).
    Each row: {"symbol": str, "score": float, "trend_ok": bool, "bars_seen": int, "ann_vol_20"?: float}
    Applies volatility-targeted slot sizing when `ann_vol_20` is provided; excess weight flows to `safe_symbol`.
    Returns list of (symbol, target_weight) summing to <= 1.0.
    """
    eligible = [
        r for r in snapshot_rows
        if r["symbol"] in RANKABLE_CODES
        and r.get("bars_seen", 0) >= 65
        and np.isfinite(r.get("score", float("nan")))
        and bool(r.get("trend_ok", False))
    ]
    eligible.sort(key=lambda r: float(r["score"]), reverse=True)
    chosen = eligible[:top_k]

    weights: list[tuple[str, float]] = []
    slot_w = 1.0 / top_k
    used_w = 0.0
    for r in chosen:
        ann_vol = r.get("ann_vol_20")
        if ann_vol is not None and np.isfinite(ann_vol) and float(ann_vol) > 0:
            w = min(slot_w, (target_ann_vol / top_k) / float(ann_vol))
        else:
            w = slot_w
        weights.append((r["symbol"], round(w, 6)))
        used_w += w

    rem_w = round(max(0.0, 1.0 - used_w), 6)
    if rem_w > 0.005:
        has_safe = any(r["symbol"] == safe_symbol and np.isfinite(r.get("score", float("nan"))) for r in snapshot_rows)
        if has_safe:
            weights.append((safe_symbol, rem_w))
    return weights


def _load_rotation_frames(start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for sym, _ in ALL_ROTATION_ETFS:
        try:
            df, _ = load_and_verify_daily(sym, "etf", start_date, end_date, verify=False)
            if len(df) >= 70:
                fac = compute_rotation_factors(df).set_index("date")
                frames[sym] = fac
        except Exception:  # noqa: BLE001
            continue
    return frames


def run_etf_rotation_backtest(
    start_date: str = "2016-01-01",
    end_date: str = "2026-12-25",
    initial_capital: float = 500_000.0,
    top_k: int = 2,
    rebalance_days: int = 10,
    stop_loss_pct: float = 0.08,
    target_ann_vol: float = 0.10,
) -> dict:
    """Run causal ETF rotation backtest with T+1, daily hard stop-loss, realistic ETF fees (stamp-exempt), and slippage."""
    fee_cfg = FeeConfig()
    frames = _load_rotation_frames(start_date, end_date)
    all_dates = sorted({d for df in frames.values() for d in df.index if start_date <= d <= end_date})

    cash = float(initial_capital)
    positions: dict[str, int] = {}  # symbol -> shares
    entry_dates: dict[str, str] = {}
    entry_prices: dict[str, float] = {}
    eq_rows: list[dict] = []
    trades = 0
    total_fees = 0.0
    prev_date_idx_map = {sym: {d: idx for idx, d in enumerate(df.index)} for sym, df in frames.items()}
    safe_sym = SAFE_HAVEN_ETF[0]

    for i, dt in enumerate(all_dates):
        # 0. Daily hard stop-loss check on risk ETFs (T+1 & limit-down aware)
        if stop_loss_pct > 0:
            for sym in list(positions.keys()):
                if sym == safe_sym or dt <= entry_dates.get(sym, "") or dt not in frames[sym].index:
                    continue
                pos_idx = prev_date_idx_map[sym].get(dt)
                row = frames[sym].loc[dt]
                prev_c = float(frames[sym].iloc[pos_idx - 1]["close"]) if (pos_idx is not None and pos_idx >= 1) else float(row["open"])
                lim_dn = prev_c * (1.0 - _etf_limit_pct(sym, dt))
                locked_dn = float(row["open"]) <= lim_dn * 1.002 and float(row["high"]) <= lim_dn * 1.002
                stop_px = entry_prices[sym] * (1.0 - stop_loss_pct)
                if float(row["low"]) <= stop_px and not locked_dn:
                    raw_ex = min(float(row["open"]), stop_px)
                    exec_px = raw_ex * (1.0 - fee_cfg.slippage_rate)
                    sell_sh = positions[sym]
                    notional = exec_px * sell_sh
                    fee = max(notional * fee_cfg.commission_rate, fee_cfg.min_commission) + notional * fee_cfg.transfer_fee_rate
                    cash += notional - fee
                    total_fees += fee
                    trades += 1
                    del positions[sym]
                    entry_dates.pop(sym, None)
                    entry_prices.pop(sym, None)

        # Rebalance at open on every `rebalance_days` using ONLY prior bar (t-1) factor snapshot
        if i >= 65 and (i - 65) % rebalance_days == 0:
            snap_rows = []
            for sym, df in frames.items():
                pos_idx = prev_date_idx_map[sym].get(dt)
                if pos_idx is None or pos_idx < 1:
                    continue
                prev_row = df.iloc[pos_idx - 1]
                snap_rows.append({
                    "symbol": sym,
                    "score": float(prev_row["score"]) if pd.notna(prev_row["score"]) else float("nan"),
                    "trend_ok": bool(prev_row["trend_ok"]) if pd.notna(prev_row["trend_ok"]) else False,
                    "bars_seen": int(prev_row["bars_seen"]),
                    "ann_vol_20": float(prev_row["ann_vol_20"]) if pd.notna(prev_row["ann_vol_20"]) else float("nan"),
                })

            targets = dict(select_rotation_targets(snap_rows, top_k=top_k, safe_symbol=safe_sym, target_ann_vol=target_ann_vol))

            # Mark equity at open
            mv_open = 0.0
            open_px: dict[str, float] = {}
            for sym in frames:
                if dt in frames[sym].index:
                    open_px[sym] = float(frames[sym].loc[dt]["open"])
            for sym, sh in positions.items():
                px = open_px.get(sym, float(frames[sym].loc[:dt]["close"].iloc[-1]))
                mv_open += sh * px
            eq_open = cash + mv_open

            # 1. Sell positions not in targets or overweight beyond 10% tolerance
            for sym in list(positions.keys()):
                if sym not in open_px or dt <= entry_dates.get(sym, ""):
                    continue
                cur_sh = positions[sym]
                px = open_px[sym]
                tgt_w = targets.get(sym, 0.0)
                tgt_val = eq_open * tgt_w
                cur_val = cur_sh * px
                if tgt_w == 0.0 or cur_val > tgt_val * 1.15:
                    sell_sh = cur_sh if tgt_w == 0.0 else floor((cur_val - tgt_val) / (px * 100)) * 100
                    if sell_sh >= 100:
                        exec_px = px * (1.0 - fee_cfg.slippage_rate)
                        notional = exec_px * sell_sh
                        fee = max(notional * fee_cfg.commission_rate, fee_cfg.min_commission) + notional * fee_cfg.transfer_fee_rate
                        cash += notional - fee
                        total_fees += fee
                        trades += 1
                        rem = cur_sh - sell_sh
                        if rem <= 0:
                            del positions[sym]
                            entry_dates.pop(sym, None)
                            entry_prices.pop(sym, None)
                        else:
                            positions[sym] = rem

            # 2. Buy target positions that are underweight
            for sym, tgt_w in targets.items():
                if sym not in open_px:
                    continue
                px = open_px[sym]
                cur_sh = positions.get(sym, 0)
                tgt_val = eq_open * tgt_w * 0.995
                cur_val = cur_sh * px
                need_val = tgt_val - cur_val
                if need_val > max(eq_open * 0.03, px * 100):
                    buy_cap = min(need_val, cash * 0.995)
                    exec_px = px * (1.0 + fee_cfg.slippage_rate)
                    qty = floor(buy_cap / (exec_px * 100)) * 100
                    if qty >= 100:
                        notional = exec_px * qty
                        fee = max(notional * fee_cfg.commission_rate, fee_cfg.min_commission) + notional * fee_cfg.transfer_fee_rate
                        if notional + fee <= cash:
                            cash -= notional + fee
                            total_fees += fee
                            trades += 1
                            new_sh = cur_sh + qty
                            prev_cost = cur_sh * entry_prices.get(sym, exec_px)
                            entry_prices[sym] = (prev_cost + notional) / new_sh
                            positions[sym] = new_sh
                            entry_dates[sym] = dt

        # End-of-day mark-to-market
        mv_close = 0.0
        for sym, sh in positions.items():
            px = float(frames[sym].loc[dt]["close"]) if dt in frames[sym].index else float(frames[sym].loc[:dt]["close"].iloc[-1])
            mv_close += sh * px
        eq_rows.append({"date": dt, "equity": cash + mv_close, "cash": cash, "held": ",".join(sorted(positions.keys()))})

    eq_df = pd.DataFrame(eq_rows)
    eq_df["date_dt"] = pd.to_datetime(eq_df["date"])
    eq_df["dd"] = (eq_df["equity"] - eq_df["equity"].cummax()) / eq_df["equity"].cummax()

    final_eq = float(eq_df["equity"].iloc[-1])
    years = max(len(eq_df) / 243.0, 1.0)
    cagr = ((final_eq / initial_capital) ** (1.0 / years) - 1.0) * 100.0
    max_dd = float(abs(eq_df["dd"].min()) * 100.0)
    daily_ret = eq_df.set_index("date_dt")["equity"].pct_change().dropna()
    sharpe = float(daily_ret.mean() / daily_ret.std() * np.sqrt(243.0)) if daily_ret.std() > 0 else 0.0

    eq_df["year"] = eq_df["date"].str[:4]
    yr_rets: dict[str, float] = {}
    prev_e = initial_capital
    for y, g in eq_df.groupby("year"):
        end_e = float(g["equity"].iloc[-1])
        yr_rets[y] = round((end_e / prev_e - 1.0) * 100.0, 2)
        prev_e = end_e

    return {
        "strategy": f"etf_rotation(top_k={top_k}, rebal={rebalance_days}d, vol_tgt={int(target_ann_vol * 100)}%)",
        "period": f"{eq_df['date'].iloc[0]} ~ {eq_df['date'].iloc[-1]}",
        "initial_capital": initial_capital,
        "final_equity": round(final_eq, 2),
        "net_profit_rmb": round(final_eq - initial_capital, 2),
        "total_return_pct": round((final_eq / initial_capital - 1.0) * 100.0, 2),
        "cagr_pct": round(cagr, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "trades": trades,
        "total_fees_rmb": round(total_fees, 2),
        "yearly_returns_pct": yr_rets,
        "equity_curve": eq_df[["date", "equity", "cash", "held"]],
    }


def get_current_rotation_picks(top_k: int = 2, target_ann_vol: float = 0.10) -> dict:
    """Compute latest cross-asset ETF momentum ranking and defensive target weights."""
    end = datetime.now().strftime("%Y-%m-%d")
    start = "2025-01-01"
    frames = _load_rotation_frames(start, end)
    rows = []
    latest_date = ""
    for sym, df in frames.items():
        if df.empty:
            continue
        last = df.iloc[-1]
        dt = str(df.index[-1])
        latest_date = max(latest_date, dt)
        rows.append({
            "symbol": sym,
            "name": NAME_MAP.get(sym, sym),
            "category": "避险国债" if sym == SAFE_HAVEN_ETF[0] else ("防御跨资产" if sym in {s for s, _ in DEFENSIVE_ETFS} else "进攻成长/行业"),
            "date": dt,
            "close": round(float(last["close"]), 3),
            "ret_20d_pct": round(float(last["ret_20"] * 100), 2) if pd.notna(last["ret_20"]) else None,
            "ret_60d_pct": round(float(last["ret_60"] * 100), 2) if pd.notna(last["ret_60"]) else None,
            "ann_vol_20": float(last["ann_vol_20"]) if pd.notna(last["ann_vol_20"]) else None,
            "ann_vol_20_pct": round(float(last["ann_vol_20"] * 100), 1) if pd.notna(last["ann_vol_20"]) else None,
            "trend_ok": bool(last["trend_ok"]) if pd.notna(last["trend_ok"]) else False,
            "score": round(float(last["score"]), 3) if pd.notna(last["score"]) else float("nan"),
            "bars_seen": int(last["bars_seen"]),
        })

    targets = select_rotation_targets(rows, top_k=top_k, safe_symbol=SAFE_HAVEN_ETF[0], target_ann_vol=target_ann_vol)
    rows.sort(key=lambda r: (r["score"] if np.isfinite(r["score"]) else -999.0), reverse=True)
    return {
        "as_of": latest_date,
        "top_k": top_k,
        "rankings": rows,
        "target_weights": [{"symbol": s, "name": NAME_MAP.get(s, s), "weight_pct": round(w * 100, 1)} for s, w in targets],
    }


if __name__ == "__main__":
    res = run_etf_rotation_backtest()
    print_res = {k: v for k, v in res.items() if k != "equity_curve"}
    print(json.dumps(print_res, ensure_ascii=False, indent=2))
