"""10-Year Multi-Asset Portfolio Backtest (500,000 RMB, including ChiNext) under exact system risk rules."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import floor
import numpy as np
import pandas as pd
import quantstats as qs

from backtest.strategies import volume_breakout_pullback_signals
from config.settings import (
    DD_HALT_PCT, DD_REDUCE_PCT, FeeConfig, GAP_BUFFER_PCT, LIVE_TRADING_ENABLED,
    MAX_TOTAL_EXPOSURE_PCT, PROFILES, REPORT_DIR, profile_for_symbol,
)
from data.provenance import load_and_verify_daily

assert not LIVE_TRADING_ENABLED

MIXED_BASKET = [
    # ChiNext (创业板)
    ("159915", "etf", "创业板ETF"),
    ("300059", "stock", "东方财富"),
    ("300124", "stock", "汇川技术"),
    ("300750", "stock", "宁德时代"),
    ("300760", "stock", "迈瑞医疗"),
    # Broad & Sector ETFs
    ("510300", "etf", "沪深300ETF"),
    ("510500", "etf", "中证500ETF"),
    ("512480", "etf", "半导体ETF"),
    ("588000", "etf", "科创50ETF"),
    # Main Board
    ("600519", "stock", "贵州茅台"),
    ("000333", "stock", "美的集团"),
    ("600900", "stock", "长江电力"),
]

PURE_ETF_BASKET = [
    ("159915", "etf", "创业板ETF"),
    ("510300", "etf", "沪深300ETF"),
    ("510500", "etf", "中证500ETF"),
    ("512880", "etf", "证券ETF"),
    ("512010", "etf", "医药ETF"),
    ("512480", "etf", "半导体ETF"),
    ("512690", "etf", "酒ETF"),
    ("588000", "etf", "科创50ETF"),
]


def _limit_pct_for_date(sym: str, atype: str, date_str: str) -> float:
    # ChiNext (300/301) switched from 10% to 20% on 2020-08-24; STAR (688/588) is 20%
    if sym.startswith(("688", "689", "588", "589")):
        return 0.20
    if sym.startswith(("300", "301")) or sym == "159915":
        return 0.20 if date_str >= "2020-08-24" else 0.10
    return 0.10


def _calc_fee(notional: float, is_sell: bool, fee_cfg: FeeConfig, stamp_exempt: bool) -> float:
    comm = max(notional * fee_cfg.commission_rate, fee_cfg.min_commission)
    transfer = notional * fee_cfg.transfer_fee_rate
    stamp = (notional * fee_cfg.stamp_duty_rate) if (is_sell and not stamp_exempt) else 0.0
    return comm + transfer + stamp


@dataclass
class Pos:
    symbol: str
    asset_type: str
    shares: int
    entry_price: float
    entry_date: str
    buy_fee: float
    stop_pct: float
    stamp_exempt: bool


def run_portfolio_sim(
    basket: list[tuple[str, str, str]],
    start_date: str = "2016-01-01",
    end_date: str = "2026-12-25",
    initial_capital: float = 500_000.0,
    html_name: str | None = None,
) -> dict:
    fee_cfg = FeeConfig()
    frames: dict[str, pd.DataFrame] = {}
    sigs: dict[str, pd.Series] = {}
    meta: dict[str, tuple[str, str]] = {}

    for sym, atype, name in basket:
        try:
            df, _ = load_and_verify_daily(sym, atype, start_date, end_date, verify=False)
            if len(df) >= 200:
                df = df.set_index("date")
                frames[sym] = df
                sigs[sym] = volume_breakout_pullback_signals(df.reset_index()).set_axis(df.index)
                meta[sym] = (atype, name)
        except Exception as exc:  # noqa: BLE001
            print(f"  [SKIP] {sym} {name}: {type(exc).__name__}", flush=True)

    all_dates = sorted({d for df in frames.values() for d in df.index if start_date <= d <= end_date})
    # Precompute previous trading date per symbol
    prev_close_map: dict[str, pd.Series] = {sym: df["close"].shift(1) for sym, df in frames.items()}
    prev_sig_map: dict[str, pd.Series] = {sym: s.shift(1).fillna(0).astype(int) for sym, s in sigs.items()}

    cash = float(initial_capital)
    peak_equity = cash
    recovery_watermark = cash
    halt_cooldown = 0
    positions: dict[str, Pos] = {}
    trades: list[dict] = []
    eq_rows: list[dict] = []
    total_fees = 0.0

    for dt in all_dates:
        # 1. Exits first (hard stop or prior-day sell signal, strictly T+1)
        for sym in list(positions.keys()):
            pos = positions[sym]
            if dt <= pos.entry_date or dt not in frames[sym].index:
                continue
            row = frames[sym].loc[dt]
            prev_c = float(prev_close_map[sym].loc[dt]) if pd.notna(prev_close_map[sym].loc[dt]) else float(row["open"])
            lim_pct = _limit_pct_for_date(sym, pos.asset_type, dt)
            lim_dn = prev_c * (1.0 - lim_pct)
            limit_down_locked = float(row["open"]) <= lim_dn * 1.002 and float(row["high"]) <= lim_dn * 1.002

            stop_px = pos.entry_price * (1.0 - pos.stop_pct)
            exit_reason = None
            raw_exit = 0.0
            if float(row["low"]) <= stop_px:
                exit_reason = "hard_stop"
                raw_exit = min(float(row["open"]), stop_px)
            elif int(prev_sig_map[sym].loc[dt]) == -1:
                exit_reason = "signal"
                raw_exit = float(row["open"])

            if exit_reason and not limit_down_locked:
                exec_px = raw_exit * (1.0 - fee_cfg.slippage_rate)
                notional = exec_px * pos.shares
                sell_fee = _calc_fee(notional, True, fee_cfg, pos.stamp_exempt)
                total_fees += sell_fee
                cash += notional - sell_fee
                net_pnl = (exec_px - pos.entry_price) * pos.shares - pos.buy_fee - sell_fee
                ret_pct = net_pnl / (pos.entry_price * pos.shares) * 100.0
                trades.append({
                    "symbol": sym, "name": meta[sym][1], "entry_date": pos.entry_date, "exit_date": dt,
                    "exit_year": dt[:4], "net_pnl": net_pnl, "return_pct": ret_pct, "reason": exit_reason,
                })
                del positions[sym]

        # 2. Entries (prior-day buy signal at today's open, subject to risk gate + cooldown recovery)
        mv_open = sum(
            pos.shares * float(frames[s].loc[dt]["open"] if dt in frames[s].index else pos.entry_price)
            for s, pos in positions.items()
        )
        eq_open = cash + mv_open
        peak_equity = max(peak_equity, eq_open)
        recovery_watermark = max(recovery_watermark, eq_open)
        dd_from_wm = (recovery_watermark - eq_open) / recovery_watermark if recovery_watermark > 0 else 0.0

        if halt_cooldown > 0:
            halt_cooldown -= 1
            if halt_cooldown == 0:
                recovery_watermark = eq_open  # resume at half-size until new peak
        elif dd_from_wm >= DD_HALT_PCT:
            halt_cooldown = 20  # 20 trading-day cooling-off halt on 15% drawdown

        if halt_cooldown == 0:
            dd_global = (peak_equity - eq_open) / peak_equity if peak_equity > 0 else 0.0
            size_mult = 0.5 if dd_global >= DD_REDUCE_PCT else 1.0
            for sym in sorted(frames.keys()):
                if sym in positions or dt not in frames[sym].index:
                    continue
                if int(prev_sig_map[sym].loc[dt]) != 1:
                    continue
                row = frames[sym].loc[dt]
                prev_c = float(prev_close_map[sym].loc[dt]) if pd.notna(prev_close_map[sym].loc[dt]) else float(row["open"])
                lim_pct = _limit_pct_for_date(sym, meta[sym][0], dt)
                lim_up = prev_c * (1.0 + lim_pct)
                if float(row["open"]) >= lim_up * 0.998 and float(row["low"]) >= lim_up * 0.998:
                    continue  # limit-up locked

                atype = meta[sym][0]
                prof = PROFILES[profile_for_symbol(sym, atype)]
                exec_px = float(row["open"]) * (1.0 + fee_cfg.slippage_rate)
                eff_stop = prof.stop_loss_pct + GAP_BUFFER_PCT
                risk_cap = (eq_open * prof.max_account_risk_pct) / eff_stop
                pos_cap = eq_open * prof.max_position_pct
                exp_room = max(eq_open * MAX_TOTAL_EXPOSURE_PCT - mv_open, 0.0)
                target_cash = min(risk_cap, pos_cap, exp_room, cash * 0.99) * size_mult
                qty = floor(target_cash / (exec_px * prof.lot_size)) * prof.lot_size
                if qty >= prof.lot_size:
                    notional = exec_px * qty
                    buy_fee = _calc_fee(notional, False, fee_cfg, prof.stamp_duty_exempt)
                    if notional + buy_fee <= cash:
                        cash -= notional + buy_fee
                        mv_open += notional
                        total_fees += buy_fee
                        positions[sym] = Pos(
                            symbol=sym, asset_type=atype, shares=qty, entry_price=exec_px,
                            entry_date=dt, buy_fee=buy_fee, stop_pct=prof.stop_loss_pct,
                            stamp_exempt=prof.stamp_duty_exempt,
                        )

        # 3. End-of-day mark-to-market
        mv_close = 0.0
        for s, pos in positions.items():
            px = float(frames[s].loc[dt]["close"]) if dt in frames[s].index else float(frames[s].loc[:dt]["close"].iloc[-1])
            mv_close += pos.shares * px
        eq_close = cash + mv_close
        peak_equity = max(peak_equity, eq_close)
        eq_rows.append({"date": dt, "equity": eq_close, "cash": cash, "n_pos": len(positions)})

    eq_df = pd.DataFrame(eq_rows)
    eq_df["date_dt"] = pd.to_datetime(eq_df["date"])
    eq_df["dd"] = (eq_df["equity"] - eq_df["equity"].cummax()) / eq_df["equity"].cummax()

    final_eq = float(eq_df["equity"].iloc[-1])
    total_ret = (final_eq / initial_capital - 1.0) * 100.0
    years = max(len(eq_df) / 243.0, 1.0)
    cagr = ((final_eq / initial_capital) ** (1.0 / years) - 1.0) * 100.0
    max_dd = float(abs(eq_df["dd"].min()) * 100.0)
    daily_ret = eq_df.set_index("date_dt")["equity"].pct_change().dropna()
    sharpe = float(daily_ret.mean() / daily_ret.std() * np.sqrt(243)) if daily_ret.std() > 0 else 0.0

    wins = [t["return_pct"] for t in trades if t["net_pnl"] > 0]
    losses = [abs(t["return_pct"]) for t in trades if t["net_pnl"] <= 0]
    win_rate = len(wins) / len(trades) * 100.0 if trades else 0.0
    pl_ratio = (float(np.mean(wins)) / float(np.mean(losses))) if (wins and losses) else 0.0
    avg_pnl = float(np.mean([t["net_pnl"] for t in trades])) if trades else 0.0

    # Yearly returns
    eq_df["year"] = eq_df["date"].str[:4]
    yr_rets = {}
    prev_e = initial_capital
    for y, g in eq_df.groupby("year"):
        end_e = float(g["equity"].iloc[-1])
        yr_rets[y] = round((end_e / prev_e - 1.0) * 100.0, 2)
        prev_e = end_e

    html_path = None
    if html_name:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        out = REPORT_DIR / html_name
        bench_df, _ = load_and_verify_daily("000300", "index", start_date, end_date, verify=False)
        bench_ret = None
        if bench_df is not None and not bench_df.empty:
            b = bench_df.copy()
            b["date"] = pd.to_datetime(b["date"])
            bench_ret = b.set_index("date")["close"].astype(float).pct_change().dropna()
            bench_ret.name = "CSI300"
        daily_ret.name = "System_500k"
        qs.reports.html(daily_ret, benchmark=bench_ret, output=str(out), title=f"10-Year A-Share System Backtest ({initial_capital:,.0f} RMB)")
        html_path = str(out)

    return {
        "period": f"{eq_df['date'].iloc[0]} ~ {eq_df['date'].iloc[-1]}",
        "assets_loaded": len(frames),
        "initial_capital": initial_capital,
        "final_equity": round(final_eq, 2),
        "net_profit_rmb": round(final_eq - initial_capital, 2),
        "total_return_pct": round(total_ret, 2),
        "cagr_pct": round(cagr, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "trades": len(trades),
        "win_rate_pct": round(win_rate, 1),
        "avg_win_pct": round(float(np.mean(wins)), 2) if wins else 0.0,
        "avg_loss_pct": round(float(np.mean(losses)), 2) if losses else 0.0,
        "pl_ratio": round(pl_ratio, 2),
        "avg_pnl_rmb": round(avg_pnl, 2),
        "total_fees_rmb": round(total_fees, 2),
        "yearly_returns_pct": yr_rets,
        "html_report": html_path,
    }


if __name__ == "__main__":
    import json
    print("=== [组合A] 含创业板个股 + 宽基/行业ETF + 主板龙头 (50万本金, 10年) ===", flush=True)
    r_mix = run_portfolio_sim(MIXED_BASKET, "2016-01-01", "2026-12-25", 500_000.0, html_name="portfolio_10y_500k_chinext.html")
    print(json.dumps(r_mix, ensure_ascii=False, indent=2), flush=True)

    print("\n=== [组合B] 纯ETF无幸存者偏差组合 (含创业板ETF/科创50ETF等, 50万本金, 10年) ===", flush=True)
    r_etf = run_portfolio_sim(PURE_ETF_BASKET, "2016-01-01", "2026-12-25", 500_000.0, html_name="portfolio_10y_500k_pure_etf.html")
    print(json.dumps(r_etf, ensure_ascii=False, indent=2), flush=True)

    # Benchmark CSI 300 & ChiNext Index over the exact same 10 years
    for code, label in [("000300", "沪深300"), ("399006", "创业板指")]:
        bdf, _ = load_and_verify_daily(code, "index", "2016-01-01", "2026-12-25", verify=False)
        c = bdf["close"].astype(float)
        ret = (c.iloc[-1] / c.iloc[0] - 1) * 100
        dd = abs((c / c.cummax() - 1).min()) * 100
        print(f"[同期基准 {label}({code})] 总收益 {ret:+.2f}% | 最大回撤 {dd:.2f}%", flush=True)
