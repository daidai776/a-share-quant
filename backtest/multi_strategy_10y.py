"""10-Year 500k RMB Multi-Strategy Low-Correlation Portfolio Comparison (VolumeBreakout + VCP Breakout + Vol-Targeted ETF Rotation)."""

from __future__ import annotations

import json
from typing import Callable
import numpy as np
import pandas as pd
import quantstats as qs

from backtest.etf_rotation import run_etf_rotation_backtest
from backtest.portfolio_10y import PURE_ETF_BASKET, Pos, _calc_fee, _limit_pct_for_date
from backtest.strategies import vcp_breakout_signals, volume_breakout_pullback_signals
from config.settings import (
    DD_HALT_PCT, DD_REDUCE_PCT, FeeConfig, GAP_BUFFER_PCT,
    MAX_TOTAL_EXPOSURE_PCT, PROFILES, REPORT_DIR, profile_for_symbol,
)
from data.provenance import load_and_verify_daily
from math import floor


def _run_single_strategy_curve(
    signal_fn: Callable[[pd.DataFrame], pd.Series],
    start_date: str = "2016-01-01",
    end_date: str = "2026-12-25",
    initial_capital: float = 500_000.0,
) -> pd.DataFrame:
    fee_cfg = FeeConfig()
    frames, sigs, meta = {}, {}, {}
    for sym, atype, name in PURE_ETF_BASKET:
        df, _ = load_and_verify_daily(sym, atype, start_date, end_date, verify=False)
        if len(df) >= 200:
            df = df.set_index("date")
            frames[sym] = df
            sigs[sym] = signal_fn(df.reset_index()).set_axis(df.index)
            meta[sym] = (atype, name)

    all_dates = sorted({d for df in frames.values() for d in df.index if start_date <= d <= end_date})
    prev_c = {s: df["close"].shift(1) for s, df in frames.items()}
    prev_s = {s: sig.shift(1).fillna(0).astype(int) for s, sig in sigs.items()}

    cash = float(initial_capital)
    peak_eq = cash
    wm = cash
    cooldown = 0
    positions: dict[str, Pos] = {}
    rows = []

    for dt in all_dates:
        for sym in list(positions):
            pos = positions[sym]
            if dt <= pos.entry_date or dt not in frames[sym].index:
                continue
            r = frames[sym].loc[dt]
            pc = float(prev_c[sym].loc[dt]) if pd.notna(prev_c[sym].loc[dt]) else float(r["open"])
            lim_dn = pc * (1.0 - _limit_pct_for_date(sym, pos.asset_type, dt))
            locked_dn = float(r["open"]) <= lim_dn * 1.002 and float(r["high"]) <= lim_dn * 1.002
            stop_px = pos.entry_price * (1.0 - pos.stop_pct)
            raw_ex = min(float(r["open"]), stop_px) if float(r["low"]) <= stop_px else (float(r["open"]) if int(prev_s[sym].loc[dt]) == -1 else None)
            if raw_ex is not None and not locked_dn:
                ex = raw_ex * (1.0 - fee_cfg.slippage_rate)
                sf = _calc_fee(ex * pos.shares, True, fee_cfg, True)
                cash += ex * pos.shares - sf
                del positions[sym]

        mv_open = sum(p.shares * float(frames[s].loc[dt]["open"] if dt in frames[s].index else p.entry_price) for s, p in positions.items())
        eq_open = cash + mv_open
        peak_eq = max(peak_eq, eq_open)
        wm = max(wm, eq_open)
        if cooldown > 0:
            cooldown -= 1
            if cooldown == 0:
                wm = eq_open
        elif (wm - eq_open) / wm >= DD_HALT_PCT:
            cooldown = 20

        if cooldown == 0:
            mult = 0.5 if (peak_eq - eq_open) / peak_eq >= DD_REDUCE_PCT else 1.0
            for sym in sorted(frames):
                if sym in positions or dt not in frames[sym].index or int(prev_s[sym].loc[dt]) != 1:
                    continue
                r = frames[sym].loc[dt]
                pc = float(prev_c[sym].loc[dt]) if pd.notna(prev_c[sym].loc[dt]) else float(r["open"])
                lim_up = pc * (1.0 + _limit_pct_for_date(sym, "etf", dt))
                if float(r["open"]) >= lim_up * 0.998 and float(r["low"]) >= lim_up * 0.998:
                    continue
                prof = PROFILES[profile_for_symbol(sym, "etf")]
                ep = float(r["open"]) * (1.0 + fee_cfg.slippage_rate)
                tc = min((eq_open * prof.max_account_risk_pct) / (prof.stop_loss_pct + GAP_BUFFER_PCT),
                         eq_open * prof.max_position_pct, max(eq_open * MAX_TOTAL_EXPOSURE_PCT - mv_open, 0.0), cash * 0.99) * mult
                qty = floor(tc / (ep * 100)) * 100
                if qty >= 100:
                    bf = _calc_fee(ep * qty, False, fee_cfg, True)
                    if ep * qty + bf <= cash:
                        cash -= ep * qty + bf
                        mv_open += ep * qty
                        positions[sym] = Pos(sym, "etf", qty, ep, dt, bf, prof.stop_loss_pct, True)

        mv_c = sum(p.shares * float(frames[s].loc[dt]["close"] if dt in frames[s].index else frames[s].loc[:dt]["close"].iloc[-1]) for s, p in positions.items())
        eq_c = cash + mv_c
        peak_eq = max(peak_eq, eq_c)
        rows.append({"date": dt, "equity": eq_c})
    return pd.DataFrame(rows)


def _metrics(eq: pd.Series, initial_capital: float = 500_000.0) -> dict:
    ret = eq.pct_change().dropna()
    final_e = float(eq.iloc[-1])
    years = max(len(eq) / 243.0, 1.0)
    cagr = ((final_e / initial_capital) ** (1.0 / years) - 1.0) * 100.0
    dd = float(abs((eq / eq.cummax() - 1.0).min()) * 100.0)
    sharpe = float(ret.mean() / ret.std() * np.sqrt(243.0)) if ret.std() > 0 else 0.0
    calmar = cagr / dd if dd > 0 else 0.0
    yr_df = pd.DataFrame({"eq": eq, "y": eq.index.strftime("%Y")})
    yr_rets = {}
    prev_e = initial_capital
    for y, g in yr_df.groupby("y"):
        end_e = float(g["eq"].iloc[-1])
        yr_rets[y] = round((end_e / prev_e - 1.0) * 100.0, 2)
        prev_e = end_e
    return {
        "final_equity": round(final_e, 2),
        "total_return_pct": round((final_e / initial_capital - 1.0) * 100.0, 2),
        "cagr_pct": round(cagr, 2),
        "max_drawdown_pct": round(dd, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "yearly_returns_pct": yr_rets,
    }


def run_multi_strategy_comparison(initial_capital: float = 500_000.0) -> dict:
    vb_df = _run_single_strategy_curve(volume_breakout_pullback_signals, initial_capital=initial_capital).rename(columns={"equity": "equity_vb"})
    vcp_df = _run_single_strategy_curve(vcp_breakout_signals, initial_capital=initial_capital).rename(columns={"equity": "equity_vcp"})
    rot_res = run_etf_rotation_backtest(initial_capital=initial_capital, target_ann_vol=0.10)
    rot_df = rot_res["equity_curve"][["date", "equity"]].rename(columns={"equity": "equity_rot"})

    m = vb_df.merge(vcp_df, on="date").merge(rot_df, on="date").sort_values("date")
    m.index = pd.to_datetime(m["date"])

    r_vb = m["equity_vb"].pct_change().fillna(0.0)
    r_vcp = m["equity_vcp"].pct_change().fillna(0.0)
    r_rot = m["equity_rot"].pct_change().fillna(0.0)
    corrs = {
        "vb_vs_vcp": round(float(r_vb.corr(r_vcp)), 3),
        "vb_vs_rot": round(float(r_vb.corr(r_rot)), 3),
        "vcp_vs_rot": round(float(r_vcp.corr(r_rot)), 3),
    }

    # 3-sleeve allocation: 25% volume_breakout + 25% vcp_breakout + 50% vol-targeted etf_rotation
    eq_blend = (
        initial_capital * 0.25 * (m["equity_vb"] / initial_capital)
        + initial_capital * 0.25 * (m["equity_vcp"] / initial_capital)
        + initial_capital * 0.50 * (m["equity_rot"] / initial_capital)
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_html = REPORT_DIR / "portfolio_10y_500k_multi_strategy.html"
    bench_df, _ = load_and_verify_daily("000300", "index", "2016-01-01", "2026-12-25", verify=False)
    bench_ret = None
    if bench_df is not None and not bench_df.empty:
        b = bench_df.copy()
        b["date"] = pd.to_datetime(b["date"])
        bench_ret = b.set_index("date")["close"].astype(float).pct_change().dropna()
        bench_ret.name = "CSI300"

    blend_ret = eq_blend.pct_change().dropna()
    blend_ret.name = "MultiStrat_25_25_50"
    qs.reports.html(blend_ret, benchmark=bench_ret, output=str(out_html), title="10Y 500k 3-Sleeve Multi-Strategy Portfolio (VB + VCP + Vol-Targeted ETF Rotation)")

    return {
        "sleeve_daily_correlations": corrs,
        "volume_breakout_only": _metrics(m["equity_vb"], initial_capital),
        "vcp_breakout_only": _metrics(m["equity_vcp"], initial_capital),
        "etf_rotation_only": _metrics(m["equity_rot"], initial_capital),
        "blend_25_25_50": _metrics(eq_blend, initial_capital),
        "html_report": str(out_html),
    }


if __name__ == "__main__":
    print(json.dumps(run_multi_strategy_comparison(), ensure_ascii=False, indent=2))
