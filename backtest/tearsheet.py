"""Single-asset backtest runner with IS/OOS split, benchmark comparison, and QuantStats HTML tearsheet."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import quantstats as qs

from analysis.regime import load_benchmark
from backtest.engine import BacktestResult, run_backtest
from backtest.strategies import DEFAULT_PARAMS, STRATEGY_REGISTRY
from config.settings import DEFAULT_INITIAL_CAPITAL, PROFILES, REPORT_DIR, profile_for_symbol
from data.provenance import load_and_verify_daily


def _summary_dict(res: BacktestResult) -> dict:
    return {
        "period": f"{res.start_date} ~ {res.end_date}",
        "final_equity": round(res.final_equity, 2),
        "total_return_pct": round(res.total_return_pct, 2),
        "ann_return_pct": round(res.annualized_return_pct, 2),
        "max_drawdown_pct": round(res.max_drawdown_pct, 2),
        "calmar": round(res.calmar_ratio, 2),
        "trades": res.trade_count,
        "win_rate_pct": round(res.win_rate_pct, 1),
        "pl_ratio": round(res.profit_loss_ratio, 2) if res.profit_loss_ratio != float("inf") else "inf",
        "expectancy_rmb": round(res.expectancy_rmb, 2),
        "avg_hold_days": round(res.avg_holding_days, 1),
        "fees_rmb": round(res.total_fees_rmb, 2),
    }


def run_asset_backtest(
    symbol: str,
    asset_type: str = "etf",
    strategy_name: str = "volume_breakout",
    years: int = 5,
    profile_name: str | None = None,
    generate_html: bool = True,
) -> dict:
    if strategy_name not in STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy '{strategy_name}'. Available: {list(STRATEGY_REGISTRY)}")

    profile_name = profile_name or profile_for_symbol(symbol, asset_type)
    profile = PROFILES[profile_name]
    fn, _ = STRATEGY_REGISTRY[strategy_name]
    params = DEFAULT_PARAMS[strategy_name]

    end = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now() - timedelta(days=365 * years)).strftime("%Y-%m-%d")
    df, prov = load_and_verify_daily(symbol, asset_type, start, end, verify=True)

    full_sig = fn(df, **params)
    full_res = run_backtest(df, full_sig, profile, strategy_name, symbol, initial_capital=DEFAULT_INITIAL_CAPITAL)

    split = int(len(df) * 0.7)
    df_is = df.iloc[:split].reset_index(drop=True)
    df_oos = df.iloc[split:].reset_index(drop=True)
    res_is = run_backtest(df_is, fn(df_is, **params), profile, strategy_name, symbol, initial_capital=DEFAULT_INITIAL_CAPITAL)
    res_oos = run_backtest(df_oos, fn(df_oos, **params), profile, strategy_name, symbol, initial_capital=DEFAULT_INITIAL_CAPITAL)

    c = df["close"].astype(float)
    bh_ret = round(float((c.iloc[-1] / c.iloc[0] - 1) * 100), 2)
    bh_dd = round(float(abs((c / c.cummax() - 1).min()) * 100), 2)

    html_path: str | None = None
    if generate_html and len(full_res.equity_curve) >= 30:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        out_file: Path = REPORT_DIR / f"tearsheet_{symbol}_{strategy_name}.html"
        eq = full_res.equity_curve.copy()
        eq["date"] = pd.to_datetime(eq["date"])
        strat_ret = eq.set_index("date")["equity"].pct_change().dropna()
        strat_ret.name = f"{symbol}_{strategy_name}"

        bench_df, _ = load_benchmark(years=years)
        bench_ret = None
        if bench_df is not None and not bench_df.empty:
            b = bench_df.copy()
            b["date"] = pd.to_datetime(b["date"])
            bench_ret = b.set_index("date")["close"].astype(float).pct_change().dropna()
            bench_ret.name = "CSI300"

        qs.reports.html(
            strat_ret,
            benchmark=bench_ret,
            output=str(out_file),
            title=f"{symbol} ({asset_type}) - {strategy_name} Backtest Tearsheet",
        )
        html_path = str(out_file)

    return {
        "symbol": symbol,
        "asset_type": asset_type,
        "profile": profile_name,
        "strategy": strategy_name,
        "params": params,
        "provenance": prov.to_dict(),
        "full": _summary_dict(full_res),
        "in_sample_70pct": _summary_dict(res_is),
        "out_of_sample_30pct": _summary_dict(res_oos),
        "buy_and_hold": {"total_return_pct": bh_ret, "max_drawdown_pct": bh_dd},
        "html_tearsheet": html_path,
    }
