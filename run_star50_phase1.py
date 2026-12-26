"""Phase 1 Runner: STAR 50 data verification, in/out-of-sample backtest, and 100k paper ledger."""

from __future__ import annotations

from datetime import datetime, timedelta

from backtest.engine import BacktestResult, run_backtest
from backtest.strategies import trend_momentum_signals, volume_breakout_pullback_signals
from config.settings import DEFAULT_INITIAL_CAPITAL, LIVE_TRADING_ENABLED, PROFILES
from data.provenance import load_and_verify_daily
from paper.ledger import PaperLedger


def _print_result(label: str, res: BacktestResult) -> None:
    print(f"\n[{label}] {res.strategy_name} | {res.symbol} ({res.start_date} ~ {res.end_date})")
    print(
        f"  Final Equity : {res.final_equity:,.2f} RMB | Total Return: {res.total_return_pct:+.2f}% "
        f"| Ann Return: {res.annualized_return_pct:+.2f}%"
    )
    print(
        f"  Max Drawdown : {res.max_drawdown_pct:.2f}% | Calmar: {res.calmar_ratio:.2f} "
        f"| Trades: {res.trade_count} | Avg Hold: {res.avg_holding_days:.1f}d"
    )
    print(
        f"  Win Rate     : {res.win_rate_pct:.1f}% | P/L Ratio: {res.profit_loss_ratio:.2f} "
        f"| Expectancy: {res.expectancy_rmb:+.2f} RMB | Fees: {res.total_fees_rmb:.2f} RMB"
    )


def main() -> None:
    assert not LIVE_TRADING_ENABLED, "Live trading must stay disabled."

    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=365 * 4)).strftime("%Y-%m-%d")
    symbol = "588000"  # 华夏上证科创板50成份ETF
    profile = PROFILES["star50_etf"]

    print(f"=== Phase 1: STAR 50 ETF ({symbol}) Verification & Backtest Sandbox ===")
    df, prov = load_and_verify_daily(symbol=symbol, asset_type="etf", start_date=start_date, end_date=end_date, adjust="qfq")

    print("\n--- Data Provenance ---")
    for k, v in prov.to_dict().items():
        print(f"  {k}: {v}")

    split_idx = int(len(df) * 0.7)
    df_is = df.iloc[:split_idx].reset_index(drop=True)
    df_oos = df.iloc[split_idx:].reset_index(drop=True)

    for strat_name, sig_fn in [
        ("TrendMomentum(10/30/60)", trend_momentum_signals),
        ("VolumeBreakout(20d)", volume_breakout_pullback_signals),
    ]:
        sig_is = sig_fn(df_is)
        res_is = run_backtest(df_is, sig_is, profile, strat_name, symbol, initial_capital=DEFAULT_INITIAL_CAPITAL)
        _print_result("IN-SAMPLE 70%", res_is)

        sig_oos = sig_fn(df_oos)
        res_oos = run_backtest(df_oos, sig_oos, profile, strat_name, symbol, initial_capital=DEFAULT_INITIAL_CAPITAL)
        _print_result("OUT-OF-SAMPLE 30%", res_oos)

    ledger = PaperLedger(initial_capital=DEFAULT_INITIAL_CAPITAL)
    summary = ledger.get_summary()
    print("\n--- 100k RMB Paper Trading Ledger Status ---")
    print(f"  Initial Capital : {summary['initial_capital']:,.2f} RMB")
    print(f"  Available Cash  : {summary['cash']:,.2f} RMB ({summary['cash_ratio_pct']:.1f}%)")
    print(f"  Open Positions  : {len(summary['open_positions'])}")
    print(f"  Closed Trades   : {summary['closed_trades']}")


if __name__ == "__main__":
    main()
