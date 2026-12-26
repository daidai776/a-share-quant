"""A-share compliant event-driven backtest engine (T+1, limit-up/down, fees, hard stop)."""

from __future__ import annotations

from dataclasses import dataclass
from math import floor
import numpy as np
import pandas as pd

from config.settings import AssetProfile, DEFAULT_INITIAL_CAPITAL, FeeConfig, LIVE_TRADING_ENABLED


@dataclass
class TradeRecord:
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    shares: int
    gross_pnl: float
    net_pnl: float
    return_pct: float
    holding_days: int
    exit_reason: str  # "signal" | "hard_stop" | "end_of_test"


@dataclass
class BacktestResult:
    strategy_name: str
    symbol: str
    start_date: str
    end_date: str
    initial_capital: float
    final_equity: float
    total_return_pct: float
    annualized_return_pct: float
    max_drawdown_pct: float
    calmar_ratio: float
    win_rate_pct: float
    profit_loss_ratio: float
    expectancy_rmb: float
    trade_count: int
    avg_holding_days: float
    total_fees_rmb: float
    equity_curve: pd.DataFrame
    trades: list[TradeRecord]


def _calc_fee(notional: float, is_sell: bool, fee_cfg: FeeConfig, stamp_exempt: bool) -> float:
    commission = max(notional * fee_cfg.commission_rate, fee_cfg.min_commission)
    transfer = notional * fee_cfg.transfer_fee_rate
    stamp = (notional * fee_cfg.stamp_duty_rate) if (is_sell and not stamp_exempt) else 0.0
    return commission + transfer + stamp


def _is_limit_up_blocked(row: pd.Series, prev_close: float, limit_pct: float) -> bool:
    if prev_close <= 0:
        return False
    limit_price = prev_close * (1.0 + limit_pct)
    # One-word limit-up or opening right at limit-up
    return float(row["open"]) >= limit_price * 0.998 and float(row["low"]) >= limit_price * 0.998


def _is_limit_down_blocked(row: pd.Series, prev_close: float, limit_pct: float) -> bool:
    if prev_close <= 0:
        return False
    limit_price = prev_close * (1.0 - limit_pct)
    return float(row["open"]) <= limit_price * 1.002 and float(row["high"]) <= limit_price * 1.002


def run_backtest(
    df: pd.DataFrame,
    signals: pd.Series,
    profile: AssetProfile,
    strategy_name: str,
    symbol: str,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    fee_cfg: FeeConfig | None = None,
) -> BacktestResult:
    """
    Execute A-share compliant backtest.
    `signals` must be aligned with `df.index` containing:
      1 = buy signal (evaluated at bar t close, executed at bar t+1 open)
     -1 = sell signal (evaluated at bar t close, executed at bar t+1 open)
      0 = hold / no action
    """
    if LIVE_TRADING_ENABLED:
        raise RuntimeError("Safety violation: LIVE_TRADING_ENABLED must remain False.")

    fee_cfg = fee_cfg or FeeConfig()
    data = df.reset_index(drop=True).copy()
    sig = signals.reset_index(drop=True).fillna(0).astype(int)

    cash = float(initial_capital)
    shares = 0
    entry_price = 0.0
    entry_date = ""
    entry_idx = -1
    buy_fee_paid = 0.0
    total_fees = 0.0

    trades: list[TradeRecord] = []
    equity_rows: list[dict] = []

    for i in range(len(data)):
        row = data.iloc[i]
        date_str = str(row["date"])
        prev_close = float(data.iloc[i - 1]["close"]) if i > 0 else float(row["open"])
        prev_sig = int(sig.iloc[i - 1]) if i > 0 else 0

        # 1. Check hard stop-loss on existing position (T+1 compliant: cannot sell on entry day)
        sold_today = False
        if shares > 0 and i > entry_idx:
            stop_price = entry_price * (1.0 - profile.stop_loss_pct)
            if float(row["low"]) <= stop_price and not _is_limit_down_blocked(row, prev_close, profile.limit_pct):
                raw_exit = min(float(row["open"]), stop_price)
                exec_exit = raw_exit * (1.0 - fee_cfg.slippage_rate)
                notional = exec_exit * shares
                sell_fee = _calc_fee(notional, True, fee_cfg, profile.stamp_duty_exempt)
                total_fees += sell_fee
                cash += notional - sell_fee
                gross_pnl = (exec_exit - entry_price) * shares
                net_pnl = gross_pnl - buy_fee_paid - sell_fee
                trades.append(
                    TradeRecord(
                        entry_date=entry_date,
                        exit_date=date_str,
                        entry_price=entry_price,
                        exit_price=exec_exit,
                        shares=shares,
                        gross_pnl=gross_pnl,
                        net_pnl=net_pnl,
                        return_pct=net_pnl / (entry_price * shares),
                        holding_days=i - entry_idx,
                        exit_reason="hard_stop",
                    )
                )
                shares = 0
                sold_today = True

        # 2. Execute prior bar's sell signal at today's open (if T+1 satisfied)
        if not sold_today and shares > 0 and i > entry_idx and prev_sig == -1:
            if not _is_limit_down_blocked(row, prev_close, profile.limit_pct):
                exec_exit = float(row["open"]) * (1.0 - fee_cfg.slippage_rate)
                notional = exec_exit * shares
                sell_fee = _calc_fee(notional, True, fee_cfg, profile.stamp_duty_exempt)
                total_fees += sell_fee
                cash += notional - sell_fee
                gross_pnl = (exec_exit - entry_price) * shares
                net_pnl = gross_pnl - buy_fee_paid - sell_fee
                trades.append(
                    TradeRecord(
                        entry_date=entry_date,
                        exit_date=date_str,
                        entry_price=entry_price,
                        exit_price=exec_exit,
                        shares=shares,
                        gross_pnl=gross_pnl,
                        net_pnl=net_pnl,
                        return_pct=net_pnl / (entry_price * shares),
                        holding_days=i - entry_idx,
                        exit_reason="signal",
                    )
                )
                shares = 0
                sold_today = True

        # 3. Execute prior bar's buy signal at today's open
        if not sold_today and shares == 0 and prev_sig == 1:
            if not _is_limit_up_blocked(row, prev_close, profile.limit_pct):
                exec_entry = float(row["open"]) * (1.0 + fee_cfg.slippage_rate)
                # Account-risk budgeted sizing + max_position_pct cap
                current_equity = cash
                risk_based_cap = (current_equity * profile.max_account_risk_pct) / profile.stop_loss_pct
                pos_cap = current_equity * profile.max_position_pct
                target_cash = min(risk_based_cap, pos_cap, cash * 0.99)
                lot = profile.lot_size
                qty = floor(target_cash / (exec_entry * lot)) * lot
                if qty >= lot:
                    notional = exec_entry * qty
                    buy_fee = _calc_fee(notional, False, fee_cfg, profile.stamp_duty_exempt)
                    if notional + buy_fee <= cash:
                        cash -= notional + buy_fee
                        total_fees += buy_fee
                        buy_fee_paid = buy_fee
                        shares = qty
                        entry_price = exec_entry
                        entry_date = date_str
                        entry_idx = i

        close_equity = cash + shares * float(row["close"])
        equity_rows.append({"date": date_str, "equity": close_equity, "cash": cash, "shares": shares})

    # Mark-to-market close at end of test if still holding
    if shares > 0:
        last_row = data.iloc[-1]
        exec_exit = float(last_row["close"])
        notional = exec_exit * shares
        sell_fee = _calc_fee(notional, True, fee_cfg, profile.stamp_duty_exempt)
        total_fees += sell_fee
        cash += notional - sell_fee
        gross_pnl = (exec_exit - entry_price) * shares
        net_pnl = gross_pnl - buy_fee_paid - sell_fee
        trades.append(
            TradeRecord(
                entry_date=entry_date,
                exit_date=str(last_row["date"]),
                entry_price=entry_price,
                exit_price=exec_exit,
                shares=shares,
                gross_pnl=gross_pnl,
                net_pnl=net_pnl,
                return_pct=net_pnl / (entry_price * shares),
                holding_days=(len(data) - 1) - entry_idx,
                exit_reason="end_of_test",
            )
        )
        shares = 0
        equity_rows[-1]["equity"] = cash

    eq_df = pd.DataFrame(equity_rows)
    eq_df["cum_max"] = eq_df["equity"].cummax()
    eq_df["drawdown"] = (eq_df["equity"] - eq_df["cum_max"]) / eq_df["cum_max"]

    final_equity = float(eq_df["equity"].iloc[-1])
    total_return = (final_equity - initial_capital) / initial_capital
    n_days = max(len(data), 1)
    years = n_days / 252.0
    ann_return = ((final_equity / initial_capital) ** (1.0 / years) - 1.0) if years > 0 else 0.0
    max_dd = float(abs(eq_df["drawdown"].min()))
    calmar = (ann_return / max_dd) if max_dd > 0 else 0.0

    wins = [t.net_pnl for t in trades if t.net_pnl > 0]
    losses = [abs(t.net_pnl) for t in trades if t.net_pnl <= 0]
    win_rate = (len(wins) / len(trades)) if trades else 0.0
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0
    pl_ratio = (avg_win / avg_loss) if avg_loss > 0 else (float("inf") if avg_win > 0 else 0.0)
    expectancy = float(np.mean([t.net_pnl for t in trades])) if trades else 0.0
    avg_hold = float(np.mean([t.holding_days for t in trades])) if trades else 0.0

    return BacktestResult(
        strategy_name=strategy_name,
        symbol=symbol,
        start_date=str(data["date"].iloc[0]),
        end_date=str(data["date"].iloc[-1]),
        initial_capital=initial_capital,
        final_equity=final_equity,
        total_return_pct=total_return * 100.0,
        annualized_return_pct=ann_return * 100.0,
        max_drawdown_pct=max_dd * 100.0,
        calmar_ratio=calmar,
        win_rate_pct=win_rate * 100.0,
        profit_loss_ratio=pl_ratio,
        expectancy_rmb=expectancy,
        trade_count=len(trades),
        avg_holding_days=avg_hold,
        total_fees_rmb=total_fees,
        equity_curve=eq_df,
        trades=trades,
    )
