"""Unified Backtest & Paper Trading Pipeline: single code path for Strategy -> Guard -> Risk -> OMS -> Adapter -> Audit."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np
import pandas as pd

from audit.log import AuditLedger
from backtest.strategies import DEFAULT_PARAMS, STRATEGY_REGISTRY
from config.settings import DEFAULT_INITIAL_CAPITAL, PROFILES, profile_for_symbol
from execution.oms import BarEvent, ExecutionAdapter, OrderManager, OrderState, PaperExecutionAdapter, SignalEvent
from risk.gate import evaluate_entry
from risk.system_guard import SystemGuard, SystemRiskMode, arbitrate_signals


class BaseStrategy(ABC):
    name: str
    validated: bool = False
    priority: int = 1

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """Return Series of {1, -1, 0} aligned to df.index (evaluated at bar close, executed next bar open)."""


class RegistryStrategy(BaseStrategy):
    def __init__(self, strategy_key: str, validated: bool = False, priority: int = 1) -> None:
        self.name = strategy_key
        self.validated = validated
        self.priority = priority
        self._fn, _ = STRATEGY_REGISTRY[strategy_key]
        self._params = DEFAULT_PARAMS[strategy_key]

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        return self._fn(df, **self._params)


@dataclass
class ReplaySummary:
    symbol: str
    strategies: list[str]
    bars: int
    initial_capital: float
    final_equity: float
    total_return_pct: float
    max_drawdown_pct: float
    orders_created: int
    orders_filled: int
    orders_risk_rejected: int
    orders_broker_rejected: int
    total_fees_rmb: float
    avg_slippage_vs_signal_bps: float
    audit_chain_valid: bool
    risk_before_submit_valid: bool


def run_unified_replay(
    df: pd.DataFrame,
    symbol: str,
    asset_type: str,
    strategies: list[BaseStrategy],
    audit: AuditLedger,
    adapter: ExecutionAdapter | None = None,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    data_verified: bool = True,
    data_stale: bool = False,
    deterministic_delay_bars: int = 1,
) -> ReplaySummary:
    """
    Deterministic event-driven replay sharing the exact OMS, RiskGate, SystemGuard, and AuditLedger
    code path used for paper trading. `deterministic_delay_bars >= 1` enforces zero look-ahead.
    """
    if deterministic_delay_bars < 1:
        raise ValueError("deterministic_delay_bars must be >= 1 to prevent look-ahead bias.")

    adapter = adapter or PaperExecutionAdapter()
    oms = OrderManager(audit)
    guard = SystemGuard()
    profile = PROFILES[profile_for_symbol(symbol, asset_type)]
    data = df.reset_index(drop=True).copy()

    sig_matrix = {s.name: s.generate_signals(data).fillna(0).astype(int) for s in strategies}
    strat_map = {s.name: s for s in strategies}

    cash = float(initial_capital)
    shares = 0
    entry_price = 0.0
    entry_idx = -1
    peak_equity = cash
    prev_equity = cash
    equities: list[float] = []
    slip_bps_list: list[float] = []
    total_fees = 0.0

    for i in range(len(data)):
        row = data.iloc[i]
        prev_close = float(data.iloc[i - 1]["close"]) if i > 0 else float(row["open"])
        bar = BarEvent(
            symbol=symbol, asset_type=asset_type, date=str(row["date"]),
            open=float(row["open"]), high=float(row["high"]), low=float(row["low"]),
            close=float(row["close"]), prev_close=prev_close,
            volume=float(row["volume"]), amount=float(row["amount"]),
        )

        # Build signals from bar (i - deterministic_delay_bars) so execution strictly occurs after delay
        raw_signals: list[SignalEvent] = []
        if shares > 0 and i > entry_idx and bar.low <= entry_price * (1.0 - profile.stop_loss_pct):
            raw_signals.append(
                SignalEvent(symbol, asset_type, bar.date, "SELL", "hard_stop_loss", bar.open, priority=99, reason="Hard stop breached", validated=True)
            )
        src_idx = i - deterministic_delay_bars
        if src_idx >= 0:
            src_close = float(data.iloc[src_idx]["close"])
            for sname, sseries in sig_matrix.items():
                val = int(sseries.iloc[src_idx])
                if val == 1:
                    raw_signals.append(SignalEvent(symbol, asset_type, bar.date, "BUY", sname, src_close, priority=strat_map[sname].priority, validated=strat_map[sname].validated))
                elif val == -1:
                    raw_signals.append(SignalEvent(symbol, asset_type, bar.date, "SELL", sname, src_close, priority=strat_map[sname].priority, validated=strat_map[sname].validated))

        resolved = arbitrate_signals(raw_signals, audit=audit)
        equity_open = cash + shares * bar.open
        peak_equity = max(peak_equity, equity_open)
        dd_pct = (equity_open - peak_equity) / peak_equity * 100.0 if peak_equity > 0 else 0.0
        daily_ret_pct = (equity_open - prev_equity) / prev_equity * 100.0 if prev_equity > 0 else 0.0

        guard_status = guard.evaluate(data_verified, data_stale, daily_ret_pct, dd_pct, audit=audit)

        for sig in resolved:
            if sig.side == "SELL" and shares > 0 and i > entry_idx:
                order = oms.create_order(symbol, asset_type, "SELL", shares, bar.open, sig.signal_price, sig.strategy_name, bar.date)
                oms.record_risk_decision(order.order_id, True, "Exit/reduce order approved")
                for rep in adapter.submit_order(order, bar):
                    oms.apply_report(rep)
                if order.filled_qty > 0:
                    cash += order.filled_qty * order.avg_fill_price - order.total_fee
                    total_fees += order.total_fee
                    shares -= order.filled_qty
                    if sig.signal_price > 0:
                        slip_bps_list.append((order.avg_fill_price - sig.signal_price) / sig.signal_price * 10_000)

            elif sig.side == "BUY" and shares == 0:
                ledger_view = {
                    "total_equity": equity_open, "cash": cash, "market_value": 0.0,
                    "drawdown_pct": dd_pct, "sector_weights_pct": {}, "open_positions": [],
                }
                gate = evaluate_entry(ledger_view, symbol, bar.open, profile, sector="replay")
                qty = max(gate.allowed_shares, profile.lot_size)
                order = oms.create_order(symbol, asset_type, "BUY", qty, bar.open, sig.signal_price, sig.strategy_name, bar.date)

                if guard_status.mode == SystemRiskMode.REDUCE_ONLY:
                    oms.record_risk_decision(order.order_id, False, "; ".join(guard_status.reasons))
                elif not gate.ok:
                    oms.record_risk_decision(order.order_id, False, "; ".join(gate.violations), gate.details)
                else:
                    oms.record_risk_decision(order.order_id, True, "Passed SystemGuard + RiskGate", gate.details)
                    for rep in adapter.submit_order(order, bar):
                        oms.apply_report(rep)
                    if order.filled_qty > 0:
                        cash -= order.filled_qty * order.avg_fill_price + order.total_fee
                        total_fees += order.total_fee
                        shares = order.filled_qty
                        entry_price = order.avg_fill_price
                        entry_idx = i
                        if sig.signal_price > 0:
                            slip_bps_list.append((order.avg_fill_price - sig.signal_price) / sig.signal_price * 10_000)

        eq_close = cash + shares * bar.close
        peak_equity = max(peak_equity, eq_close)
        prev_equity = eq_close
        equities.append(eq_close)

    eq_ser = pd.Series(equities)
    max_dd = float(abs(((eq_ser - eq_ser.cummax()) / eq_ser.cummax()).min()) * 100.0) if not eq_ser.empty else 0.0
    final_eq = float(eq_ser.iloc[-1]) if not eq_ser.empty else initial_capital

    orders = list(oms.orders.values())
    chain_ok, _ = audit.verify_chain()
    risk_ok, _ = audit.verify_risk_before_submit()

    return ReplaySummary(
        symbol=symbol,
        strategies=[s.name for s in strategies],
        bars=len(data),
        initial_capital=initial_capital,
        final_equity=round(final_eq, 2),
        total_return_pct=round((final_eq / initial_capital - 1.0) * 100.0, 2),
        max_drawdown_pct=round(max_dd, 2),
        orders_created=len(orders),
        orders_filled=sum(1 for o in orders if o.filled_qty > 0),
        orders_risk_rejected=sum(1 for o in orders if o.state == OrderState.RISK_REJECTED),
        orders_broker_rejected=sum(1 for o in orders if o.state == OrderState.REJECTED),
        total_fees_rmb=round(total_fees, 2),
        avg_slippage_vs_signal_bps=round(float(np.mean(slip_bps_list)), 1) if slip_bps_list else 0.0,
        audit_chain_valid=chain_ok,
        risk_before_submit_valid=risk_ok,
    )
