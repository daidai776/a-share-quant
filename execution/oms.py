"""Order Management System (OMS) state machine & pluggable ExecutionAdapter interface.

Strict rule: local code may NEVER advance an order straight to FILLED without passing through
PENDING_RISK -> PENDING_SUBMIT -> SUBMITTED and receiving an explicit ExecutionReport from the adapter.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal
import uuid

from audit.log import AuditLedger
from config.settings import FeeConfig, LIVE_TRADING_ENABLED, PROFILES, profile_for_symbol


class OrderState(str, Enum):
    CREATED = "CREATED"
    PENDING_RISK = "PENDING_RISK"
    RISK_REJECTED = "RISK_REJECTED"
    PENDING_SUBMIT = "PENDING_SUBMIT"
    SUBMITTED = "SUBMITTED"
    PARTIAL_FILLED = "PARTIAL_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


ALLOWED_TRANSITIONS: dict[OrderState, set[OrderState]] = {
    OrderState.CREATED: {OrderState.PENDING_RISK},
    OrderState.PENDING_RISK: {OrderState.RISK_REJECTED, OrderState.PENDING_SUBMIT},
    OrderState.RISK_REJECTED: set(),
    OrderState.PENDING_SUBMIT: {OrderState.SUBMITTED, OrderState.REJECTED, OrderState.CANCELLED},
    OrderState.SUBMITTED: {OrderState.PARTIAL_FILLED, OrderState.FILLED, OrderState.CANCELLED, OrderState.REJECTED},
    OrderState.PARTIAL_FILLED: {OrderState.PARTIAL_FILLED, OrderState.FILLED, OrderState.CANCELLED},
    OrderState.FILLED: set(),
    OrderState.CANCELLED: set(),
    OrderState.REJECTED: set(),
}


class IllegalOrderTransitionError(RuntimeError):
    """Raised on any attempt to skip OMS states (e.g., bypassing risk or broker ack)."""


@dataclass(frozen=True)
class BarEvent:
    symbol: str
    asset_type: str
    date: str
    open: float
    high: float
    low: float
    close: float
    prev_close: float
    volume: float
    amount: float


@dataclass(frozen=True)
class SignalEvent:
    symbol: str
    asset_type: str
    date: str
    side: Literal["BUY", "SELL"]
    strategy_name: str
    signal_price: float
    priority: int = 1
    reason: str = ""
    validated: bool = False


@dataclass
class Order:
    order_id: str
    symbol: str
    asset_type: str
    side: Literal["BUY", "SELL"]
    quantity: int
    limit_price: float
    signal_price: float
    strategy_name: str
    date: str
    state: OrderState = OrderState.CREATED
    filled_qty: int = 0
    avg_fill_price: float = 0.0
    total_fee: float = 0.0
    reject_reason: str = ""
    broker_order_id: str = ""


@dataclass(frozen=True)
class ExecutionReport:
    order_id: str
    broker_order_id: str
    status: Literal["SUBMITTED", "PARTIAL_FILLED", "FILLED", "CANCELLED", "REJECTED"]
    fill_qty: int = 0
    fill_price: float = 0.0
    fee: float = 0.0
    reason: str = ""


class ExecutionAdapter(ABC):
    """Unified broker/paper/backtest execution adapter interface."""

    @abstractmethod
    def submit_order(self, order: Order, bar: BarEvent) -> list[ExecutionReport]:
        """Submit order and return broker-confirmed execution reports (ack + fill/reject)."""


class PaperExecutionAdapter(ExecutionAdapter):
    """A-share realistic simulated broker: enforces limit-up/down lock, partial fill on thin bars, slippage & fees."""

    def __init__(
        self,
        fee_cfg: FeeConfig | None = None,
        max_bar_participation: float = 0.05,
        impact_bps_per_1pct_vol: float = 5.0,
    ) -> None:
        if LIVE_TRADING_ENABLED:
            raise RuntimeError("Safety violation: LIVE_TRADING_ENABLED must remain False.")
        self.fee_cfg = fee_cfg or FeeConfig()
        self.max_bar_participation = max_bar_participation
        self.impact_bps_per_1pct_vol = impact_bps_per_1pct_vol

    def submit_order(self, order: Order, bar: BarEvent) -> list[ExecutionReport]:
        broker_id = f"SIM-{uuid.uuid4().hex[:8].upper()}"
        reports: list[ExecutionReport] = [ExecutionReport(order.order_id, broker_id, "SUBMITTED")]

        prof = PROFILES[profile_for_symbol(order.symbol, order.asset_type)]
        lim_up = bar.prev_close * (1.0 + prof.limit_pct)
        lim_dn = bar.prev_close * (1.0 - prof.limit_pct)

        if bar.volume <= 0:
            reports.append(ExecutionReport(order.order_id, broker_id, "REJECTED", reason="Suspended / zero volume"))
            return reports
        if order.side == "BUY" and bar.open >= lim_up * 0.998 and bar.low >= lim_up * 0.998:
            reports.append(ExecutionReport(order.order_id, broker_id, "REJECTED", reason="Limit-up locked (cannot buy)"))
            return reports
        if order.side == "SELL" and bar.open <= lim_dn * 1.002 and bar.high <= lim_dn * 1.002:
            reports.append(ExecutionReport(order.order_id, broker_id, "REJECTED", reason="Limit-down locked (cannot sell)"))
            return reports

        # Volume participation cap -> realistic partial fill on illiquid bars
        max_fillable = max(int((bar.volume * self.max_bar_participation) // prof.lot_size) * prof.lot_size, prof.lot_size)
        fill_qty = min(order.quantity, max_fillable)
        part_ratio = fill_qty / max(bar.volume, 1.0)
        impact_rate = (part_ratio * 100.0) * (self.impact_bps_per_1pct_vol / 10_000.0)
        total_slip = self.fee_cfg.slippage_rate + impact_rate

        exec_px = bar.open * (1.0 + total_slip) if order.side == "BUY" else bar.open * (1.0 - total_slip)
        exec_px = round(exec_px, 4)
        notional = exec_px * fill_qty
        comm = max(notional * self.fee_cfg.commission_rate, self.fee_cfg.min_commission)
        transfer = notional * self.fee_cfg.transfer_fee_rate
        stamp = (notional * self.fee_cfg.stamp_duty_rate) if (order.side == "SELL" and not prof.stamp_duty_exempt) else 0.0
        fee = round(comm + transfer + stamp, 2)

        status: Literal["PARTIAL_FILLED", "FILLED"] = "FILLED" if fill_qty == order.quantity else "PARTIAL_FILLED"
        reports.append(ExecutionReport(order.order_id, broker_id, status, fill_qty=fill_qty, fill_price=exec_px, fee=fee))
        if status == "PARTIAL_FILLED":
            reports.append(ExecutionReport(order.order_id, broker_id, "CANCELLED", reason="Unfilled remainder cancelled at close"))
        return reports


class OrderManager:
    """Stateful OMS enforcing strict transitions and logging every transition to AuditLedger."""

    def __init__(self, audit: AuditLedger) -> None:
        self.audit = audit
        self.orders: dict[str, Order] = {}

    def create_order(
        self,
        symbol: str,
        asset_type: str,
        side: Literal["BUY", "SELL"],
        quantity: int,
        limit_price: float,
        signal_price: float,
        strategy_name: str,
        date: str,
    ) -> Order:
        oid = f"ORD-{date.replace('-', '')}-{uuid.uuid4().hex[:6].upper()}"
        order = Order(
            order_id=oid, symbol=symbol, asset_type=asset_type, side=side, quantity=quantity,
            limit_price=limit_price, signal_price=signal_price, strategy_name=strategy_name, date=date,
        )
        self.orders[oid] = order
        self.audit.append("ORDER_CREATED", {"symbol": symbol, "side": side, "qty": quantity, "signal_price": signal_price, "strategy": strategy_name}, order_id=oid)
        self.transition(oid, OrderState.PENDING_RISK, "Entering pre-trade risk gate")
        return order

    def transition(self, order_id: str, to_state: OrderState, reason: str = "") -> Order:
        order = self.orders[order_id]
        if to_state not in ALLOWED_TRANSITIONS[order.state]:
            raise IllegalOrderTransitionError(f"Order {order_id}: illegal transition {order.state.value} -> {to_state.value}")
        prev = order.state
        order.state = to_state
        if to_state in (OrderState.RISK_REJECTED, OrderState.REJECTED):
            order.reject_reason = reason
        self.audit.append("ORDER_STATE", {"from_state": prev.value, "to_state": to_state.value, "reason": reason}, order_id=order_id)
        return order

    def record_risk_decision(self, order_id: str, approved: bool, reason: str = "", details: dict | None = None) -> Order:
        self.audit.append("RISK_CHECK", {"approved": approved, "reason": reason, "details": details or {}}, order_id=order_id)
        return self.transition(order_id, OrderState.PENDING_SUBMIT if approved else OrderState.RISK_REJECTED, reason)

    def apply_report(self, report: ExecutionReport) -> Order:
        order = self.orders[report.order_id]
        if report.broker_order_id:
            order.broker_order_id = report.broker_order_id
        target = OrderState(report.status)
        if report.fill_qty > 0:
            prev_notional = order.avg_fill_price * order.filled_qty
            new_qty = order.filled_qty + report.fill_qty
            order.avg_fill_price = round((prev_notional + report.fill_price * report.fill_qty) / new_qty, 4)
            order.filled_qty = new_qty
            order.total_fee = round(order.total_fee + report.fee, 2)
            slip_bps = round((report.fill_price - order.signal_price) / order.signal_price * 10_000, 1) if order.signal_price > 0 else 0.0
            self.audit.append(
                "FILL",
                {
                    "symbol": order.symbol, "side": order.side, "fill_qty": report.fill_qty,
                    "fill_price": report.fill_price, "signal_price": order.signal_price,
                    "slippage_vs_signal_bps": slip_bps, "fee": report.fee,
                },
                order_id=order.order_id,
            )
        return self.transition(order.order_id, target, report.reason)
