"""System-level circuit breaker (REDUCE_ONLY mode), daily loss cap & multi-strategy conflict arbitrator."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from enum import Enum

from audit.log import AuditLedger
from config.settings import DD_HALT_PCT
from execution.oms import SignalEvent


class SystemRiskMode(str, Enum):
    NORMAL = "NORMAL"
    REDUCE_ONLY = "REDUCE_ONLY"  # Data anomaly, daily loss cap, or portfolio DD breach: SELL allowed, BUY blocked


@dataclass(frozen=True)
class GuardStatus:
    mode: SystemRiskMode
    reasons: list[str]


class SystemGuard:
    """Enforces system-level survival rules before any individual trade check."""

    def __init__(self, max_daily_loss_pct: float = 3.0, max_drawdown_pct: float = DD_HALT_PCT * 100.0) -> None:
        self.max_daily_loss_pct = float(max_daily_loss_pct)
        self.max_drawdown_pct = float(max_drawdown_pct)

    def evaluate(
        self,
        data_verified: bool,
        data_stale: bool,
        daily_return_pct: float,
        account_drawdown_pct: float,
        audit: AuditLedger | None = None,
    ) -> GuardStatus:
        reasons: list[str] = []
        if not data_verified:
            reasons.append("数据源未通过双源交叉验证 → 切入只减仓模式(REDUCE_ONLY)")
        if data_stale:
            reasons.append("行情数据过期 → 切入只减仓模式(REDUCE_ONLY)")
        if daily_return_pct <= -self.max_daily_loss_pct:
            reasons.append(f"单日亏损 {daily_return_pct:.2f}% 触及 -{self.max_daily_loss_pct:.1f}% 熔断线 → 只减仓模式")
        if abs(account_drawdown_pct) >= self.max_drawdown_pct:
            reasons.append(f"账户回撤 {abs(account_drawdown_pct):.2f}% ≥ {self.max_drawdown_pct:.1f}% → 只减仓模式")

        mode = SystemRiskMode.REDUCE_ONLY if reasons else SystemRiskMode.NORMAL
        if mode == SystemRiskMode.REDUCE_ONLY and audit is not None:
            audit.append("CIRCUIT_BREAKER", {"mode": mode.value, "reasons": reasons})
        return GuardStatus(mode=mode, reasons=reasons)


def arbitrate_signals(signals: list[SignalEvent], audit: AuditLedger | None = None) -> list[SignalEvent]:
    """
    Deterministic multi-strategy conflict resolver for same-symbol same-bar signals:
      1. SELL always overrides BUY (safety & exit precedence).
      2. Among multiple BUY signals, prefer validated strategy > higher priority > lexicographical name.
    """
    by_sym: dict[str, list[SignalEvent]] = defaultdict(list)
    for sig in signals:
        by_sym[sig.symbol].append(sig)

    resolved: list[SignalEvent] = []
    for sym, group in sorted(by_sym.items()):
        if len(group) == 1:
            resolved.append(group[0])
            continue
        sells = [s for s in group if s.side == "SELL"]
        if sells:
            winner = sorted(sells, key=lambda s: (-s.priority, s.strategy_name))[0]
            rule = "SELL_OVERRIDES_BUY"
        else:
            winner = sorted(group, key=lambda s: (not s.validated, -s.priority, s.strategy_name))[0]
            rule = "HIGHEST_VALIDATED_BUY"
        resolved.append(winner)
        if audit is not None:
            audit.append(
                "CONFLICT_ARBITRATION",
                {
                    "symbol": sym,
                    "candidates": [{"strategy": s.strategy_name, "side": s.side, "validated": s.validated} for s in group],
                    "winner": {"strategy": winner.strategy_name, "side": winner.side},
                    "rule": rule,
                },
            )
    return resolved
