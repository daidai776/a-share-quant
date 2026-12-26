"""Account-level pre-trade risk gate. Every paper entry must pass through here."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import floor

from config.settings import (
    CORR_LIMIT, DD_HALT_PCT, DD_REDUCE_PCT, GAP_BUFFER_PCT, MAX_SECTOR_PCT, MAX_TOTAL_EXPOSURE_PCT, AssetProfile,
)


class RiskViolation(Exception):
    """Raised when a requested paper entry breaches account risk rules."""


@dataclass
class GateResult:
    allowed_shares: int
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.violations and self.allowed_shares > 0


def evaluate_entry(
    summary: dict,
    symbol: str,
    price: float,
    profile: AssetProfile,
    sector: str = "unspecified",
    atr_pct: float | None = None,
    correlations: dict[str, float] | None = None,
    requested_shares: int | None = None,
    size_multiplier: float = 1.0,
) -> GateResult:
    """Compute the largest permitted lot-rounded size and list every rule an entry would break."""
    equity = float(summary["total_equity"])
    cash = float(summary["cash"])
    stop_pct = profile.stop_loss_pct
    viol: list[str] = []
    warn: list[str] = []

    if any(p["symbol"] == symbol for p in summary["open_positions"]):
        viol.append(f"{symbol} 已有持仓；本系统不允许加仓同一标的(先平仓或单独评审)")

    dd = abs(summary.get("drawdown_pct", 0.0)) / 100.0
    if dd >= DD_HALT_PCT:
        viol.append(f"账户回撤 {dd:.1%} ≥ {DD_HALT_PCT:.0%} 熔断线，禁止新开仓")
    risk_budget = equity * profile.max_account_risk_pct
    mult = size_multiplier
    if dd >= DD_REDUCE_PCT:
        mult *= 0.5
        warn.append(f"账户回撤 {dd:.1%} ≥ {DD_REDUCE_PCT:.0%}，新仓风险预算减半")

    # 1. risk-based size (stop distance plus a gap/slippage buffer, so a gap through the stop stays inside budget)
    eff_stop = stop_pct + GAP_BUFFER_PCT
    n_risk = risk_budget / (price * eff_stop)
    # 2. single-position cap
    n_pos = equity * profile.max_position_pct / price
    # 3. total exposure / cash reserve
    exposure_room = max(equity * MAX_TOTAL_EXPOSURE_PCT - float(summary["market_value"]), 0.0)
    n_exp = min(exposure_room, cash * 0.995) / price
    # 4. sector cap
    sector_now = float(summary.get("sector_weights_pct", {}).get(sector, 0.0)) / 100.0 * equity
    n_sec = max(equity * MAX_SECTOR_PCT - sector_now, 0.0) / price
    # 5. correlation penalty
    corr_hit = {k: v for k, v in (correlations or {}).items() if v == v and v >= CORR_LIMIT}
    if corr_hit:
        mult *= 0.5
        warn.append(f"与持仓高度相关(60日相关系数≥{CORR_LIMIT}): {corr_hit}，仓位减半")

    raw = min(n_risk, n_pos, n_exp, n_sec) * mult
    allowed = int(floor(raw / profile.lot_size) * profile.lot_size)
    binding = min(
        {"风险预算": n_risk, "单标的上限": n_pos, "总仓位/现金": n_exp, "行业上限": n_sec}.items(), key=lambda kv: kv[1]
    )[0]

    if atr_pct is not None and stop_pct * 100 < 1.5 * atr_pct:
        warn.append(f"止损距离 {stop_pct:.1%} 不足 1.5×ATR({atr_pct:.2f}%)，容易被正常波动洗出")
    if allowed < profile.lot_size:
        viol.append(f"允许仓位不足一手(约束项: {binding})")
    if requested_shares is not None and requested_shares > allowed:
        viol.append(f"申请 {requested_shares} 股 > 风控允许 {allowed} 股(约束项: {binding})")

    max_loss = allowed * price * eff_stop
    return GateResult(
        allowed_shares=allowed,
        violations=viol,
        warnings=warn,
        details={
            "equity": round(equity, 2), "risk_budget_rmb": round(risk_budget, 2), "effective_stop_pct": round(eff_stop, 4),
            "binding_constraint": binding, "allowed_notional": round(allowed * price, 2),
            "max_loss_at_stop_with_gap_rmb": round(max_loss, 2),
            "max_loss_pct_equity": round(max_loss / equity * 100, 2) if equity else None,
            "shares_by_rule": {"risk": int(n_risk), "position_cap": int(n_pos), "exposure": int(n_exp), "sector": int(n_sec)},
        },
    )
