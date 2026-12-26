"""Tests for institutional layers: OMS state machine, hash-chained AuditLedger, REDUCE_ONLY guard,
multi-strategy arbitration, unified replay determinism, Deflated Sharpe Ratio & Purged Walk-Forward."""

import json
import numpy as np
import pandas as pd
import pytest

from audit.log import AuditLedger
from backtest.stats import deflated_sharpe_ratio, purged_walk_forward_splits
from core.pipeline import RegistryStrategy, run_unified_replay
from execution.oms import IllegalOrderTransitionError, OrderManager, OrderState, SignalEvent
from risk.system_guard import SystemGuard, SystemRiskMode, arbitrate_signals


def _sample_bars(n: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    c = 1.2 * np.exp(np.cumsum(rng.normal(0.001, 0.018, n)))
    o = c * (1 + rng.normal(0, 0.003, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.008, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.008, n)))
    dates = pd.bdate_range("2025-01-02", periods=n).strftime("%Y-%m-%d")
    return pd.DataFrame({
        "date": dates, "open": o, "high": h, "low": l, "close": c,
        "volume": rng.uniform(5e7, 2e8, n), "amount": rng.uniform(6e7, 3e8, n),
    })


def test_audit_chain_integrity_and_tamper_detection(tmp_path):
    log_file = tmp_path / "audit.jsonl"
    audit = AuditLedger(log_file)
    audit.append("SIGNAL", {"symbol": "588000", "side": "BUY"}, order_id="ORD-1")
    audit.append("RISK_CHECK", {"approved": True}, order_id="ORD-1")
    audit.append("ORDER_STATE", {"from_state": "PENDING_SUBMIT", "to_state": "SUBMITTED"}, order_id="ORD-1")

    assert audit.verify_chain()[0] is True
    assert audit.verify_risk_before_submit()[0] is True

    # Tamper one field in line 2 -> hash chain must fail
    lines = log_file.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[1])
    row["payload"]["approved"] = False
    lines[1] = json.dumps(row)
    log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert audit.verify_chain()[0] is False


def test_oms_blocks_illegal_transitions(tmp_path):
    audit = AuditLedger(tmp_path / "oms.jsonl")
    oms = OrderManager(audit)
    order = oms.create_order("588000", "etf", "BUY", 5000, 1.30, 1.30, "volume_breakout", "2026-12-25")
    assert order.state == OrderState.PENDING_RISK

    # Cannot jump directly from PENDING_RISK to SUBMITTED or FILLED
    with pytest.raises(IllegalOrderTransitionError):
        oms.transition(order.order_id, OrderState.SUBMITTED)
    with pytest.raises(IllegalOrderTransitionError):
        oms.transition(order.order_id, OrderState.FILLED)


def test_system_guard_reduce_only_and_conflict_arbitration(tmp_path):
    audit = AuditLedger(tmp_path / "guard.jsonl")
    guard = SystemGuard(max_daily_loss_pct=3.0)

    # Unverified data or daily loss breach triggers REDUCE_ONLY
    st1 = guard.evaluate(data_verified=False, data_stale=False, daily_return_pct=0.0, account_drawdown_pct=0.0, audit=audit)
    assert st1.mode == SystemRiskMode.REDUCE_ONLY
    st2 = guard.evaluate(data_verified=True, data_stale=False, daily_return_pct=-3.5, account_drawdown_pct=-4.0, audit=audit)
    assert st2.mode == SystemRiskMode.REDUCE_ONLY

    # Multi-strategy conflict: SELL overrides BUY; validated BUY overrides unproven BUY
    s_buy = SignalEvent("588000", "etf", "2026-12-25", "BUY", "volume_breakout", 1.3, priority=2, validated=True)
    s_sell = SignalEvent("588000", "etf", "2026-12-25", "SELL", "trend_momentum", 1.3, priority=1, validated=False)
    res_conflict = arbitrate_signals([s_buy, s_sell], audit=audit)
    assert len(res_conflict) == 1 and res_conflict[0].side == "SELL"

    s_buy_unproven = SignalEvent("588000", "etf", "2026-12-25", "BUY", "trend_momentum", 1.3, priority=5, validated=False)
    res_buy = arbitrate_signals([s_buy_unproven, s_buy], audit=audit)
    assert len(res_buy) == 1 and res_buy[0].strategy_name == "volume_breakout"


def test_unified_replay_is_deterministic_and_respects_reduce_only(tmp_path):
    df = _sample_bars(200)
    strats = [RegistryStrategy("volume_breakout", validated=True, priority=2), RegistryStrategy("trend_momentum", validated=False, priority=1)]

    r1 = run_unified_replay(df, "588000", "etf", strats, AuditLedger(tmp_path / "a1.jsonl"), data_verified=True)
    r2 = run_unified_replay(df, "588000", "etf", strats, AuditLedger(tmp_path / "a2.jsonl"), data_verified=True)
    assert r1.final_equity == r2.final_equity
    assert r1.orders_created == r2.orders_created
    assert r1.audit_chain_valid and r1.risk_before_submit_valid

    # Unverified data -> REDUCE_ONLY must block every BUY order at risk gate
    r_bad = run_unified_replay(df, "588000", "etf", strats, AuditLedger(tmp_path / "a3.jsonl"), data_verified=False)
    assert r_bad.orders_filled == 0
    assert r_bad.orders_risk_rejected == r_bad.orders_created


def test_deflated_sharpe_and_purged_walk_forward():
    rng = np.random.default_rng(7)
    r_pos = rng.normal(0.005, 0.01, 200)
    dsr1 = deflated_sharpe_ratio(r_pos, n_trials=1)
    dsr50 = deflated_sharpe_ratio(r_pos, n_trials=50)
    assert 0.0 <= dsr50["dsr_prob"] <= dsr1["dsr_prob"] <= 1.0

    splits = purged_walk_forward_splits(n_bars=600, n_folds=4, train_bars=200, embargo_bars=15)
    assert len(splits) == 4
    for (tr_s, tr_e), (te_s, te_e) in splits:
        assert te_s - tr_e == 15
        assert te_e > te_s


def test_all_a_share_strategies_pass_causality_and_leaker_caught():
    from audit.causality import check_strategy_causality
    from backtest.strategies import DEFAULT_PARAMS, STRATEGY_REGISTRY
    from backtest.stats import strategy_verdict

    df = _sample_bars(220)
    for name, (fn, _) in STRATEGY_REGISTRY.items():
        res = check_strategy_causality(lambda d, f=fn, p=DEFAULT_PARAMS[name]: f(d, **p), df, points=8)
        assert res["passed"] is True and res["max_diff"] == 0.0, f"{name} failed causality: {res}"

    # Deliberately leaking strategy (uses shift(-1) future close) MUST fail
    leaker = lambda d: (d["close"].shift(-1) > d["close"]).astype(int)
    res_leak = check_strategy_causality(leaker, df, points=8)
    assert res_leak["passed"] is False

    # Bear-year stress gate blocks bull-only strategy
    v, msg = strategy_verdict({"n": 100, "mean_pct": 2.0, "mean_ci95_low": 0.5}, 1.0, 0.7, 1.0, 1.0, bear_years_mean=-3.5)
    assert v == "unproven" and "熊市压力年" in msg

