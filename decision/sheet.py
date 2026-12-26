"""Rule-based 10-item trade decision sheet. Qualitative dimensions are never invented: if the AI researcher
has not supplied macro/industry/fundamental notes, the sheet says so explicitly."""

from __future__ import annotations

import math

import pandas as pd

from backtest.strategies import mean_reversion_signals, pullback_in_uptrend_signals, vcp_breakout_signals
from backtest.validate import load_strategy_status
from config.settings import MIN_RR
from risk.gate import evaluate_entry

SETUP_PRIORITY = ["vcp_breakout", "volume_breakout", "pullback_uptrend", "trend_momentum", "mean_reversion"]
HOLDING = {
    "vcp_breakout": "10-30 个交易日(波段)",
    "volume_breakout": "10-30 个交易日(波段)", "pullback_uptrend": "10-25 个交易日(波段)",
    "trend_momentum": "20-60 个交易日(中线趋势)", "mean_reversion": "3-10 个交易日(超跌反弹,短线)",
}
EXIT_RULE = {
    "vcp_breakout": "收盘跌破20日均线",
    "volume_breakout": "收盘跌破20日均线", "pullback_uptrend": "收盘跌破60日均线或低于20日均线3%以上",
    "trend_momentum": "10日均线下穿30日均线", "mean_reversion": "RSI14 回升至50以上",
}
SETUP_CN = {
    "vcp_breakout": "VCP缩量挤压突破",
    "volume_breakout": "放量突破", "pullback_uptrend": "上升趋势缩量回踩",
    "trend_momentum": "均线趋势动量", "mean_reversion": "超卖均值回归",
}


def _f(x, nd=3):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), nd)


def detect_setups(d: pd.DataFrame) -> list[str]:
    last = d.iloc[-1]
    found = []
    if int(vcp_breakout_signals(d).iloc[-1]) == 1:
        found.append("vcp_breakout")
    if int(last["sig_breakout"]) == 1:
        found.append("volume_breakout")
    if int(pullback_in_uptrend_signals(d).iloc[-1]) == 1:
        found.append("pullback_uptrend")
    if int(last["sig_trend"]) == 1:
        found.append("trend_momentum")
    if int(mean_reversion_signals(d).iloc[-1]) == 1:
        found.append("mean_reversion")
    return [s for s in SETUP_PRIORITY if s in found]


def _levels(ctx: dict, setup: str) -> dict:
    d, last, prof = ctx["frame"], ctx["last"], ctx["profile"]
    close, atr, ma20 = float(last["close"]), float(last["atr14"]), float(last["ma20"])
    if setup in ("volume_breakout", "vcp_breakout"):
        zone = (close, close + 0.5 * atr)
    elif setup == "pullback_uptrend":
        zone = (ma20 * 0.99, max(ma20 * 1.02, close))
    else:
        zone = (close - 0.3 * atr, close + 0.3 * atr)
    entry = sum(zone) / 2
    hard = entry * (1 - prof.stop_loss_pct)
    sup = ctx["waves"]["daily"].get("nearest_support")
    structural = (sup - 0.5 * atr) if sup and sup < entry else None
    stop = max(hard, structural) if structural else hard
    atr_stop = entry - 3.0 * atr          # volatility-adaptive: tighter than the 8% cap for calm names
    stop = max(stop, atr_stop)
    stop = max(min(stop, entry - 1.5 * atr), hard)
    cands = [c for c in (ctx["waves"][tf].get("nearest_resistance") for tf in ("daily", "weekly", "monthly")) if c]
    cands.append(float(last["high_60d"]))
    above = sorted({round(c, 4) for c in cands if c > entry * 1.01})
    basis = "结构阻力位"
    if above:
        t1, t2 = above[0], (above[1] if len(above) > 1 else None)
    else:
        t1, t2, basis = entry + 3 * atr, None, "ATR测算(上方无结构阻力,谨慎对待)"
    risk, reward = entry - stop, t1 - entry
    return {
        "entry_zone": (round(zone[0], 4), round(zone[1], 4)), "entry_ref": round(entry, 4), "stop": round(stop, 4),
        "stop_basis": "结构支撑" if structural and stop == structural else ("3×ATR波动率止损" if stop == atr_stop else "硬止损比例"),
        "hard_stop": round(hard, 4), "target1": round(t1, 4), "target2": _f(t2, 4), "target_basis": basis,
        "risk_per_share": round(risk, 4), "rr": round(reward / risk, 2) if risk > 0 else None,
        "stop_vs_atr": round(risk / atr, 2) if atr else None,
    }


def make_decision(ctx: dict, qualitative: dict | None = None) -> dict:
    qualitative = qualitative or {}
    d, last, prof, prov = ctx["frame"], ctx["last"], ctx["profile"], ctx["provenance"]
    status = load_strategy_status().get("strategies", {})
    price = float(last["close"])
    setups = detect_setups(d)
    primary = setups[0] if setups else None
    limit_up = float(last["ret_1d"]) >= prof.limit_pct * 100 * 0.97
    data_ok = prov["cross_verified"] == "true" and not prov["is_stale"]

    # trigger conditions to re-evaluate when there is no setup
    triggers = [
        f"收盘价站上 MA20({_f(last['ma20'])}) 且 MA20 上穿/高于 MA60({_f(last['ma60'])})，并连续 2 日保持",
        f"放量突破 20 日高点 {_f(last['high_20d'])} 且量比>1.3(当前量比 {_f(last['vol_ratio'], 2)})",
    ]
    if ctx["trend_state"] in ("上升趋势", "偏强震荡"):
        triggers.append(f"缩量(量比<0.7)回踩 MA20({_f(last['ma20'])}) ±2% 内企稳")

    levels = gate = None
    if primary:
        levels = _levels(ctx, primary)
        strat_status = status.get(primary, {}).get("verdict", "unvalidated")
        mult = 1.0 if strat_status == "validated" else 0.5
        gate = evaluate_entry(
            ctx["ledger_summary"], ctx["symbol"], levels["entry_ref"], prof, ctx["sector"],
            float(last["atr_pct"]), ctx["correlations_60d"], size_multiplier=mult,
        )
    else:
        strat_status, mult = None, 0.0

    reasons = []
    if not data_ok:
        code, verdict = "WATCH_DATA", "观望(数据不可靠: 未双源验证或已过期)"
    elif not primary:
        code, verdict = "WATCH_NO_SETUP", "观望(没有任何策略信号触发)"
    elif limit_up:
        code, verdict = "WATCH_LIMIT_UP", "观望(当日涨停附近，买不进且追高)"
    elif levels["rr"] is None or levels["rr"] < MIN_RR:
        code, verdict = "WATCH_RR", f"观望(盈亏比 {levels['rr']} < {MIN_RR})"
    elif not gate.ok:
        code, verdict = "WATCH_GATE", "观望(账户风控不允许: " + "; ".join(gate.violations) + ")"
    elif strat_status == "validated":
        code, verdict = "ENTER", "入场候选(策略已通过历史验证, 待红队复核)"
    else:
        code, verdict = "ENTER_PAPER_HALF", "模拟盘试单(策略未经验证→仓位减半, 仅用于积累样本, 待红队复核)"

    nq = "未提供 — 需 AI 研究员联网检索后通过 --notes 补充，系统不会编造"
    l = levels
    shares = gate.allowed_shares if gate else 0
    t1 = int(round(shares * 0.5 / 100) * 100)
    t2 = int(round(shares * 0.3 / 100) * 100)
    sheet = {
        "1_买入逻辑": (f"{SETUP_CN[primary]}信号触发; 趋势={ctx['trend_state']}; 策略状态={strat_status}; "
                    f"相对沪深300 60日超额={ctx['rs_60d_vs_csi300_pct']}%") if primary else "当前无买入逻辑",
        "2_当前市场环境": f"{ctx['regime'].get('regime')} (沪深300 20日{ctx['regime'].get('ret_20d_pct')}%, 60日{ctx['regime'].get('ret_60d_pct')}%); 宏观/政策: " + qualitative.get("macro", nq),
        "3_最有利入场条件": (f"次日开盘/回踩入场区间内成交，且当日不出现跳空低开破 {l['stop']}" if primary else "; ".join(triggers)),
        "4_买入区域及分批": ({
            "入场区": l["entry_zone"], "首批50%": f"{t1}股 于入场区", "第二批30%": f"{t2}股 于回踩区间下沿不破止损，或放量站稳区间上沿",
            "第三批20%": f"{max(shares - t1 - t2, 0)}股 仅在第二批盈利且趋势延续时", "总上限(风控)": f"{shares}股"} if primary and gate and gate.ok else "无(观望)"),
        "5_预期持有周期": HOLDING.get(primary, "不适用(观望)") if primary else "不适用(观望)",
        "6_目标区域及退出": ({"目标1": l["target1"], "目标2": l["target2"], "目标依据": l["target_basis"],
                           "退出条件": f"{EXIT_RULE[primary]}; 或到达目标1后减半、剩余移动止盈; 持有超过周期上限仍无进展则时间止损"} if primary else "不适用"),
        "7_失效位置": ({"止损价": l["stop"], "止损依据": l["stop_basis"], "逻辑失效": "收盘有效跌破止损价，或趋势结构被破坏(跌破最近确认的摆动低点)"} if primary else "不适用"),
        "8_盈亏比与潜在亏损": ({"盈亏比": l["rr"], "止损距离/ATR": l["stop_vs_atr"], "最大亏损(含2%跳空缓冲)": gate.details["max_loss_at_stop_with_gap_rmb"] if gate else None,
                              "占账户%": gate.details["max_loss_pct_equity"] if gate else None} if primary else "不适用"),
        "9_建议仓位及账户影响": ({"建议股数": shares, "名义金额": gate.details["allowed_notional"], "约束项": gate.details["binding_constraint"],
                              "风控提示": gate.violations + gate.warnings, "与持仓相关性": ctx["correlations_60d"] or "当前无持仓"} if gate else "0 仓位(现金)"),
        "10_主方案与备选": (f"主方案: {verdict}。备选: 若次日未进入入场区或放量跌破 {l['stop']}，放弃本次机会，不追价" if primary
                         else "主方案: 观望(现金)。备选: 满足上述触发条件后重新评审，不预设挂单"),
    }
    # When the verdict is not an entry, plan sections stay visible for reference but are clearly marked as NOT actionable.
    if primary and not code.startswith("ENTER"):
        for k in ("3_最有利入场条件", "4_买入区域及分批", "5_预期持有周期", "6_目标区域及退出", "7_失效位置", "8_盈亏比与潜在亏损", "9_建议仓位及账户影响"):
            sheet[k] = {"⚠ 当前为观望，以下仅供参考，不执行": sheet[k]}
        sheet["9_建议仓位及账户影响"] = {"当前建议仓位": 0, "说明": "观望期间现金为主", "参考": sheet["9_建议仓位及账户影响"]}
    return {
        "symbol": ctx["symbol"], "asset_type": ctx["asset_type"], "profile": ctx["profile_name"], "price": price,
        "data_date": prov["last_bar_date"], "verdict_code": code, "verdict": verdict, "setups_detected": setups,
        "primary_setup": primary, "strategy_status": strat_status, "size_multiplier": mult, "levels": levels,
        "gate": None if not gate else {"ok": gate.ok, "allowed_shares": gate.allowed_shares, "violations": gate.violations,
                                       "warnings": gate.warnings, "details": gate.details},
        "triggers_if_watch": triggers, "sheet": sheet,
        "qualitative_missing": [k for k in ("macro", "industry", "fundamental", "events") if k not in qualitative],
    }
