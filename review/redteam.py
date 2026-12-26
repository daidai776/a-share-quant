"""Adversarial reviewer (programmatic 'AI 风控员').

Independence is real, not nominal:
  * it re-reads the raw Parquet from disk and recomputes the key indicators with its own numpy code,
    then compares them to what the research side reported;
  * it mines the asset's OWN history for counter-evidence (forward returns after similar states);
  * it applies hard vetoes that the research side cannot override.
`export_bundle` also writes raw data + claims so a second LLM can repeat the audit from scratch.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import PARQUET_DIR, REVIEW_DIR


def _sma(x: np.ndarray, n: int) -> float:
    return float(np.mean(x[-n:])) if len(x) >= n else float("nan")


def independent_recompute(raw: pd.DataFrame) -> dict:
    c, h, l = (raw[k].to_numpy(float) for k in ("close", "high", "low"))
    d = np.diff(c)
    gain, loss = np.clip(d, 0, None)[-14:].mean(), (-np.clip(d, None, 0))[-14:].mean()
    rsi = 100 - 100 / (1 + gain / loss) if loss > 0 else 100.0
    pc = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])
    return {"close": float(c[-1]), "ma20": _sma(c, 20), "ma60": _sma(c, 60), "ma120": _sma(c, 120),
            "rsi14": float(rsi), "atr14": float(tr[-14:].mean()), "last_date": str(raw["date"].iloc[-1])}


def _forward_analog(d: pd.DataFrame, mask: pd.Series, horizon: int = 10) -> dict:
    fwd = d["close"].shift(-horizon) / d["close"] - 1
    s = (fwd[mask.fillna(False)] * 100).dropna()
    if len(s) < 20:
        return {"n": int(len(s)), "note": "同类历史样本不足20，不具统计意义"}
    return {"n": int(len(s)), "n_effective_approx": int(len(s) / horizon), "horizon_days": horizon,
            "hit_rate_pct": round(float((s > 0).mean() * 100), 1), "mean_pct": round(float(s.mean()), 2),
            "median_pct": round(float(s.median()), 2), "p5_pct": round(float(s.quantile(0.05)), 2),
            "worst_pct": round(float(s.min()), 2),
            "caveat": "重叠窗口样本非独立，有效样本约 n/持有天数"}


def run_redteam(ctx: dict, decision: dict) -> dict:
    d, last, prov, prof = ctx["frame"], ctx["last"], ctx["provenance"], ctx["profile"]
    findings: list[dict] = []

    def add(sev: str, cat: str, msg: str) -> None:
        findings.append({"severity": sev, "category": cat, "message": msg})

    # ---- 1. data audit: provenance + independent recompute from the on-disk file
    if prov["cross_verified"] != "true":
        add("VETO", "DATA", f"数据未通过双源交叉验证 (状态={prov['cross_verified']}): {prov['notes']}")
    if prov["is_stale"]:
        add("VETO", "DATA", f"数据过期: 最后一根K线 {prov['last_bar_date']} < 应有 {prov['expected_last_bar']}")
    if prov.get("patched_bars"):
        add("NOTE", "DATA", f"最新 {prov['patched_bars']} 根K线由第二数据源补齐(已通过交叉验证)")
    pq = PARQUET_DIR / f"{ctx['symbol']}_{ctx['asset_type']}_{prov['adjust']}.parquet"
    recomputed = None
    try:
        disk = pd.read_parquet(pq)
        recomputed = independent_recompute(disk)
        claim = {"close": float(last["close"]), "ma20": float(last["ma20"]), "ma60": float(last["ma60"]),
                 "rsi14": float(last["rsi14"]), "atr14": float(last["atr14"])}
        bad = {k: (claim[k], recomputed[k]) for k in claim if abs(claim[k] - recomputed[k]) > 1e-6 * max(1, abs(recomputed[k]))}
        if bad:
            add("VETO", "DATA", f"独立复算与研究端指标不一致: {bad}")
        if recomputed["last_date"] != prov["last_bar_date"]:
            add("VETO", "DATA", "落盘数据与声明的最后日期不一致")
    except Exception as exc:  # noqa: BLE001
        add("VETO", "DATA", f"无法读取落盘数据做独立复算: {type(exc).__name__}")

    # ---- 2. liquidity
    amt20 = float(last["amt_ma20"]) if not np.isnan(last["amt_ma20"]) else 0.0
    min_amt = 5e7 if ctx["asset_type"] == "etf" else 1e8
    if amt20 < min_amt:
        add("VETO", "LIQUIDITY", f"20日均成交额 {amt20/1e8:.2f}亿 < 门槛 {min_amt/1e8:.1f}亿")
    gate = decision.get("gate")
    if gate and amt20 > 0 and gate["details"]["allowed_notional"] > 0.02 * amt20:
        add("CAUTION", "LIQUIDITY", "拟建仓名义金额超过日均成交额2%，有冲击成本")

    # ---- 3. bearish evidence
    ts = ctx["trend_state"]
    if ts in ("下降趋势", "偏弱震荡") and decision["primary_setup"] in ("volume_breakout", "trend_momentum", "pullback_uptrend"):
        add("CAUTION", "TREND", f"标的处于「{ts}」，顺势类策略的信号与大趋势冲突(逆势交易)")
    if ctx["regime"].get("regime") == "下降趋势" and decision["verdict_code"].startswith("ENTER"):
        add("CAUTION", "REGIME", "基准指数(沪深300)处于下降趋势，系统性风险偏高")
    if float(last["close"]) > float(last["ma20"]) * 1.12 or float(last["rsi14"]) > 75:
        add("CAUTION", "OVEREXTENDED", f"短期过热: RSI={last['rsi14']:.1f}, 偏离MA20 {(last['close']/last['ma20']-1)*100:.1f}%，追高风险")
    candles = ctx.get("candles") or {}
    if candles.get("bearish_keys"):
        add("CAUTION", "CANDLE", f"蜡烛图看空警示: {candles.get('latest_patterns')}，短线抛压显著")
    rs = ctx.get("rs_60d_vs_csi300_pct")
    if rs is not None and rs < -5 and decision["verdict_code"].startswith("ENTER"):
        add("CAUTION", "RELATIVE", f"60日跑输沪深300 {rs}%，相对强度偏弱")
    if ctx["asset_type"] == "stock":
        events = ctx.get("events") or {}
        unlock = events.get("unlocks") or {}
        lhb = events.get("lhb_15d") or {}
        if unlock.get("status") == "ok":
            up_pct = float(unlock.get("max_upcoming_pct", 0.0))
            if up_pct >= 10.0:
                add("VETO", "EVENT", f"未来45天存在大额限售股解禁(占总市值 {up_pct:.1f}%)，禁止新开仓")
            elif up_pct >= 3.0:
                add("CAUTION", "EVENT", f"未来45天存在限售股解禁(占总市值 {up_pct:.1f}%)，注意供给抛压")
        else:
            add("NOTE", "EVENT", "解禁日历暂不可用，请人工核对近期解禁/减持公告")
        if lhb.get("status") == "ok" and int(lhb.get("appearances", 0)) >= 2:
            add("CAUTION", "HOT_MONEY", f"近15天登龙虎榜 {lhb['appearances']} 次({[r['date'] for r in lhb['records']]})，属高波游资情绪票，须严格缩仓/防退潮")
        fund = ctx["fundamentals"]
        val = fund.get("valuation") if isinstance(fund, dict) else None
        if fund.get("status") not in ("ok", "partial"):
            add("CAUTION", "FUNDAMENTAL", "基本面数据不可用，质量与估值未经核验")
        elif isinstance(val, dict) and val.get("status") == "ok":
            if val.get("is_st"):
                add("VETO", "FUNDAMENTAL", "标的为 ST/*ST 风险警示股，禁止入场")
            pe = val.get("pe_ttm")
            pe_pct = val.get("pe_5y_percentile")
            if pe is not None and pe < 0:
                add("CAUTION", "FUNDAMENTAL", f"PE-TTM 为负 ({pe})，公司处于亏损状态")
            elif pe_pct is not None and pe_pct >= 85.0:
                add("CAUTION", "FUNDAMENTAL", f"估值偏高: PE-TTM={pe}，处于近5年 {pe_pct}% 高分位")
        else:
            add("NOTE", "FUNDAMENTAL", "估值(PE/PB)暂不可用，无法判断是否高估")

    # ---- 4. strategy evidence
    st = decision.get("strategy_status")
    if decision["primary_setup"] and st != "validated":
        add("CAUTION", "STRATEGY", f"触发策略 {decision['primary_setup']} 历史验证状态={st}: 无统计证据支持，仅作模拟盘样本积累(仓位已减半)")

    # ---- 5. stop realism / gap stress (own-history worst 2-day move)
    lv = decision.get("levels")
    if lv and lv["stop_vs_atr"] is not None and lv["stop_vs_atr"] < 2.0:
        add("CAUTION", "STOP", f"止损距离仅 {lv['stop_vs_atr']}×ATR(<2)，易被正常波动打掉")
    worst2 = float((d["close"] / d["close"].shift(2) - 1).min())
    if gate and gate["allowed_shares"] > 0:
        stress = gate["details"]["allowed_notional"] * abs(worst2) / gate["details"]["equity"] * 100
        gate_stress = {"worst_2day_drop_pct": round(worst2 * 100, 2), "stress_loss_pct_equity": round(stress, 2)}
        if stress > 6:
            add("VETO", "STRESS", f"重演历史最差2日跌幅 {worst2:.1%}，亏损达账户 {stress:.1f}% (>6%)")
        elif stress > 4:
            add("CAUTION", "STRESS", f"重演历史最差2日跌幅 {worst2:.1%}，亏损达账户 {stress:.1f}% (>4%)")
    else:
        gate_stress = {"worst_2day_drop_pct": round(worst2 * 100, 2)}

    # ---- 6. counter-evidence from the asset's own history
    if decision["primary_setup"]:
        from backtest.strategies import mean_reversion_signals, pullback_in_uptrend_signals
        sigmap = {"volume_breakout": d["sig_breakout"], "trend_momentum": d["sig_trend"],
                  "pullback_uptrend": pullback_in_uptrend_signals(d), "mean_reversion": mean_reversion_signals(d)}
        mask = sigmap[decision["primary_setup"]] == 1
        analog_label = f"本标的历史上 {decision['primary_setup']} 信号触发后"
    else:
        below60 = float(last["close"]) < float(last["ma60"])
        mask = (d["rsi14"].sub(float(last["rsi14"])).abs() <= 8) & ((d["close"] < d["ma60"]) == below60)
        analog_label = f"本标的历史上与当前相似状态(RSI±8, 同在MA60{'下' if last['close'] < last['ma60'] else '上'})后"
    analog = _forward_analog(d, mask)
    if analog.get("hit_rate_pct") is not None and decision["verdict_code"].startswith("ENTER") and (analog["median_pct"] < 0):
        add("CAUTION", "ANALOG", f"{analog_label}10日中位收益 {analog['median_pct']}% < 0，历史并不支持")

    sev = {"VETO": 2, "CAUTION": 1, "NOTE": 0}
    worst = max((sev[f["severity"]] for f in findings), default=0)
    verdict = {2: "VETO", 1: "CAUTION", 0: "PASS"}[worst]
    return {"verdict": verdict, "findings": findings, "independent_recompute": recomputed, "stress": gate_stress,
            "own_history_analog": {"label": analog_label, **analog}}


def finalize(decision: dict, red: dict) -> dict:
    """Merge research + red-team. The reviewer can only make the outcome more conservative."""
    code = decision["verdict_code"]
    entering = code.startswith("ENTER")
    final = {"code": code, "verdict": decision["verdict"],
             "final_shares": decision["gate"]["allowed_shares"] if (entering and decision.get("gate")) else 0}
    if code.startswith("ENTER"):
        if red["verdict"] == "VETO":
            final.update(code="WATCH_VETO", verdict="观望(风控红队一票否决)", final_shares=0)
        elif red["verdict"] == "CAUTION":
            final["final_shares"] = int(final["final_shares"] * 0.5 // 100 * 100)
            final["verdict"] += f" → 红队 CAUTION: 再减半至 {final['final_shares']} 股"
            if final["final_shares"] < 100:
                final.update(code="WATCH_VETO", verdict="观望(红队CAUTION后仓位不足一手)", final_shares=0)
    return final


def export_bundle(ctx: dict, decision: dict, red: dict) -> Path:
    """Write raw data + claims so another model/person can recompute everything independently."""
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    stem = REVIEW_DIR / f"{ctx['symbol']}_{ctx['provenance']['last_bar_date']}"
    ctx["raw"].to_csv(f"{stem}_raw.csv", index=False)
    claims = {"symbol": ctx["symbol"], "provenance": ctx["provenance"], "decision_verdict": decision["verdict"],
              "levels": decision.get("levels"), "gate": decision.get("gate"), "waves": ctx["waves"],
              "claimed_indicators": {k: float(ctx["last"][k]) for k in ("close", "ma20", "ma60", "ma120", "rsi14", "atr14", "vol_ratio")},
              "redteam": red,
              "instructions": "用 *_raw.csv 自行重算 MA/RSI/ATR/摆动结构，核对 claimed_indicators 与 levels；独立寻找看空证据，不得迎合。"}
    p = Path(f"{stem}_claims.json")
    p.write_text(json.dumps(claims, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return p
