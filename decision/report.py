"""Markdown report renderer for a full analysis run."""

from __future__ import annotations

import json


def _fmt(v) -> str:
    if isinstance(v, dict):
        return "；".join(f"{k}: {_fmt(x)}" for k, x in v.items())
    if isinstance(v, (list, tuple)):
        return "、".join(_fmt(x) for x in v) if v else "无"
    return str(v)


def render_report(ctx: dict, decision: dict, red: dict, final: dict) -> str:
    p, last = ctx["provenance"], ctx["last"]
    w = ctx["waves"]
    L = [f"# {ctx['symbol']} ({ctx['asset_type']}) 研究与决策报告", ""]
    L += ["## 0. 最终结论", f"**{final['verdict']}**  ",
          f"研究端: {decision['verdict']}  |  红队: **{red['verdict']}**  |  最终建议股数: {final['final_shares']}",
          "", "> 仅限研究与模拟盘，系统不连接任何真实交易接口。", ""]
    L += ["## 1. 数据血缘",
          f"- 来源: {p['source']} + {p['secondary_source']}；复权: {p['adjust']}；性质: {p['freshness']}",
          f"- 最后一根K线: {p['last_bar_date']}（应有 {p['expected_last_bar']}，过期={p['is_stale']}）；时间戳: {p['timestamp']}",
          f"- 交叉验证: **{p['cross_verified']}**（重叠{p['overlap_bars']}根, 最大收盘价偏差 {p['max_close_diff_pct']}）；补齐K线: {p['patched_bars']}",
          f"- 说明: {p['notes']}", ""]
    L += ["## 2. 量化与技术快照",
          f"- 收盘 {last['close']:.3f} | MA5/10/20/60/120 = {last['ma5']:.3f}/{last['ma10']:.3f}/{last['ma20']:.3f}/{last['ma60']:.3f}/{last['ma120']:.3f}",
          f"- 趋势状态: **{ctx['trend_state']}** | RSI14 {last['rsi14']:.1f} | ATR% {last['atr_pct']:.2f} | 量比 {last['vol_ratio']:.2f} | 20日均成交额 {last['amt_ma20']/1e8:.2f}亿",
          f"- 收益: 5日 {last['ret_5d']:.2f}% / 20日 {last['ret_20d']:.2f}% / 60日 {last['ret_60d']:.2f}% | 相对沪深300 60日 {ctx['rs_60d_vs_csi300_pct']}%",
          f"- 市场环境: {ctx['regime'].get('regime')} | {ctx['regime'].get('dow_confirmation', '')} ({ctx['regime'].get('benchmark', '')}, 截至 {ctx['regime'].get('benchmark_last_date', 'N/A')})",
          f"- 触发策略: {decision['setups_detected'] or '无'}（状态: {decision['strategy_status']}）", ""]
    L += ["## 3. 多周期波浪结构、斐波那契与江恩时间窗"]
    for tf in ("monthly", "weekly", "daily"):
        s = w[tf]
        fib = s.get("fib_levels") or {}
        gt = s.get("gann_time") or {}
        win_tag = f"★时间窗({gt.get('bars_since_pivot')}根≈{gt.get('nearest_window')})" if gt.get("in_window") else f"距拐点{gt.get('bars_since_pivot')}根"
        L.append(
            f"- {tf}: {s.get('structure')} | {s.get('current_move', '')} | 回撤比 {s.get('retracement_of_prior_leg')} | "
            f"支撑 {s.get('nearest_support')} / 阻力 {s.get('nearest_resistance')} | "
            f"斐波0.382/江恩50%/0.618={fib.get('0.382')}/{fib.get('0.500_gann')}/{fib.get('0.618')} | {win_tag}"
        )
    candles = ctx.get("candles") or {}
    h_w = w.get("hourly") or {}
    h_fib = h_w.get("fib_levels") or {}
    L += [
        f"- hourly(60m): {h_w.get('structure')} | {h_w.get('current_move', '')} | 支撑 {h_w.get('nearest_support')} / 阻力 {h_w.get('nearest_resistance')} | 江恩50%={h_fib.get('0.500_gann')}",
        f"- 日本蜡烛图({candles.get('latest_date', '')}): {candles.get('latest_patterns') or '无显著反转/吞没形态'} | 近3日: {candles.get('recent_3_bars') or '无'}",
        f"- 注: {w['note']}", "",
    ]
    ev = ctx.get("events") or {}
    if ev:
        m = ev.get("market_margin") or {}
        u = ev.get("unlocks") or {}
        lhb = ev.get("lhb_15d") or {}
        L += [
            "## 3.5 资金面与事件排雷（两融 / 解禁 / 龙虎榜）",
            f"- 沪市两融情绪: {m.get('sentiment', 'N/A')} (余额 {m.get('sse_margin_yi')} 亿, 5日变化 {m.get('chg_5d_pct')}%)",
            f"- 限售股解禁(45天内): {u.get('upcoming') or '无大额解禁'} (最大占比 {u.get('max_upcoming_pct', 0)}%)",
            f"- 龙虎榜(近15天): 上榜 {lhb.get('appearances', 0)} 次 {lhb.get('records') or ''}", "",
        ]
    if ctx["asset_type"] == "stock":
        L += ["## 4. 基本面", f"- {_fmt(ctx['fundamentals'])}", ""]
    L += ["## 5. 10 项交易决策单"]
    for k, v in decision["sheet"].items():
        L.append(f"- **{k}**: {_fmt(v)}")
    if decision["qualitative_missing"]:
        L += ["", f"> 未提供的定性维度: {', '.join(decision['qualitative_missing'])} — 系统不会编造，需由 AI 研究员联网检索后用 `--notes` 补充。"]
    L += ["", "## 6. 红队审查(独立复算 + 反证)"]
    for f in red["findings"]:
        L.append(f"- [{f['severity']}] {f['category']}: {f['message']}")
    if not red["findings"]:
        L.append("- 无发现")
    L += [f"- 压力测试: {_fmt(red['stress'])}",
          f"- 本标的历史类比: {json.dumps(red['own_history_analog'], ensure_ascii=False)}", ""]
    return "\n".join(L)
