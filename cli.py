"""Command-line entry point for the personal A-share research & paper-trading system.

  python cli.py status
  python cli.py data 588000 --type etf
  python cli.py analyze 588000 --type etf [--sector 科技] [--notes notes.json] [--bundle]
  python cli.py scan [--stocks 120 --etfs 40 --top 20]
  python cli.py backtest 588000 --type etf --strategy volume_breakout [--years 5] [--no-html]
  python cli.py replay 588000 --type etf [--strategies volume_breakout,trend_momentum] [--years 4]
  python cli.py audit-verify [--log storage/audit/audit_chain.jsonl]
  python cli.py sync-ths                             # 从本机同花顺只读同步自选股列表
  python cli.py daily [--watchlist ...]
  python cli.py intraday [--watchlist ...] [--watch --interval 30] [--force]
  python cli.py rotate [--top-k 2]                    # 跨资产防御型ETF动量轮动排名与配置建议
  python cli.py validate
  python cli.py buy 588000 --type etf --shares 5000 --price 1.31 --strategy volume_breakout --thesis "..." --sector 科技
  python cli.py sell 588000 --price 1.40 [--date 2026-12-30] --error NONE --notes "..."
  python cli.py mark
  python cli.py review
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

import pandas as pd

from config.settings import LIVE_TRADING_ENABLED, PROFILES, REPORT_DIR, profile_for_symbol

for s in (sys.stdout, sys.stderr):
    try:
        s.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass

assert not LIVE_TRADING_ENABLED, "Live trading must stay disabled."
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


def cmd_status(a):
    from paper.ledger import PaperLedger
    from data.provenance import load_and_verify_daily
    led = PaperLedger()
    s0 = led.get_summary()
    prices, notes = {}, []
    for p in s0["open_positions"]:
        try:
            df, pv = load_and_verify_daily(p["symbol"], p["asset_type"], "2025-01-01", datetime.now().strftime("%Y-%m-%d"), verify=True)
            prices[p["symbol"]] = float(df["close"].iloc[-1])
            notes.append(f"{p['symbol']} 估值价 {prices[p['symbol']]} ({pv.last_bar_date}{', 数据可能过期!' if pv.is_stale else ''}; 交叉验证={pv.cross_verified})")
        except Exception as exc:  # noqa: BLE001
            notes.append(f"{p['symbol']} 无法取最新价({type(exc).__name__})，按成本估值")
    s = led.get_summary(prices)
    print(f"总资产 {s['total_equity']:,.2f} | 现金 {s['cash']:,.2f} ({s['cash_ratio_pct']}%) | 持仓市值 {s['market_value']:,.2f}")
    print(f"累计收益 {s['total_return_pct']}% | 当前回撤 {s['drawdown_pct']}% | 历史最大回撤(逐日净值) {s['max_drawdown_pct_history']}% | 已平仓 {s['closed_trades']} 笔")
    print(f"ETF {s['etf_weight_pct']}% | 个股 {s['stock_weight_pct']}% | 行业: {s['sector_weights_pct'] or '无'}")
    for p in s["open_positions"]:
        print(f"  - {p['symbol']} {p['shares']}股 成本 {p['avg_cost']} 现价 {p['mark_price']} 浮盈 {p['unrealized_pnl']} 止损 {p['stop_loss_price']} 止损风险 {p['risk_at_stop_rmb']}")
    for al in led.check_stops(prices):
        print(f"  !! {al['type']}: {al['symbol']} 现价 {al['mark']} 触及 {al['level']}")
    print("; ".join(notes))


def cmd_data(a):
    from data.provenance import load_and_verify_daily
    df, p = load_and_verify_daily(a.symbol, a.type, "2020-01-01", datetime.now().strftime("%Y-%m-%d"))
    print(df.tail(5).to_string(index=False))
    print(json.dumps(p.to_dict(), ensure_ascii=False, indent=2))


def cmd_analyze(a):
    from decision.context import build_context
    from decision.report import render_report
    from decision.sheet import make_decision
    from review.redteam import export_bundle, finalize, run_redteam
    notes = json.load(open(a.notes, encoding="utf-8")) if a.notes else {}
    ctx = build_context(a.symbol, a.type, a.profile, a.sector)
    dec = make_decision(ctx, notes)
    red = run_redteam(ctx, dec)
    fin = finalize(dec, red)
    md = render_report(ctx, dec, red, fin)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / f"{a.symbol}_{dec['data_date']}.md"
    path.write_text(md, encoding="utf-8")
    print(md)
    print(f"\n[报告已保存] {path}")
    if a.bundle:
        print(f"[独立审查包] {export_bundle(ctx, dec, red)}")


def cmd_scan(a):
    from scanner.market_scanner import run_scan
    r = run_scan(a.stocks, a.etfs, a.top)
    cols = ["symbol", "name", "type", "trend", "ret_20d", "ret_60d", "rs_60d", "rsi14", "atr_pct", "vol_ratio", "amt20_yi", "setups", "score"]
    print(f"\n全市场过滤后: 股票 {r['universe']['stock_after_filter']} / ETF {r['universe']['etf_after_filter']}；深度分析 {r['scored']} 只；失败 {len(r['failed'])}；用时 {r['seconds']}s")
    print(f"策略验证状态: {r['strategy_validated']}")
    print("\n== 综合评分 Top ==")
    print(r["top"][cols].to_string(index=False))
    print("\n== 当前有策略信号的标的 ==")
    print(r["with_setup"][cols].to_string(index=False) if len(r["with_setup"]) else "无")
    print(f"\n[CSV] {r['csv']}\n注: {r['survivorship_note']}。以上只是研究候选，需再跑 analyze 走完整决策+红队流程。")


def cmd_backtest(a):
    from backtest.tearsheet import run_asset_backtest
    res = run_asset_backtest(a.symbol, a.type, a.strategy, years=a.years, profile_name=a.profile, generate_html=not a.no_html)
    p = res["provenance"]
    print(f"=== {res['symbol']} ({res['asset_type']}) | 策略: {res['strategy']} | 画像: {res['profile']} ===")
    print(f"数据血缘: {p['source']}+{p['secondary_source']} | 截至 {p['last_bar_date']} | 交叉验证={p['cross_verified']} | 补齐={p['patched_bars']}")
    for label, key in [("全周期", "full"), ("样本内70%", "in_sample_70pct"), ("样本外30%", "out_of_sample_30pct")]:
        s = res[key]
        print(f"  [{label}] {s['period']} | 收益 {s['total_return_pct']:+.2f}% (年化 {s['ann_return_pct']:+.2f}%) | 最大回撤 {s['max_drawdown_pct']:.2f}% | 交易 {s['trades']}笔 | 胜率 {s['win_rate_pct']}% | 盈亏比 {s['pl_ratio']} | 期望 {s['expectancy_rmb']:+.2f}元")
    bh = res["buy_and_hold"]
    print(f"  [同期买入持有] 总收益 {bh['total_return_pct']:+.2f}% | 最大回撤 {bh['max_drawdown_pct']:.2f}%")
    if res["html_tearsheet"]:
        print(f"[QuantStats 可视化报告已生成] {res['html_tearsheet']}")


def cmd_daily(a):
    from analysis.indicators import compute_indicators, trend_state
    from analysis.regime import classify_regime, load_benchmark
    from data.provenance import load_and_verify_daily
    from decision.sheet import detect_setups
    from paper.ledger import PaperLedger

    today = datetime.now().strftime("%Y-%m-%d")
    bench_df, _ = load_benchmark()
    regime = classify_regime(bench_df)

    led = PaperLedger()
    s0 = led.get_summary()
    prices, last_date = {}, None
    for pos in s0["open_positions"]:
        try:
            df, pv = load_and_verify_daily(pos["symbol"], pos["asset_type"], "2025-01-01", today, verify=True)
            prices[pos["symbol"]] = float(df["close"].iloc[-1])
            last_date = pv.last_bar_date if last_date is None else min(last_date, pv.last_bar_date)
        except Exception:  # noqa: BLE001
            pass
    mark_date = last_date or today
    summary = led.mark_to_market(prices, mark_date) if prices else led.get_summary()
    alerts = led.check_stops(prices)

    from data.ths_sync import load_active_watchlist
    items = [tuple(x.strip().split(":", 1)) for x in a.watchlist.split(",") if ":" in x] if a.watchlist else load_active_watchlist()
    watch_rows = []
    for sym, atype in items:
        try:
            df, pv = load_and_verify_daily(sym, atype, "2025-01-01", today, verify=True)
            d = compute_indicators(df)
            last = d.iloc[-1]
            setups = detect_setups(d)
            watch_rows.append(
                f"| {sym} | {atype} | {pv.last_bar_date} | {last['close']:.3f} | {trend_state(last)} | {last['rsi14']:.1f} | {last['vol_ratio']:.2f} | {','.join(setups) or '观望'} | {pv.cross_verified} |"
            )
        except Exception as exc:  # noqa: BLE001
            watch_rows.append(f"| {sym} | {atype} | ERR | - | - | - | - | {type(exc).__name__} | false |")

    lines = [
        f"# 每日收盘实战简报 ({today})",
        "",
        "## 1. 大盘环境",
        f"- 市场状态: **{regime.get('regime')}** | {regime.get('benchmark', '')} 收盘 `{regime.get('close')}` (20日 `{regime.get('ret_20d_pct')}%`, 60日 `{regime.get('ret_60d_pct')}%`, 年化波动率 `{regime.get('realized_vol_ann_pct')}%`)",
        "",
        "## 2. 10万模拟账户状态",
        f"- 总资产: **{summary['total_equity']:,.2f}** | 现金: `{summary['cash']:,.2f}` ({summary['cash_ratio_pct']}%) | 当前回撤: `{summary['drawdown_pct']}%` | 历史最大回撤: `{summary['max_drawdown_pct_history']}%`",
        f"- 持仓数: `{len(summary['open_positions'])}` | 止损/目标预警: `{len(alerts)}`",
    ]
    for al in alerts:
        lines.append(f"  - **!! {al['type']}**: `{al['symbol']}` 现价 `{al['mark']}` 触及 `{al['level']}`")
    lines += [
        "",
        "## 3. 自选核心标的巡检",
        "| 代码 | 类型 | 最新日期 | 收盘价 | 趋势 | RSI14 | 量比 | 触发信号 | 双源校验 |",
        "|---|---|---|---|---|---|---|---|---|",
        *watch_rows,
        "",
        "> 提示：若自选或全市场扫描（`python cli.py scan`）出现信号，请使用 `python cli.py analyze <代码> --type <etf|stock> --bundle` 走完整 10 项决策与红队复核，严禁直接盲买。",
    ]
    md = "\n".join(lines)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / f"daily_{datetime.now().strftime('%Y%m%d')}.md"
    out.write_text(md, encoding="utf-8")
    print(md)
    print(f"\n[每日实战简报已保存] {out}")


def cmd_sync_ths(a):
    from data.intraday import fetch_intraday_quotes
    from data.ths_sync import sync_ths_watchlist
    groups = tuple(x.strip() for x in a.groups.split(",") if x.strip())
    res = sync_ths_watchlist(include_groups=groups)
    active = res["active_watchlist"]
    quotes = {q.symbol: q for q in fetch_intraday_quotes([(x["symbol"], x["asset_type"]) for x in active])}
    print(f"=== 已从同花顺同步自选股 (共发现板块: {list(res['all_blocks'].keys())} | 全部自选 {res['self_stock_count']} 只) ===")
    print(f"当前已载入盯盘/简报列表 ({len(active)} 只):")
    for x in active:
        q = quotes.get(x["symbol"])
        qinfo = f"{q.name} | 现价 {q.price:.3f} ({q.chg_pct:+.2f}%)" if q else "(暂无报价)"
        print(f"  - [{x['group']}] {x['symbol']} ({x['asset_type']}) {qinfo}")


def cmd_intraday(a):
    from data.ths_sync import load_active_watchlist
    from monitor.intraday import evaluate_intraday, watch_loop
    if a.watchlist:
        items = [tuple(x.strip().split(":", 1)) for x in a.watchlist.split(",") if ":" in x]
    else:
        items = load_active_watchlist()
    if a.watch:
        watch_loop(items, interval_sec=a.interval, force=a.force)
        return
    res = evaluate_intraday(items, notify=not a.no_notify, dedup_today=False)
    print(f"=== 盘中实时快照 & 预警 ({res['checked_at']} | 交易时段={res['is_trading_hours']}) ===")
    mt = res.get("market_turnover") or {}
    if mt.get("status") == "ok":
        sh_c = f"{mt['sh_close']:.2f} ({mt['sh_chg_pct']:+.2f}%)" if mt.get("sh_close") is not None else "N/A"
        sz_c = f"{mt['sz_close']:.2f} ({mt['sz_chg_pct']:+.2f}%)" if mt.get("sz_close") is not None else "N/A"
        print(
            f"[大盘量能] 上证 {sh_c} | 深成 {sz_c} | 两市已成交 {mt['total_amt_yi']:.0f}亿 "
            f"→ 预计全天 {mt['proj_trillion']:.2f}万亿 [{mt['tag']}] (进度 {int(mt['progress'] * 100)}%)"
        )
    for q in res["quotes"]:
        vr_txt = f"{q['rt_vol_ratio']:.2f}x[{q['vol_tag']}]" if q.get("rt_vol_ratio") is not None else "N/A"
        amt_txt = f"成交 {q['amount_yi']:.2f}亿→预计{q['proj_amount_yi']:.2f}亿 | 实时量比 {vr_txt}" if q.get("amount_yi") is not None else ""
        print(
            f"  {q['symbol']} {q['name']} | 现价 {q['price']:.3f} ({q['chg_pct']:+.2f}%) | 区间 [{q['low']:.3f}, {q['high']:.3f}] | "
            f"{amt_txt} | 时间 {q['quote_timestamp']} | {q['freshness']} | 校验={q['cross_verified']}"
        )
    if res["alerts"]:
        print("\n[触发预警]")
        for al in res["alerts"]:
            print(f"  !! [{al['severity']}] {al['symbol']} {al['alert_type']}: {al['message']}")
    else:
        print("\n[预警状态] 当前持仓与自选均未触发止损/突破预警。")


def cmd_replay(a):
    from datetime import timedelta
    from audit.log import AuditLedger
    from backtest.validate import load_strategy_status
    from config.settings import STORAGE_DIR
    from core.pipeline import RegistryStrategy, run_unified_replay
    from data.provenance import load_and_verify_daily

    end = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now() - timedelta(days=365 * a.years)).strftime("%Y-%m-%d")
    df, prov = load_and_verify_daily(a.symbol, a.type, start, end, verify=True)
    status = load_strategy_status().get("strategies", {})
    strats = [
        RegistryStrategy(k.strip(), validated=(status.get(k.strip(), {}).get("verdict") == "validated"), priority=idx + 1)
        for idx, k in enumerate(a.strategies.split(","))
        if k.strip()
    ]
    log_path = STORAGE_DIR / "audit" / f"replay_{a.symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    audit = AuditLedger(log_path)
    res = run_unified_replay(
        df, a.symbol, a.type, strats, audit,
        data_verified=(prov.cross_verified == "true"), data_stale=prov.is_stale,
    )
    print(f"=== 统一管线确定性回放 ({res.symbol} | 策略: {res.strategies} | {res.bars}根K线) ===")
    print(f"  数据血缘: {prov.source}+{prov.secondary_source} | 校验={prov.cross_verified} | 过期={prov.is_stale}")
    print(f"  期末净值: {res.final_equity:,.2f} RMB | 总收益: {res.total_return_pct:+.2f}% | 最大回撤: {res.max_drawdown_pct:.2f}%")
    print(f"  OMS 统计: 创建 {res.orders_created} | 成交 {res.orders_filled} | 风控拦截 {res.orders_risk_rejected} | 柜台拒单 {res.orders_broker_rejected}")
    print(f"  执行偏差: 平均滑点(vs信号价) {res.avg_slippage_vs_signal_bps:+.1f} bps | 累计手续费 {res.total_fees_rmb:.2f} RMB")
    print(f"  合规审计: SHA-256哈希链={res.audit_chain_valid} | 先风控后报单={res.risk_before_submit_valid}")
    print(f"  [审计日志已写入] {log_path}")


def cmd_audit_verify(a):
    from pathlib import Path
    from audit.log import AUDIT_LOG_PATH, AuditLedger
    path = Path(a.log) if a.log else AUDIT_LOG_PATH
    audit = AuditLedger(path)
    ok_chain, msg_chain = audit.verify_chain()
    ok_risk, msg_risk = audit.verify_risk_before_submit()
    print(f"日志文件: {path}")
    print(f"  [1] 不可篡改哈希链校验: {'PASS' if ok_chain else 'FAIL'} — {msg_chain}")
    print(f"  [2] 先风控后申报合规性: {'PASS' if ok_risk else 'FAIL'} — {msg_risk}")
    if not (ok_chain and ok_risk):
        sys.exit(2)


def cmd_rotate(a):
    from backtest.etf_rotation import get_current_rotation_picks
    res = get_current_rotation_picks(top_k=a.top_k)
    print(f"=== 跨资产防御型 ETF 动量轮动看板 (截至 {res['as_of']} | top_k={res['top_k']}) ===")
    print("| 代码 | 名称 | 类别 | 收盘 | 20日% | 60日% | 绝对趋势门 | 综合得分 |")
    print("|---|---|---|---:|---:|---:|---|---|")
    for r in res["rankings"]:
        gate = "PASS" if r["trend_ok"] else "OFF"
        print(f"| {r['symbol']} | {r['name']} | {r['category']} | {r['close']:.3f} | {r['ret_20d_pct']} | {r['ret_60d_pct']} | {gate} | {r['score']} |")
    print("\n[本期建议轮动配置 (不足席位自动切入国债避险)]")
    for t in res["target_weights"]:
        print(f"  - {t['symbol']} {t['name']}: {t['weight_pct']:.1f}%")


def cmd_validate(a):
    from backtest.validate import run_validation
    res = run_validation()
    for k, v in res["strategies"].items():
        print(f"\n[{k}] {v['verdict'].upper()} - {v['reason']}\n   {v['stats']}\n   ETF子样本 {v['etf_only']} | 2023后 {v['oos_2023plus']} | 对比买入持有 {v['vs_buy_and_hold']}")
    print("\n局限:", *res["caveats"], sep="\n - ")


def cmd_buy(a):
    from analysis.regime import classify_regime, load_benchmark
    from paper.ledger import PaperLedger
    from risk.gate import RiskViolation
    from data.provenance import load_and_verify_daily
    prof = a.profile or profile_for_symbol(a.symbol, a.type)
    stop = a.stop_pct if a.stop_pct else PROFILES[prof].stop_loss_pct
    regime = classify_regime(load_benchmark()[0])["regime"]
    date = a.date or datetime.now().strftime("%Y-%m-%d")
    atr = None
    try:
        from analysis.indicators import compute_indicators
        df, _ = load_and_verify_daily(a.symbol, a.type, "2025-01-01", date, verify=False)
        atr = float(compute_indicators(df).iloc[-1]["atr_pct"])
    except Exception:  # noqa: BLE001
        pass
    try:
        r = PaperLedger().open_paper_position(a.symbol, a.type, prof, a.shares, a.price, stop, date, a.strategy, a.thesis,
                                              sector=a.sector, market_regime=regime, quant_signals=a.signals or "", atr_pct=atr, target_price=a.target)
        print("模拟开仓成功:", r)
    except RiskViolation as e:
        print("风控拒绝:", e)
        sys.exit(2)


def cmd_sell(a):
    from paper.ledger import PaperLedger
    r = PaperLedger().close_paper_position(a.symbol, a.price, a.date or datetime.now().strftime("%Y-%m-%d"), a.error, a.notes or "")
    print("模拟平仓:", r)


def cmd_mark(a):
    from paper.ledger import PaperLedger
    from data.provenance import load_and_verify_daily
    led = PaperLedger()
    prices, last_date = {}, None
    for p in led.get_summary()["open_positions"]:
        df, pv = load_and_verify_daily(p["symbol"], p["asset_type"], "2025-01-01", datetime.now().strftime("%Y-%m-%d"), verify=True)
        if pv.is_stale or pv.cross_verified != "true":
            print(f"  警告: {p['symbol']} 数据状态 stale={pv.is_stale} verified={pv.cross_verified}，净值仅供参考")
        prices[p["symbol"]] = float(df["close"].iloc[-1])
        last_date = pv.last_bar_date if last_date is None else min(last_date, pv.last_bar_date)
    date = last_date or datetime.now().strftime("%Y-%m-%d")
    s = led.mark_to_market(prices, date)
    print(f"已记录 {date} 净值: {s['total_equity']:,.2f}，回撤 {s['drawdown_pct']}%")
    for al in led.check_stops(prices):
        print(f"  !! {al['type']}: {al['symbol']} 现价 {al['mark']} 触及 {al['level']}")


def cmd_review(a):
    from paper.analytics import generate_review_report
    print(json.dumps(generate_review_report(), ensure_ascii=False, indent=2))


def cmd_screen_v2(a):
    from scanner.v2_screener import run_v2_mainboard_screen
    res = run_v2_mainboard_screen(board_scope=a.scope, top_n=a.top)
    vb = res["validation_badge"]
    print(
        f"=== V2 二波缩量好图形选股池 ({res['board_scope_label']} | 截至 {res['as_of_date']} | "
        f"全市场 {res['total_snapshot_count']} -> 初筛 {res['prefiltered_count']} -> 命中 {res['matched_count']} "
        f"[全均线之上 {res['above_all_ma_count']} 只] | 用时 {res['elapsed_sec']}s) ==="
    )
    print(f"[11年历史验证标签] {vb['strategy']}: {str(vb['verdict']).upper()} — {vb['reason']}")
    if res["sentiment_echelon"]:
        top_e = " | ".join(f"{x['symbol']} {x['name']}({x['boards']}板·{x['industry']})" for x in res["sentiment_echelon"][:5])
        print(f"[当日连板情绪老大] {top_e}")
    print("\n| 代码 | 名称 | 板块 | 09:25必看老大锚点 | 收盘(涨跌) | 踩线 & 年线排雷 | 回调/缩量比 | 5日均额/换手峰 | 20日板 | 30日异动余量 |")
    print("|---|---|---|---|---|---|---|---|---:|---:|")
    for c in res["candidates"]:
        print(
            f"| {c['symbol']} | {c['name']} | {c['sector']} | {c['sector_leader_anchor']} | "
            f"{c['close']:.2f}({c['chg_pct']:+.2f}%) | 踩{c['which_ma']} · {c['ma_status_tag']} | "
            f"{c['dd_15d_high_pct']:+.1f}% / {c['vol_shrink_ratio']:.2f}x | "
            f"{c['avg_amt_5d_yi']:.2f}亿 / {c['max_hsl_15d_pct']:.1f}% | {c['lu_20d_count']} | {c['anomaly_room_30d_pct']:+.1f}% |"
        )


def cmd_ui(a):
    from dashboard.server import run_dashboard
    run_dashboard(
        port=a.port,
        open_browser=not a.no_browser,
        enable_watchdog=not a.no_watchdog,
        watch_interval=a.interval,
    )


def main():
    ap = argparse.ArgumentParser(description="个人 AI 增强型 A 股研究/模拟交易系统(不接实盘)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    p = sub.add_parser("data"); p.add_argument("symbol"); p.add_argument("--type", choices=["etf", "stock", "index"], default="etf"); p.set_defaults(fn=cmd_data)
    p = sub.add_parser("analyze"); p.add_argument("symbol"); p.add_argument("--type", choices=["etf", "stock"], default="etf")
    p.add_argument("--profile", choices=list(PROFILES)); p.add_argument("--sector", default="unspecified"); p.add_argument("--notes"); p.add_argument("--bundle", action="store_true"); p.set_defaults(fn=cmd_analyze)
    p = sub.add_parser("scan"); p.add_argument("--stocks", type=int, default=120); p.add_argument("--etfs", type=int, default=40); p.add_argument("--top", type=int, default=20); p.set_defaults(fn=cmd_scan)
    p = sub.add_parser("screen-v2"); p.add_argument("--scope", choices=["main_only", "all_a"], default="main_only"); p.add_argument("--top", type=int, default=20); p.set_defaults(fn=cmd_screen_v2)
    p = sub.add_parser("backtest"); p.add_argument("symbol"); p.add_argument("--type", choices=["etf", "stock"], default="etf")
    p.add_argument("--strategy", default="volume_breakout"); p.add_argument("--years", type=int, default=5)
    p.add_argument("--profile", choices=list(PROFILES)); p.add_argument("--no-html", action="store_true"); p.set_defaults(fn=cmd_backtest)
    p = sub.add_parser("replay"); p.add_argument("symbol"); p.add_argument("--type", choices=["etf", "stock"], default="etf")
    p.add_argument("--strategies", default="volume_breakout,trend_momentum"); p.add_argument("--years", type=int, default=4); p.set_defaults(fn=cmd_replay)
    p = sub.add_parser("audit-verify"); p.add_argument("--log", default=None); p.set_defaults(fn=cmd_audit_verify)
    p = sub.add_parser("sync-ths"); p.add_argument("--groups", default="核心关注(CAF9),指数标的"); p.set_defaults(fn=cmd_sync_ths)
    p = sub.add_parser("daily"); p.add_argument("--watchlist", default=None); p.set_defaults(fn=cmd_daily)
    p = sub.add_parser("intraday"); p.add_argument("--watchlist", default=None)
    p.add_argument("--watch", action="store_true"); p.add_argument("--interval", type=int, default=30)
    p.add_argument("--force", action="store_true"); p.add_argument("--no-notify", action="store_true"); p.set_defaults(fn=cmd_intraday)
    p = sub.add_parser("rotate"); p.add_argument("--top-k", type=int, default=2); p.set_defaults(fn=cmd_rotate)
    sub.add_parser("validate").set_defaults(fn=cmd_validate)
    p = sub.add_parser("buy"); p.add_argument("symbol"); p.add_argument("--type", choices=["etf", "stock"], default="etf"); p.add_argument("--shares", type=int, required=True)
    p.add_argument("--price", type=float, required=True); p.add_argument("--strategy", required=True); p.add_argument("--thesis", required=True); p.add_argument("--sector", default="unspecified")
    p.add_argument("--profile", choices=list(PROFILES)); p.add_argument("--stop-pct", type=float); p.add_argument("--target", type=float); p.add_argument("--signals"); p.add_argument("--date"); p.set_defaults(fn=cmd_buy)
    p = sub.add_parser("sell"); p.add_argument("symbol"); p.add_argument("--price", type=float, required=True); p.add_argument("--date")
    p.add_argument("--error", choices=["NONE", "DATA", "STRATEGY", "EXECUTION", "RISK"], default="NONE"); p.add_argument("--notes"); p.set_defaults(fn=cmd_sell)
    sub.add_parser("mark").set_defaults(fn=cmd_mark)
    sub.add_parser("review").set_defaults(fn=cmd_review)
    p = sub.add_parser("ui"); p.add_argument("--port", type=int, default=8765); p.add_argument("--no-browser", action="store_true")
    p.add_argument("--interval", type=int, default=10); p.add_argument("--no-watchdog", action="store_true"); p.set_defaults(fn=cmd_ui)
    a = ap.parse_args()
    try:
        a.fn(a)
    except (ValueError, RuntimeError) as exc:  # business-rule errors: show a clean message, not a stack trace
        print(f"错误: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
