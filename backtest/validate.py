"""Multi-asset strategy validation: pooled trades, parameter plateau, yearly stability, bootstrap CI.

Writes storage/strategy_status.json. The decision engine refuses to call a strategy 'validated' unless
it passes here; everything else is labelled unproven and traded (paper only) at reduced size.
"""

from __future__ import annotations

import itertools
import json
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd

from backtest.engine import run_backtest
from backtest.stats import strategy_verdict, trade_stats
from backtest.strategies import DEFAULT_PARAMS, STRATEGY_REGISTRY
from config.settings import PROFILES, STORAGE_DIR, STRATEGY_STATUS_PATH, profile_for_symbol
from data.provenance import load_and_verify_daily

# Liquid, long-history instruments. NOTE: constituents are today's leaders => survivorship bias for the stock leg.
BASKET = [
    ("510300", "etf"), ("510050", "etf"), ("510500", "etf"), ("159915", "etf"), ("512880", "etf"),
    ("512010", "etf"), ("512690", "etf"), ("515030", "etf"), ("512480", "etf"), ("588000", "etf"),
    ("600519", "stock"), ("000858", "stock"), ("601318", "stock"), ("300750", "stock"), ("600036", "stock"),
    ("000333", "stock"), ("002475", "stock"), ("600900", "stock"),
]


def load_basket(start: str = "2015-01-01", verbose: bool = True) -> dict[str, pd.DataFrame]:
    end = datetime.now().strftime("%Y-%m-%d")
    data: dict[str, pd.DataFrame] = {}
    for sym, t in BASKET:
        try:
            df, prov = load_and_verify_daily(sym, t, start, end, verify=False)
            if len(df) >= 400:
                data[f"{sym}:{t}"] = df
            if verbose:
                print(f"  loaded {sym} {t}: {len(df)} bars ({df['date'].iloc[0]} ~ {df['date'].iloc[-1]})", flush=True)
        except Exception as exc:  # noqa: BLE001
            if verbose:
                print(f"  SKIP {sym} {t}: {type(exc).__name__}", flush=True)
    return data


def _run_one(df: pd.DataFrame, sym: str, t: str, fn, params: dict):
    pname = profile_for_symbol(sym, t)
    sig = fn(df, **params)
    return run_backtest(df, sig, PROFILES[pname], fn.__name__, sym, initial_capital=100_000.0)


def validate_strategy(name: str, data: dict[str, pd.DataFrame]) -> dict:
    fn, grid = STRATEGY_REGISTRY[name]
    keys = list(grid)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*grid.values())]
    default = DEFAULT_PARAMS[name]

    per_combo_mean: list[float] = []
    default_trades: list[dict] = []
    bh_calmar, st_calmar, st_ret, bh_ret = [], [], [], []

    for params in combos:
        combo_returns: list[float] = []
        for key, df in data.items():
            sym, t = key.split(":")
            try:
                res = _run_one(df, sym, t, fn, params)
            except Exception:  # noqa: BLE001
                continue
            combo_returns += [tr.return_pct * 100 for tr in res.trades]
            if params == default:
                default_trades += [{"symbol": sym, "type": t, "exit_year": tr.exit_date[:4], "quarter": f"{tr.exit_date[:4]}Q{(int(tr.exit_date[5:7]) - 1) // 3 + 1}", "ret": tr.return_pct * 100, "hold": tr.holding_days} for tr in res.trades]
                c = df["close"].astype(float)
                years = max(len(df) / 252, 0.5)
                bh_a = (c.iloc[-1] / c.iloc[0]) ** (1 / years) - 1
                bh_dd = abs(((c / c.cummax()) - 1).min())
                bh_ret.append(bh_a * 100)
                bh_calmar.append(bh_a / bh_dd if bh_dd else 0)
                st_ret.append(res.annualized_return_pct)
                st_calmar.append(res.calmar_ratio)
        per_combo_mean.append(float(np.mean(combo_returns)) if combo_returns else float("nan"))

    valid = [m for m in per_combo_mean if m == m]
    plateau = float(np.mean([m > 0 for m in valid])) if valid else 0.0
    rets = [t["ret"] for t in default_trades]
    stats = trade_stats(rets, groups=[t["quarter"] for t in default_trades])
    etf_rets = [t["ret"] for t in default_trades if t["type"] == "etf"]
    oos_rets = [t["ret"] for t in default_trades if t["exit_year"] >= "2023"]
    bear_rets = [t["ret"] for t in default_trades if t["exit_year"] in ("2018", "2022", "2023")]
    etf_mean = round(float(np.mean(etf_rets)), 3) if len(etf_rets) >= 15 else None
    oos_mean = round(float(np.mean(oos_rets)), 3) if len(oos_rets) >= 15 else None
    bear_mean = round(float(np.mean(bear_rets)), 3) if len(bear_rets) >= 15 else None
    by_year: dict[str, list[float]] = defaultdict(list)
    for t in default_trades:
        by_year[t["exit_year"]].append(t["ret"])
    yr = {y: round(float(np.mean(v)), 2) for y, v in by_year.items() if len(v) >= 5}
    pos_year = float(np.mean([v > 0 for v in yr.values()])) if yr else 0.0
    verdict, reason = strategy_verdict(stats, plateau, pos_year, etf_mean, oos_mean, bear_mean)
    return {
        "strategy": name, "verdict": verdict, "reason": reason, "default_params": default, "stats": stats,
        "plateau_positive_share": round(plateau, 2), "grid_size": len(combos),
        "grid_mean_return_pct": [round(m, 3) for m in per_combo_mean],
        "yearly_mean_return_pct": dict(sorted(yr.items())), "positive_year_share": round(pos_year, 2),
        "etf_only": {"n": len(etf_rets), "mean_pct": etf_mean}, "oos_2023plus": {"n": len(oos_rets), "mean_pct": oos_mean},
        "bear_years_stress": {"years": ["2018", "2022", "2023"], "n": len(bear_rets), "mean_pct": bear_mean},
        "avg_hold_days": round(float(np.mean([t["hold"] for t in default_trades])), 1) if default_trades else None,
        "vs_buy_and_hold": {
            "strategy_avg_ann_return_pct": round(float(np.mean(st_ret)), 2) if st_ret else None,
            "buy_hold_avg_ann_return_pct": round(float(np.mean(bh_ret)), 2) if bh_ret else None,
            "strategy_avg_calmar": round(float(np.mean(st_calmar)), 2) if st_calmar else None,
            "buy_hold_avg_calmar": round(float(np.mean(bh_calmar)), 2) if bh_calmar else None,
        },
    }


def run_validation(verbose: bool = True) -> dict:
    if verbose:
        print("Loading basket...", flush=True)
    data = load_basket(verbose=verbose)
    results = {}
    for name in STRATEGY_REGISTRY:
        if verbose:
            print(f"Validating {name} ...", flush=True)
        results[name] = validate_strategy(name, data)
    out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "basket_size": len(data),
        "caveats": [
            "股票部分为当前龙头，存在幸存者偏差；ETF部分无此问题但仅覆盖有长历史的宽基/行业ETF",
            "未引入分钟级成交与冲击成本；滑点按固定比例",
            "验证标准: 成交>=30笔 且 期望收益95%置信下界>0 且 参数高原>=60% 且 正收益年份>=60%",
        ],
        "strategies": results,
    }
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    STRATEGY_STATUS_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def load_strategy_status() -> dict:
    if STRATEGY_STATUS_PATH.exists():
        return json.loads(STRATEGY_STATUS_PATH.read_text(encoding="utf-8"))
    return {"strategies": {}, "generated_at": None}


if __name__ == "__main__":
    res = run_validation()
    for k, v in res["strategies"].items():
        print(f"\n[{k}] {v['verdict'].upper()} - {v['reason']}")
        print("   stats:", v["stats"])
