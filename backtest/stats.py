"""Statistical tests for trade samples: is the expectancy distinguishable from zero?

Trades from different, highly correlated instruments are NOT independent, so the confidence interval
uses a cluster bootstrap (resample whole calendar quarters) instead of a plain per-trade bootstrap.
"""

from __future__ import annotations

from collections import defaultdict
import math

import numpy as np


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def deflated_sharpe_ratio(returns: list[float] | np.ndarray, n_trials: int = 1) -> dict:
    """
    Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR): probability that the observed Sharpe
    exceeds the expected maximum Sharpe from `n_trials` random trials, adjusted for skewness & kurtosis.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 10 or float(r.std(ddof=1)) == 0.0:
        return {"n": n, "sharpe_per_bar": 0.0, "dsr_prob": 0.0, "n_trials": n_trials}

    mean = float(r.mean())
    std = float(r.std(ddof=1))
    sr = mean / std
    z = (r - mean) / std
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))

    # Expected maximum Sharpe under null across n_trials independent strategies
    if n_trials <= 1:
        sr_star = 0.0
    else:
        euler_gamma = 0.5772156649
        # Approximate inverse normal for 1 - 1/N via Abramowitz & Stegun / log asymptotic
        def _inv_norm(p: float) -> float:
            t = math.sqrt(-2.0 * math.log(max(1.0 - p, 1e-12)))
            return t - (2.515517 + 0.802853 * t + 0.010328 * t * t) / (1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t)

        z1 = _inv_norm(1.0 - 1.0 / n_trials)
        z2 = _inv_norm(1.0 - 1.0 / (n_trials * math.e))
        sr_star = ((1.0 - euler_gamma) * z1 + euler_gamma * z2) / math.sqrt(max(n - 1, 1))

    denom_sq = max(1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr ** 2), 1e-9)
    z_stat = (sr - sr_star) * math.sqrt(n - 1) / math.sqrt(denom_sq)
    return {
        "n": n,
        "sharpe_per_bar": round(sr, 4),
        "sr_benchmark_null": round(sr_star, 4),
        "skew": round(skew, 3),
        "kurtosis": round(kurt, 3),
        "dsr_prob": round(_norm_cdf(z_stat), 4),
        "n_trials": n_trials,
    }


def purged_walk_forward_splits(
    n_bars: int,
    n_folds: int = 4,
    train_bars: int = 252,
    embargo_bars: int = 10,
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Generate rolling Walk-Forward (train_slice, test_slice) with an embargo gap to prevent label leakage."""
    usable = n_bars - train_bars - embargo_bars
    if usable < n_folds * 20:
        return []
    test_step = usable // n_folds
    splits: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for k in range(n_folds):
        tr_start = k * test_step
        tr_end = tr_start + train_bars
        te_start = tr_end + embargo_bars
        te_end = min(te_start + test_step, n_bars)
        if te_end - te_start >= 10:
            splits.append(((tr_start, tr_end), (te_start, te_end)))
    return splits


def _cluster_ci(returns: np.ndarray, groups: list[str], n_boot: int, seed: int) -> tuple[float, float]:
    by: dict[str, list[float]] = defaultdict(list)
    for r, g in zip(returns, groups):
        by[g].append(r)
    keys = list(by)
    sums = np.array([np.sum(by[k]) for k in keys])
    cnts = np.array([len(by[k]) for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def trade_stats(returns_pct: list[float], groups: list[str] | None = None, n_boot: int = 4000, seed: int = 7) -> dict:
    r = np.asarray(returns_pct, dtype=float)
    n = len(r)
    if n == 0:
        return {"n": 0}
    mean = float(r.mean())
    std = float(r.std(ddof=1)) if n > 1 else 0.0
    wins, losses = r[r > 0], r[r <= 0]
    out = {
        "n": n, "win_rate_pct": round(float((r > 0).mean() * 100), 1), "mean_pct": round(mean, 3),
        "median_pct": round(float(np.median(r)), 3),
        "avg_win_pct": round(float(wins.mean()), 3) if len(wins) else 0.0,
        "avg_loss_pct": round(float(losses.mean()), 3) if len(losses) else 0.0,
        "profit_loss_ratio": round(float(wins.mean() / abs(losses.mean())), 2) if len(wins) and len(losses) and losses.mean() != 0 else None,
        "t_stat_naive": round(mean / (std / np.sqrt(n)), 2) if std > 0 and n > 1 else None,
    }
    if n >= 5:
        if groups is not None and len(set(groups)) >= 5:
            lo, hi = _cluster_ci(r, groups, n_boot, seed)
            out["ci_method"] = "cluster_bootstrap_by_quarter"
            out["n_clusters"] = len(set(groups))
        else:
            rng = np.random.default_rng(seed)
            boots = rng.choice(r, size=(n_boot, n), replace=True).mean(axis=1)
            lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
            out["ci_method"] = "iid_bootstrap"
        out["mean_ci95_low"], out["mean_ci95_high"] = round(lo, 3), round(hi, 3)
    return out


def strategy_verdict(
    stats: dict, plateau_share: float, positive_year_share: float, etf_only_mean: float | None = None,
    oos_mean: float | None = None, bear_years_mean: float | None = None, min_trades: int = 30,
) -> tuple[str, str]:
    """validated / unproven / rejected / insufficient — with bear-market stress gate."""
    n = stats.get("n", 0)
    if n < min_trades:
        return "insufficient", f"样本不足: {n} 笔 < {min_trades} 笔，无法判断有效性"
    low = stats.get("mean_ci95_low")
    if stats["mean_pct"] <= 0:
        return "rejected", f"期望收益 {stats['mean_pct']}% ≤ 0"
    reasons = []
    if low is None or low <= 0:
        reasons.append(f"期望收益95%置信下界 {low}% ≤ 0 (聚类自助法, 与零无统计差异)")
    if plateau_share < 0.6:
        reasons.append(f"参数高原仅 {plateau_share:.0%} 组合为正(<60%)，疑似过拟合")
    if positive_year_share < 0.6:
        reasons.append(f"仅 {positive_year_share:.0%} 的年份为正(<60%)，稳定性不足")
    if etf_only_mean is not None and etf_only_mean <= 0:
        reasons.append(f"仅ETF子样本期望 {etf_only_mean}% ≤ 0 (排除个股幸存者偏差后不成立)")
    if oos_mean is not None and oos_mean <= 0:
        reasons.append(f"2023年后样本外期望 {oos_mean}% ≤ 0")
    if bear_years_mean is not None and bear_years_mean < -2.0:
        reasons.append(f"熊市压力年(2018/2022/2023)单笔均值 {bear_years_mean}% < -2.0%，抗熊能力不合格")
    if reasons:
        return "unproven", "; ".join(reasons)
    return "validated", (f"{n} 笔, 期望 {stats['mean_pct']}% (聚类95%CI下界 {low}%), 参数高原 {plateau_share:.0%}, "
                         f"正收益年份 {positive_year_share:.0%}, ETF子样本 {etf_only_mean}%, 2023后样本外 {oos_mean}%, 熊市年均值 {bear_years_mean}%")
