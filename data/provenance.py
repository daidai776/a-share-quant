"""Data acquisition, provenance tracking, staleness detection and dual-source cross-validation.

Primary  : AKShare / Sina daily bars (no push2 rate limit)
Secondary: BaoStock daily bars (independent source, used to verify and to patch a lagging last bar)
"""

from __future__ import annotations

import json
import socket
import time as _time
from dataclasses import asdict, dataclass
from datetime import datetime, time, timedelta
from typing import Literal

import akshare as ak
import baostock as bs
import duckdb
import pandas as pd

from config.settings import DUCKDB_PATH, PARQUET_DIR

socket.setdefaulttimeout(20)

AssetType = Literal["etf", "index", "stock"]
Adjust = Literal["qfq", "hfq", "none", "split_qfq"]
COLS = ["date", "open", "high", "low", "close", "volume", "amount"]


@dataclass(frozen=True)
class DataProvenance:
    """Mandatory data lineage metadata attached to every market dataset."""

    symbol: str
    asset_type: str
    source: str
    secondary_source: str | None
    timestamp: str
    freshness: Literal["realtime", "delayed_15m", "eod_close"]
    adjust: str
    cross_verified: Literal["true", "false", "failed"]
    max_close_diff_pct: float | None = None
    overlap_bars: int = 0
    last_bar_date: str = ""
    expected_last_bar: str = ""
    is_stale: bool = False
    patched_bars: int = 0
    from_cache: bool = False
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------------- helpers
def exchange_prefix(symbol: str, asset_type: AssetType) -> str:
    """Return 'sh' / 'sz' for a symbol. Stock 000xxx is Shenzhen, index 000xxx is Shanghai."""
    if asset_type == "index":
        return "sz" if symbol.startswith("399") else "sh"
    if asset_type == "etf":
        return "sh" if symbol.startswith(("5", "6")) else "sz"
    if symbol.startswith(("6", "9")):
        return "sh"
    if symbol.startswith(("0", "2", "3")):
        return "sz"
    raise ValueError(f"Unsupported stock code (Beijing exchange or unknown): {symbol}")


def _is_cn_trading_day(d) -> bool:
    """True if `d` is a Monday-Friday non-holiday in Mainland China (falls back to weekday check for unmodelled years)."""
    if d.weekday() >= 5:
        return False
    try:
        from chinese_calendar import is_holiday
        return not is_holiday(d)
    except Exception:  # noqa: BLE001
        return True


def expected_last_bar(now: datetime | None = None) -> str:
    """Latest Mainland China trading day whose close should already be published (uses chinesecalendar)."""
    now = now or datetime.now()
    d = now.date()
    if not (_is_cn_trading_day(d) and now.time() >= time(15, 30)):
        d -= timedelta(days=1)
        while not _is_cn_trading_day(d):
            d -= timedelta(days=1)
    return d.isoformat()


def actual_adjust(asset_type: AssetType, requested: Adjust) -> Adjust:
    """Index bars are unadjusted; ETF bars use deterministic split_qfq unless 'none' is explicitly requested."""
    if asset_type == "index":
        return "none"
    if asset_type == "etf":
        return "none" if requested == "none" else "split_qfq"
    return requested


def _etf_limit_pct(symbol: str, dt: str) -> float:
    """Statutory daily price-limit band for Mainland China ETFs (10% standard, 20% STAR/ChiNext post-2020-08-24)."""
    if symbol.startswith(("588", "589")):
        return 0.20
    if symbol in {"159915", "159949", "159952", "159977", "159967"} and dt >= "2020-08-24":
        return 0.20
    return 0.10


def adjust_etf_splits(df: pd.DataFrame, symbol: str) -> tuple[pd.DataFrame, list[dict]]:
    """
    Deterministic board-limit-aware backward forward-adjustment (qfq) for ETF splits and large ex-dividends.
    Only triggers when open[i] / close[i-1] falls strictly outside the statutory price-limit band + 2.5% buffer.
    """
    out = df.copy().reset_index(drop=True)
    events: list[dict] = []
    if len(out) < 2:
        return out, events

    for col in ("open", "high", "low", "close", "volume"):
        out[col] = out[col].astype(float)

    for i in range(1, len(out)):
        prev_c = float(out.at[i - 1, "close"])
        cur_o = float(out.at[i, "open"])
        dt = str(out.at[i, "date"])
        if prev_c <= 0 or cur_o <= 0:
            continue
        r = cur_o / prev_c
        lim = _etf_limit_pct(symbol, dt)
        if (1.0 - lim - 0.025) <= r <= (1.0 + lim + 0.025):
            continue

        if r < 1.0:
            inv = 1.0 / r
            k = round(inv)
            if k in (2, 3, 4, 5, 10) and abs(inv - k) / k <= 0.06:
                factor = 1.0 / k
            else:
                factor = r
        else:
            k = round(r)
            if k in (2, 3, 4, 5, 10) and abs(r - k) / k <= 0.06:
                factor = float(k)
            else:
                factor = r

        out.loc[: i - 1, ["open", "high", "low", "close"]] *= factor
        out.loc[: i - 1, "volume"] /= factor
        events.append({"date": dt, "raw_ratio": round(r, 4), "factor": round(factor, 6)})

    return out, events


def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    for col in ["open", "high", "low", "close", "volume", "amount"]:
        out[col] = pd.to_numeric(out[col], errors="coerce") if col in out.columns else 0.0
    out = out.dropna(subset=["date", "open", "high", "low", "close"])
    out = out.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    return out[COLS]


def _retry(fn, tries: int = 3, delay: float = 1.5):
    last: Exception | None = None
    for i in range(tries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - surface the last error after retries
            last = exc
            _time.sleep(delay * (i + 1))
    raise last  # type: ignore[misc]


# ----------------------------------------------------------------------------- fetchers
def fetch_sina_daily(symbol: str, asset_type: AssetType, start_date: str, end_date: str, adjust: Adjust = "qfq") -> pd.DataFrame:
    prefixed = exchange_prefix(symbol, asset_type) + symbol
    if asset_type == "etf":
        raw = _retry(lambda: ak.fund_etf_hist_sina(symbol=prefixed), tries=2)
    elif asset_type == "index":
        raw = _retry(lambda: ak.index_zh_daily_sina(symbol=prefixed), tries=2)
    else:
        adj = "" if adjust == "none" else adjust
        raw = ak.stock_zh_a_hist_sina(symbol=prefixed, adjust=adj)
    df = _normalize_df(raw)
    return df[(df["date"] >= start_date) & (df["date"] <= end_date)].reset_index(drop=True)


def fetch_baostock_daily(symbol: str, asset_type: AssetType, start_date: str, end_date: str, adjust: Adjust = "none") -> pd.DataFrame:
    code = f"{exchange_prefix(symbol, asset_type)}.{symbol}"
    flag = {"qfq": "2", "hfq": "1", "none": "3", "split_qfq": "3"}[adjust]
    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"BaoStock login failed: {lg.error_msg}")
    try:
        rs = bs.query_history_k_data_plus(
            code, "date,open,high,low,close,volume,amount",
            start_date=start_date, end_date=end_date, frequency="d", adjustflag=flag,
        )
        if rs.error_code != "0":
            raise RuntimeError(f"BaoStock query failed for {code}: {rs.error_msg}")
        rows = []
        while rs.next():
            rows.append(rs.get_row_data())
        if not rows:
            return pd.DataFrame(columns=COLS)
        return _normalize_df(pd.DataFrame(rows, columns=rs.fields))
    finally:
        bs.logout()


# ----------------------------------------------------------------------------- verification
def cross_validate_ohlcv(primary: pd.DataFrame, secondary: pd.DataFrame, tolerance_pct: float = 0.015, min_coverage: float = 0.9):
    """Return (status, max_diff, overlap_bars, note). Only overlapping dates are compared."""
    if secondary.empty:
        return "false", None, 0, "Secondary source returned no rows; unverified."
    m = pd.merge(primary[["date", "close"]], secondary[["date", "close"]], on="date", suffixes=("_p", "_s"))
    if m.empty:
        return "false", None, 0, "No overlapping dates between sources."
    coverage = len(m) / max(min(len(primary), len(secondary)), 1)
    diff = ((m["close_p"] - m["close_s"]).abs() / m["close_s"].replace(0, pd.NA)).dropna()
    max_diff = float(diff.max())
    if max_diff > tolerance_pct:
        return "failed", max_diff, len(m), f"Max close divergence {max_diff:.4%} > tolerance {tolerance_pct:.2%}."
    if coverage < min_coverage:
        return "false", max_diff, len(m), f"Overlap coverage {coverage:.0%} below {min_coverage:.0%}."
    return "true", max_diff, len(m), f"Verified over {len(m)} bars (max diff {max_diff:.4%})."


# ----------------------------------------------------------------------------- main entry
def _cache_paths(symbol: str, asset_type: str, adj: str):
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    base = PARQUET_DIR / f"{symbol}_{asset_type}_{adj}"
    return base.with_suffix(".parquet"), base.with_suffix(".json")


def load_and_verify_daily(
    symbol: str,
    asset_type: AssetType,
    start_date: str,
    end_date: str,
    adjust: Adjust = "qfq",
    tolerance_pct: float = 0.015,
    verify: bool = True,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, DataProvenance]:
    """Fetch primary data, verify against BaoStock, patch a lagging last bar, persist to Parquet/DuckDB."""
    adj = actual_adjust(asset_type, adjust)
    exp_last = expected_last_bar()
    pq_path, meta_path = _cache_paths(symbol, asset_type, adj)

    # ---- same-day cache (keeps the free data sources from being hammered)
    if use_cache and pq_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            cached = pd.read_parquet(pq_path)
            fresh_today = meta.get("fetched_date") == datetime.now().strftime("%Y-%m-%d")
            has_range = str(meta.get("requested_start", "9999")) <= start_date
            verified_ok = (not verify) or meta["provenance"].get("cross_verified") == "true"
            if fresh_today and has_range and verified_ok and meta["provenance"]["last_bar_date"] >= exp_last:
                sub = cached[(cached["date"] >= start_date) & (cached["date"] <= end_date)].reset_index(drop=True)
                prov = DataProvenance(**{**meta["provenance"], "from_cache": True})
                return sub, prov
        except Exception:  # noqa: BLE001 - a corrupt cache must never break a run
            pass

    primary_source = "akshare_sina"
    fallback_note = ""
    try:
        primary = fetch_sina_daily(symbol, asset_type, start_date, end_date, adjust=adj)
    except Exception as sina_exc:  # noqa: BLE001
        primary = fetch_baostock_daily(symbol, asset_type, start_date, end_date, adjust=adj)
        primary_source = "baostock"
        fallback_note = f"Primary sina unavailable ({type(sina_exc).__name__}); fell back to baostock (single-source unverified)."
    if primary.empty:
        raise ValueError(f"Primary source ({primary_source}) returned no data for {symbol} ({asset_type}).")

    status: Literal["true", "false", "failed"] = "false"
    max_diff: float | None = None
    overlap = 0
    patched = 0
    secondary_name: str | None = None
    notes = fallback_note

    if verify and primary_source == "akshare_sina":
        try:
            sec = fetch_baostock_daily(symbol, asset_type, start_date, end_date, adjust=adj)
            secondary_name = "baostock"
            status, max_diff, overlap, notes = cross_validate_ohlcv(primary, sec, tolerance_pct)
            # Sina's ETF feed can trail by one session: patch only from a verified secondary source.
            if status == "true":
                newer = sec[sec["date"] > primary["date"].iloc[-1]]
                if not newer.empty:
                    primary = pd.concat([primary, newer], ignore_index=True)
                    patched = len(newer)
                    notes += f" Patched {patched} newer bar(s) from baostock."
        except Exception as exc:  # noqa: BLE001
            notes = f"Secondary source unavailable ({type(exc).__name__}); data NOT cross-verified."
    else:
        notes = "Verification skipped (scan mode); finalists are re-verified in deep analysis."

    if asset_type == "etf" and adj == "split_qfq":
        primary, split_events = adjust_etf_splits(primary, symbol)
        if split_events:
            notes += (
                f" Applied {len(split_events)} ETF split/ex-div adjustment(s): "
                + ", ".join(f"{e['date']}x{e['factor']}" for e in split_events)
                + "."
            )

    last_bar = str(primary["date"].iloc[-1])
    stale = last_bar < exp_last
    if stale:
        notes += f" STALE: last bar {last_bar} < expected {exp_last} (holidays not modelled)."

    prov = DataProvenance(
        symbol=symbol, asset_type=asset_type, source=primary_source, secondary_source=secondary_name,
        timestamp=f"{last_bar} 15:00:00 CST (fetched {datetime.now().strftime('%Y-%m-%d %H:%M:%S')})",
        freshness="eod_close", adjust=adj, cross_verified=status, max_close_diff_pct=max_diff,
        overlap_bars=overlap, last_bar_date=last_bar, expected_last_bar=exp_last, is_stale=stale,
        patched_bars=patched, notes=notes.strip(),
    )

    primary.to_parquet(pq_path, index=False)
    meta_path.write_text(
        json.dumps({"fetched_date": datetime.now().strftime("%Y-%m-%d"), "requested_start": start_date, "provenance": prov.to_dict()}, ensure_ascii=False),
        encoding="utf-8",
    )
    try:
        con = duckdb.connect(str(DUCKDB_PATH))
        try:
            con.execute(f"CREATE OR REPLACE TABLE daily_{asset_type}_{symbol}_{adj} AS SELECT * FROM read_parquet('{pq_path.as_posix()}')")
        finally:
            con.close()
    except Exception:  # noqa: BLE001 - DuckDB is a convenience index; Parquet remains the source of truth
        pass
    return primary, prov
