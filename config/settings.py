"""Core configuration, asset profiles, and hard safety boundaries."""

import os
from dataclasses import dataclass
from pathlib import Path

# Hard safety boundary: Phase 1-3 strictly prohibit live broker order execution.
LIVE_TRADING_ENABLED: bool = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STORAGE_DIR = PROJECT_ROOT / "storage"
PARQUET_DIR = STORAGE_DIR / "parquet"
DUCKDB_PATH = STORAGE_DIR / "market_data.duckdb"
PAPER_DB_PATH = Path(os.environ.get("AQ_PAPER_DB", str(STORAGE_DIR / "paper_ledger.db")))

DEFAULT_INITIAL_CAPITAL: float = 100_000.0

REPORT_DIR = STORAGE_DIR / "reports"
SCAN_DIR = STORAGE_DIR / "scans"
REVIEW_DIR = STORAGE_DIR / "reviews"
STRATEGY_STATUS_PATH = STORAGE_DIR / "strategy_status.json"

# Account-level hard risk limits (enforced by risk.gate on every paper entry)
MAX_SECTOR_PCT: float = 0.40          # single sector/theme max share of equity
MAX_TOTAL_EXPOSURE_PCT: float = 0.85  # keep >= 15% cash
GAP_BUFFER_PCT: float = 0.02          # extra gap/slippage allowance used when sizing vs. stop
CORR_LIMIT: float = 0.80              # 60d return correlation above this halves the new position
DD_REDUCE_PCT: float = 0.08           # account drawdown from peak: halve new risk
DD_HALT_PCT: float = 0.15             # account drawdown from peak: no new entries
MIN_RR: float = 2.0                   # minimum reward/risk to allow an entry verdict
BENCHMARK_INDEX: str = "000300"       # CSI 300 for regime / relative strength


@dataclass(frozen=True)
class FeeConfig:
    """A-share realistic transaction cost model."""

    commission_rate: float = 0.00025  # 万2.5 双边佣金
    min_commission: float = 5.0       # 单笔最低 5 元 (ETF 实际部分券商免5，此处按保守标准)
    stamp_duty_rate: float = 0.0005   # 卖出印花税 0.05% (ETF 免印花税，由 AssetProfile 控制)
    transfer_fee_rate: float = 0.00001  # 过户费万0.1
    slippage_rate: float = 0.0005     # 默认滑点 0.05%


@dataclass(frozen=True)
class AssetProfile:
    """Transferable asset profile controlling weights, limit rules, and stop-loss."""

    name: str
    asset_type: str  # "etf" | "stock" | "index"
    limit_pct: float  # 0.10 for Main Board, 0.20 for STAR/ChiNext
    stop_loss_pct: float  # 0.08 standard, 0.10-0.12 for emotional high-vol stocks
    max_account_risk_pct: float  # Max account equity loss per trade if hard stop triggers
    max_position_pct: float  # Max single-position weight of total equity
    stamp_duty_exempt: bool  # True for ETFs
    lot_size: int = 100

    # 9-dimension analysis weight profile (sums to 1.0)
    dimension_weights: dict[str, float] | None = None


STAR50_ETF_PROFILE = AssetProfile(
    name="star50_etf",
    asset_type="etf",
    limit_pct=0.20,
    stop_loss_pct=0.08,
    max_account_risk_pct=0.02,  # 2% of 100k = 2,000 RMB max loss per trade -> 25% max pos at 8% stop
    max_position_pct=0.40,
    stamp_duty_exempt=True,
    dimension_weights={
        "macro": 0.15,
        "industry": 0.15,
        "fundamental": 0.10,
        "capital_flow": 0.15,
        "technical": 0.15,
        "wave": 0.10,
        "quant_factor": 0.10,
        "strategy": 0.05,
        "risk": 0.05,
    },
)

STANDARD_STOCK_PROFILE = AssetProfile(
    name="standard_stock",
    asset_type="stock",
    limit_pct=0.10,
    stop_loss_pct=0.08,
    max_account_risk_pct=0.02,
    max_position_pct=0.25,
    stamp_duty_exempt=False,
    dimension_weights={
        "macro": 0.10,
        "industry": 0.15,
        "fundamental": 0.20,
        "capital_flow": 0.15,
        "technical": 0.15,
        "wave": 0.05,
        "quant_factor": 0.10,
        "strategy": 0.05,
        "risk": 0.05,
    },
)

EMOTIONAL_STOCK_PROFILE = AssetProfile(
    name="emotional_stock",
    asset_type="stock",
    limit_pct=0.20,
    stop_loss_pct=0.12,  # 10%-12% hard stop for high-volatility sentiment names
    max_account_risk_pct=0.02,  # Keeps total account drawdown capped at ~2% despite wider stop
    max_position_pct=0.18,
    stamp_duty_exempt=False,
    dimension_weights={
        "macro": 0.05,
        "industry": 0.10,
        "fundamental": 0.05,
        "capital_flow": 0.25,
        "technical": 0.25,
        "wave": 0.10,
        "quant_factor": 0.10,
        "strategy": 0.05,
        "risk": 0.05,
    },
)

BROAD_ETF_PROFILE = AssetProfile(
    name="broad_etf", asset_type="etf", limit_pct=0.10, stop_loss_pct=0.08, max_account_risk_pct=0.02,
    max_position_pct=0.40, stamp_duty_exempt=True,
    dimension_weights={"macro": 0.15, "industry": 0.15, "fundamental": 0.10, "capital_flow": 0.15, "technical": 0.15,
                       "wave": 0.10, "quant_factor": 0.10, "strategy": 0.05, "risk": 0.05},
)

GROWTH_STOCK_PROFILE = AssetProfile(
    name="growth_stock", asset_type="stock", limit_pct=0.20, stop_loss_pct=0.08, max_account_risk_pct=0.02,
    max_position_pct=0.22, stamp_duty_exempt=False,
    dimension_weights={"macro": 0.10, "industry": 0.15, "fundamental": 0.15, "capital_flow": 0.15, "technical": 0.15,
                       "wave": 0.05, "quant_factor": 0.15, "strategy": 0.05, "risk": 0.05},
)

PROFILES: dict[str, AssetProfile] = {
    "star50_etf": STAR50_ETF_PROFILE,
    "broad_etf": BROAD_ETF_PROFILE,
    "standard_stock": STANDARD_STOCK_PROFILE,
    "growth_stock": GROWTH_STOCK_PROFILE,
    "emotional_stock": EMOTIONAL_STOCK_PROFILE,
}


def profile_for_symbol(symbol: str, asset_type: str) -> str:
    """Pick the default AssetProfile name: price-limit band (10% vs 20%) follows the board."""
    if asset_type == "etf":
        return "star50_etf" if symbol.startswith(("588", "589")) else "broad_etf"
    if asset_type == "stock":
        return "growth_stock" if symbol.startswith(("688", "689", "300", "301")) else "standard_stock"
    return "broad_etf"
