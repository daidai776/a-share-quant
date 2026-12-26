"""Backward-compatible shim: use decision.context.build_context for the full research context."""

from decision.context import build_context, fetch_stock_fundamentals  # noqa: F401


def build_snapshot(symbol: str = "588000", asset_type: str = "etf", profile_name: str | None = None) -> dict:
    ctx = build_context(symbol, asset_type, profile_name)
    skip = {"raw", "frame", "profile", "last"}
    snap = {k: v for k, v in ctx.items() if k not in skip}
    snap["latest_bar"] = {k: (float(v) if hasattr(v, "__float__") and not isinstance(v, str) else v) for k, v in ctx["last"].items()}
    return snap
