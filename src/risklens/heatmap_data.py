"""JPY values and decimal returns for calendar and holdings views."""
import math

from risklens.jpy_returns import AlignedJpyReturnPanel


def _finite(value):
    return float(value) if math.isfinite(value) else None


def pnl_calendar(panel: AlignedJpyReturnPanel) -> list[dict]:
    """Daily hypothetical PnL on the panel's fixed base, without calendar fills."""
    r = panel.portfolio_returns
    pnl = panel.portfolio_pnl_jpy
    if not r.index.equals(pnl.index) or r.index.has_duplicates or not r.index.is_monotonic_increasing:
        raise ValueError("expected aligned unique dates")
    entries = []
    for date, amount, rate in zip(r.index, pnl, r):
        value = _finite(amount)
        change = _finite(rate) if panel.total_base_value_jpy > 0 else None
        entries.append({"date": date.date().isoformat(), "pnl_jpy": value, "return_rate": change,
                        "status": "ok" if value is not None and change is not None else "取得不可"})
    return entries


def holdings_heatmap(panel: AlignedJpyReturnPanel) -> list[dict]:
    """Input JPY valuations paired with the last common session's JPY returns.

    The return date need not equal the valuation date. Cash has a defined zero return.
    """
    rows = []
    for symbol, base in panel.base_values_jpy.items():
        rate = None
        if not panel.returns_df.empty and symbol in panel.returns_df:
            rate = _finite(panel.returns_df[symbol].iloc[-1])
        value = _finite(base)
        rows.append({"symbol": symbol, "value_jpy": value, "return_rate": rate,
                     "return_date": panel.end_date,
                     "status": "ok" if value is not None and rate is not None else "取得不可"})
    return rows
