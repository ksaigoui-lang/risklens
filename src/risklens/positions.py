"""JSON-ready single-symbol snapshots. Current metrics are never backdated."""
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

from risklens.prices import PriceError, load_prices
from risklens.stretch import WINDOWS, stretch
from risklens.valuation import YahooMetrics, valuation


def symbol_position(ticker, *, prices=None, fundamentals=None):
    """Get latest completed closes and independently dated provider metrics."""
    ticker = ticker.strip().upper()
    if not ticker:
        raise ValueError("ticker required")
    if prices is None:
        prices = YahooMetrics()
    if fundamentals is None:
        fundamentals = prices
    jp = ticker.endswith(".T")
    now = datetime.now(ZoneInfo("Asia/Tokyo" if jp else "America/New_York"))
    cutoff = time(15, 30) if jp else time(16)
    end = now.date() + timedelta(days=int(now.time() >= cutoff))
    quality = []
    as_of = None
    try:
        series, _ = load_prices(prices, [ticker], (end-timedelta(days=730)).isoformat(),
                                end.isoformat(), include_fx=False)
        raw = series[ticker]
        close = raw.dropna()
        if len(raw) != len(close):
            quality.append("終値欠損日を除外")
        as_of = close.index[-1].date().isoformat()
        measures = stretch(close)
    except PriceError:
        measures = {k: {"value": None, "status": "取得不可"} for k in WINDOWS}
    snapshot = valuation(fundamentals, ticker)
    if snapshot["as_of"] and as_of and snapshot["as_of"] != as_of:
        quality.append("終値と倍率の基準日が異なる")
    for section, fields in (("stretch", measures), ("valuation", snapshot["metrics"])):
        for key, field in fields.items():
            if field["status"] != "ok":
                quality.append(f"{section}.{key} {field['status']}")
    return {"ticker": ticker, "as_of": as_of, "stretch": measures,
            "valuation": snapshot["metrics"], "valuation_as_of": snapshot["as_of"],
            "data_quality": quality}
