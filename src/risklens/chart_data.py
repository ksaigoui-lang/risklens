"""JSON rows on common sessions. Technicals in local currency, risk in JPY."""
import re

import pandas as pd

from risklens.prices import PriceSource, load_prices
from risklens.technical import indicators


def chart_json(source: PriceSource, ticker: str, start: str, end: str) -> str:
    ticker = ticker.strip().upper()
    if not re.fullmatch(r"(?:[A-Z]{1,6}(?:-[A-Z])?|[0-9]{3}[0-9A-Z]\.T)", ticker):
        raise ValueError("米国株または東証コード（例 7203.T）を指定してください")
    us = not ticker.endswith(".T")
    prices, fx = load_prices(source, [ticker], start, end, include_fx=us)
    data = pd.DataFrame({"close": prices[ticker]})
    if us:
        data["fx"] = fx
    data = data.dropna()
    data["jpy"] = data.close * data.get("fx", 1)
    data["drawdown"] = data.jpy / data.jpy.cummax() - 1
    data["vol20"] = data.jpy.pct_change().rolling(20).std(ddof=1) * 252**.5
    data["date"] = data.index.strftime("%Y-%m-%d")
    return data.join(indicators(data.close)).to_json(orient="records", double_precision=14)
