"""Launch both pages with a private external daily cache.

PYTHONPATH=src python -m risklens.daily_charts
Open http://127.0.0.1:8765/ (requires yfinance for market mode).
"""
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from risklens.chart_server import serve
from risklens.portfolio_chart import PortfolioCharts
from risklens.prices import YahooSource


class DailyCache:
    """One atomic file per request. Expire at midnight Japan time."""

    def __init__(self, source, directory=None):
        self.source = source
        self.directory = directory or Path.home() / ".cache" / "risklens" / "yahoo-v1"

    def today(self):
        return datetime.now(timezone(timedelta(hours=9))).date().isoformat()

    def close(self, ticker, start, end):
        day = self.today()
        key = hashlib.sha256(json.dumps([ticker, start, end]).encode()).hexdigest()
        path = self.directory / (key + ".json")
        try:
            data = json.loads(path.read_text())
            if data["day"] == day:
                return pd.Series(data["values"], index=pd.to_datetime(data["dates"]), dtype=float)
        except (FileNotFoundError, ValueError, TypeError, KeyError):
            pass
        s = self.source.close(ticker, start, end)
        dates = s.index.tz_localize(None).normalize()
        valid = s.dropna()
        if (dates.has_duplicates or dates.hasnans or valid.empty
                or not np.isfinite(valid).all() or (valid <= 0).any()):
            return s  # load_prices will raise with ticker and period context.
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        payload = {"day": day, "dates": dates.strftime("%Y-%m-%d").tolist(),
                   "values": [None if pd.isna(v) else float(v) for v in s]}
        with NamedTemporaryFile(mode="w", dir=self.directory, delete=False) as tmp:
            json.dump(payload, tmp, allow_nan=False)
        os.replace(tmp.name, path)
        return s


class DailyCharts(PortfolioCharts):
    source = DailyCache(YahooSource())


if __name__ == "__main__":
    serve(DailyCharts)
