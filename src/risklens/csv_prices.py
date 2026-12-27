"""Local UTF-8 CSV. Keep real inputs outside the repository.

Use date,ticker,close or 日付,ティッカー,終値. Supply adjusted stock closes
and USDJPY=X in JPY per USD. Blank closes are missing observations.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from risklens.prices import PriceError


class CsvSource:
    def __init__(self, path: Path):
        try:
            rows = pd.read_csv(Path(path), encoding="utf-8-sig", dtype=str,
                               keep_default_na=False)
            rows = rows.rename(columns={"日付": "date", "ティッカー": "ticker", "終値": "close"})
            if not isinstance(rows.index, pd.RangeIndex) or sorted(rows.columns) != ["close", "date", "ticker"] or rows.empty:
                raise PriceError("expected date,ticker,close and data rows")
            rows["ticker"] = rows.ticker.str.strip()
            if rows.ticker.eq("").any() or not rows.date.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
                raise PriceError("expected ticker and YYYY-MM-DD")
            rows["date"] = pd.to_datetime(rows.date, format="%Y-%m-%d")
            rows["close"] = pd.to_numeric(rows.close.replace("", np.nan), errors="raise")
            prices = rows.close.dropna()
            if not np.isfinite(prices).all() or (prices <= 0).any():
                raise PriceError("expected finite positive closes")
            self._prices = rows.set_index(["ticker", "date"], verify_integrity=True).close.sort_index()
        except (OSError, ValueError) as exc:
            raise PriceError(f"CSV: {exc}") from exc

    def close(self, ticker: str, start: str, end: str) -> pd.Series:
        s = self._prices.loc[ticker]
        return s[(s.index >= start) & (s.index < end)]
