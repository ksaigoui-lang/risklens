"""Keyless FRED daily observations. DGS10 is percent, DEXJPUS is JPY/USD
(New York noon buying rate, not the Yahoo close). Never fill holidays.
"""
from datetime import date
from urllib.request import urlopen

import numpy as np
import pandas as pd

from risklens.prices import PriceError


def fred_series(code: str, start: str, end: str) -> pd.Series:
    """Fetch one supported series for ISO dates [start, end)."""
    if code not in ("DEXJPUS", "DGS10") or date.fromisoformat(start) >= date.fromisoformat(end):
        raise PriceError("expected DEXJPUS or DGS10 and start < end")
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
    try:
        with urlopen(url, timeout=20) as response:
            frame = pd.read_csv(response, na_values=["."], keep_default_na=False,
                                na_filter=True, dtype=str)
        if list(frame) != ["observation_date", code]:
            raise ValueError("unexpected FRED columns")
        frame.index = pd.to_datetime(frame.observation_date, format="%Y-%m-%d")
        if frame.index.hasnans or frame.index.has_duplicates:
            raise ValueError("invalid FRED dates")
        values = pd.to_numeric(frame[code].replace("", np.nan)).sort_index()
        values = values[(values.index >= start) & (values.index < end)]
        valid = values.dropna()
        if valid.empty or not np.isfinite(valid).all() or (code == "DEXJPUS" and (valid <= 0).any()):
            raise ValueError("invalid or absent observations")
        return values
    except Exception as exc:
        raise PriceError(f"FRED {code}: {exc}") from exc
