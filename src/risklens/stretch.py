"""Latest trailing close positions. All windows count valid sessions."""
import math

import numpy as np
import pandas as pd

from risklens.technical import indicators

WINDOWS = {"rsi14": 15, "sma200_gap_pct": 200, "percent_b": 20, "z20": 251}


def stretch(close: pd.Series) -> dict:
    """Use the last 250 daily log returns including the last 20, ddof=1."""
    p = close.astype(float)
    last = indicators(p).iloc[-1]
    values = {"rsi14": last.rsi, "sma200_gap_pct": 100 * (p.iloc[-1]/last.sma200 - 1)}
    width = last.upper - last.lower
    if width > 0 and p.tail(20).nunique() > 1:
        values["percent_b"] = (p.iloc[-1]-last.lower)/width
    if len(p) >= 251:
        r = np.log(p.iloc[-250:].to_numpy() / p.iloc[-251:-1].to_numpy())
        sd = r.std(ddof=1)
        if sd > np.finfo(float).eps:
            values["z20"] = (r[-20:].sum() - 20*r.mean()) / (math.sqrt(20)*sd)
    result = {}
    for key, minimum in WINDOWS.items():
        value = values.get(key)
        if value is not None and math.isfinite(value):
            result[key] = {"value": float(value), "status": "ok"}
        else:
            reason = "履歴不足" if len(p) < minimum else "算出不可（分散ゼロ）"
            result[key] = {"value": None, "status": reason}
    return result
