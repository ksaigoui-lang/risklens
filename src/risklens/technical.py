"""Trailing close indicators. EMA starts at first close, hidden for span-1 rows."""
import numpy as np
import pandas as pd


def indicators(close: pd.Series) -> pd.DataFrame:
    p = close.astype(float)
    if (p.empty or not p.index.is_monotonic_increasing or p.index.has_duplicates
            or not np.isfinite(p).all() or (p <= 0).any()):
        raise ValueError("expected ordered unique sessions and positive finite closes")
    out = pd.DataFrame(index=p.index)
    for n in (12, 26, 50, 200):
        out[f"ema{n}"] = p.ewm(span=n, adjust=False, min_periods=n).mean()
    for n in (20, 50, 200):
        out[f"sma{n}"] = p.rolling(n).mean()
    out["macd"] = out.ema12 - out.ema26
    out["signal"] = out.macd.ewm(span=9, adjust=False, min_periods=9).mean()
    out["histogram"] = out.macd - out.signal
    width = 2 * p.rolling(20).std(ddof=0)
    out["upper"] = out.sma20 + width
    out["lower"] = out.sma20 - width

    # Wilder smoothing seeded with the arithmetic mean of 14 changes.
    def smooth(changes):
        tail = changes.iloc[14:].copy()
        if not tail.empty:
            tail.iloc[0] = changes.iloc[1:15].mean()
        return tail.ewm(alpha=1/14, adjust=False).mean()

    gain = smooth(p.diff().clip(lower=0))
    loss = smooth((-p.diff()).clip(lower=0))
    total = gain + loss
    out["rsi"] = (100 * (gain / total)).mask(total == 0, 50)
    return out
