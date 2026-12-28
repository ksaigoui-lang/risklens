"""Average pairwise trailing correlations by endpoint around a named month."""
from itertools import combinations

import numpy as np
import pandas as pd


def crisis_windows(returns, month):
    m = pd.Period(month, freq="M")
    idx = returns.index
    if (not idx.is_monotonic_increasing or idx.has_duplicates or len(returns.columns) < 2
            or returns.columns.has_duplicates or not np.isfinite(returns.values).all()):
        raise ValueError("need aligned finite returns")
    periods = idx.to_period("M")
    before, during, after = idx[periods < m][-60:], idx[periods == m], idx[periods > m][:60]
    if len(before) != 60 or not len(during) or len(after) != 60:
        raise ValueError("missing event or surrounding periods")
    pairs = pd.concat([returns[a].rolling(60).corr(returns[b])
                       for a, b in combinations(returns, 2)], axis=1)
    for name, days in zip(("直前", "当月", "直後"), (before, during, after)):
        sample = pairs.loc[days]
        if not np.isfinite(sample.values).all():
            raise ValueError("insufficient history or undefined pair")
        yield name, days[0].date(), days[-1].date(), len(days), sample.values.mean()


def print_table(returns):
    for month in ("2024-08", "2020-03"):
        for label, start, end, n, mean in crisis_windows(returns, month):
            print(f"| {month} | {label} | {start} | {end} | {n} | {mean:.4f} |")


if __name__ == "__main__":
    from risklens.walk_forward import market_returns
    print_table(market_returns("2019-01-01", "2026-12-26"))
