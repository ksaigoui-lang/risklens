"""Non-overlapping allocation evaluation blocks on aligned JPY simple returns."""
import numpy as np
import pandas as pd

from risklens import compute_historical_var_es
from risklens.allocation import allocations
from risklens.prices import load_prices, YahooSource

SYMBOLS = ("AAPL", "MSFT", "7203.T", "6758.T")


def market_returns(start, end):
    prices, fx = load_prices(YahooSource(), SYMBOLS, start, end)
    frame = pd.concat([*prices.values(), fx], axis=1, sort=True).dropna()
    for name in SYMBOLS[:2]:
        frame[name] *= frame.iloc[:, -1]
    return frame.iloc[:, :-1].pct_change(fill_method=None).iloc[1:]


def walk_forward(returns, train=250, horizon=60):
    """Freeze weights and historical VaR per fold. Omit incomplete trailing folds."""
    if (min(train, horizon) < 2 or len(returns) < train + horizon
            or not returns.index.is_monotonic_increasing or returns.index.has_duplicates
            or not np.isfinite(returns.values).all() or (returns <= -1).any().any()):
        raise ValueError("need ordered, complete JPY simple returns for a full fold")
    rows = []
    for t in range(train, len(returns)-horizon+1, horizon):
        history = returns.iloc[t-train:t]
        test = returns.iloc[t:t+horizon]
        plans = allocations(history)
        n = history.shape[1]
        plans["equal"] = np.full(n, 1/n)
        for name, w in plans.items():
            limit = compute_historical_var_es(-(history @ w), base_value_jpy=1,
                                               confidence_level=.95).var_rate
            r = test @ w
            wealth = (1+r).cumprod()
            sd = r.std(ddof=1)
            rows.append(dict(train_end=history.index[-1], start=test.index[0], end=test.index[-1],
                             plan=name, weights=tuple(w), var95=limit, breaches=int((-r > limit).sum()),
                             vol=sd*np.sqrt(252), sharpe=r.mean()*np.sqrt(252)/sd if sd else None,
                             dd=(wealth/wealth.cummax().clip(lower=1)-1).min()))
    return pd.DataFrame(rows)
