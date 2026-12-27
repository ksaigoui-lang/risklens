"""Common close dates before returns, including both benchmark series."""
import json
import re

import numpy as np
import pandas as pd

from risklens.comparison import compare
from risklens.prices import load_prices

INDICES = ["^IXIC", "^N225"]


def demo_levels():
    """Eight fictional JPY paths with a shared shock regime in the last 60 sessions."""
    rng = np.random.default_rng(20261227)
    dates = pd.bdate_range(end="2026-12-25", periods=251)
    global_factor, us, jp = rng.standard_normal((3, 250))
    global_factor[:190] *= .004
    global_factor[190:] *= .022
    global_factor[190:195] -= .035
    factors = np.column_stack([global_factor + .005*us, global_factor + .005*jp])
    stocks = factors[:, np.arange(8) % 2] + .012*rng.standard_normal((250, 8))
    log_r = np.column_stack([stocks, factors])
    levels = np.exp(np.vstack([np.zeros(10), log_r.cumsum(axis=0)]))
    return pd.DataFrame(levels, index=dates, columns=list("ABCDEFGH") + INDICES)


def market_levels(source, tickers, start, end):
    if isinstance(tickers, str) or not 2 <= len(tickers) <= 8:
        raise ValueError("2〜8銘柄を指定してください")
    names = [s.strip().upper() for s in tickers]
    if len(set(names)) != len(names) or any(
        not re.fullmatch(r"[A-Z]{1,6}(?:-[A-Z])?|[0-9]{3}[0-9A-Z]\.T", s) for s in names
    ):
        raise ValueError("ティッカーの形式・重複を確認してください")
    prices, fx = load_prices(source, names + INDICES, start, end)
    levels = pd.DataFrame(prices).assign(rate=fx).dropna().tail(251)
    rate = levels.pop("rate")
    for name in levels:
        if not name.endswith(".T") and name != "^N225":
            levels[name] *= rate
    return levels


def comparison_json(levels, extensions=()):
    normalized = levels.div(levels.iloc[0]) * 100
    returns = levels.pct_change(fill_method=None).iloc[1:]
    assets = returns.drop(columns=INDICES)
    result = compare(assets, returns[INDICES])
    result.update(names=list(assets), dates=levels.index.strftime("%Y-%m-%d").tolist(),
                  paths=normalized[assets.columns].to_numpy().T.tolist())
    for extension in extensions:
        result.update(extension(assets))
    return json.dumps(result, allow_nan=False)


def market_json(source, tickers, start, end, extensions=()):
    return comparison_json(market_levels(source, tickers, start, end), extensions)
