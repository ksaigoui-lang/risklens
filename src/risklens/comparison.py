"""Full-window comparison of aligned JPY simple returns. Risk-free rate zero."""
import numpy as np
import pandas as pd


def compare(returns: pd.DataFrame, benchmarks: pd.DataFrame) -> dict:
    if (min(returns.shape) < 2 or benchmarks.empty or not returns.index.equals(benchmarks.index)
            or returns.index.has_duplicates or not returns.index.is_monotonic_increasing):
        raise ValueError("need aligned unique sessions and multiple assets")
    for frame in (returns, benchmarks):
        if frame.columns.has_duplicates or not np.isfinite(frame.values).all() or (frame <= -1).any().any():
            raise ValueError("invalid columns or simple returns")
    if (benchmarks.nunique() < 2).any():
        raise ValueError("constant benchmark")
    wealth = (1 + returns).cumprod()
    drawdown = wealth / wealth.cummax().clip(lower=1) - 1
    metrics = {}
    for name, r in returns.items():
        sd = r.std() if r.nunique() > 1 else 0.
        metrics[name] = {
            "beta": {k: float(r.cov(b) / b.var()) for k, b in benchmarks.items()},
            "vol": float(sd * np.sqrt(252)),
            "dd": float(drawdown[name].min()),
            "sharpe": float(r.mean() * np.sqrt(252) / sd) if sd else None,
        }
    corr = returns.corr()
    return {"metrics": metrics, "correlation": corr.astype(object).where(corr.notna(), None).values.tolist()}
