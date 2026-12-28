"""Efficient upper branch in annual decimal units, in input column order."""
import json
import math

import numpy as np

from risklens.allocation import budget, minimum_variance, moments, quadratic


def point(mu, cov, weights):
    w = np.asarray(weights, dtype=float)
    if (w.shape != mu.shape or (w < -1e-10).any()
            or not np.isclose(w.sum(), 1, atol=1e-8, rtol=0)):
        raise ValueError("invalid long-only weights")
    w = np.clip(w, 0.0, None)
    return {"return": float(mu @ w), "volatility": float(np.sqrt(max(0., w @ cov @ w))),
            "weights": w.tolist()}


def _highest_return_weights(mu, cap):
    n = len(mu)
    if cap is None:
        return np.eye(n)[mu.argmax()]
    top = np.zeros(n, dtype=float)
    for idx in np.argsort(-mu):
        top[idx] = min(float(cap), max(0.0, 1.0 - top.sum()))
    return top


def frontier_json(returns, current, count=41, *, cap=None):
    if count < 2:
        raise ValueError("need at least two requested points")
    mu, cov = moments(returns)
    n = len(mu)
    bounds = None
    if cap is not None:
        if not math.isfinite(cap) or cap < (1.0 / n) - 1e-12 or cap > 1.0 + 1e-12:
            raise ValueError(
                f"実行不可能な上限制約です: {n} 銘柄で上限 {cap!r} は合計 100% を満たせません"
            )
        cap_f = min(1.0, max(1.0 / n, float(cap)))
        bounds = [(0.0, cap_f)] * n
        equal = np.full(n, 1.0 / n)
        low = equal.copy() if math.isclose(cap_f, 1.0 / n, abs_tol=1e-12) else quadratic(
            cov, equal, [{"type": "eq", "fun": budget}], bounds
        )
        high = _highest_return_weights(mu, cap_f)
    else:
        low = minimum_variance(cov)
        high = _highest_return_weights(mu, None)

    points = [point(mu, cov, low)]
    spread = float(mu @ high - mu @ low)
    if spread > 1e-12:
        direction = (mu - mu @ low) / spread
        for t in np.linspace(0, 1, count)[1:]:
            constraints = [{"type": "eq", "fun": budget},
                           {"type": "ineq", "fun": lambda w, t=t: direction @ w - t,
                            "jac": lambda w: direction}]
            w = quadratic(cov, (1 - t) * low + t * high, constraints, bounds)
            if direction @ w < t - 1e-7:
                raise ValueError("target missed")
            points.append(point(mu, cov, w))
    return json.dumps({"assets": list(returns.columns), "frontier": points,
                       "equal": point(mu, cov, np.full(n, 1 / n)),
                       "current": point(mu, cov, current)}, allow_nan=False)
