"""Efficient upper branch in annual decimal units, in input column order."""
import json

import numpy as np

from risklens.allocation import budget, minimum_variance, moments, quadratic


def point(mu, cov, weights):
    w = np.asarray(weights, dtype=float)
    if (w.shape != mu.shape or (w < 0).any()
            or not np.isclose(w.sum(), 1, atol=1e-8, rtol=0)):
        raise ValueError("invalid long-only weights")
    return {"return": float(mu @ w), "volatility": float(np.sqrt(max(0., w @ cov @ w))),
            "weights": w.tolist()}


def frontier_json(returns, current, count=41):
    if count < 2:
        raise ValueError("need at least two requested points")
    mu, cov = moments(returns)
    n = len(mu)
    low = minimum_variance(cov)
    points = [point(mu, cov, low)]
    spread = mu.max() - mu @ low
    if spread > 1e-12:
        direction = (mu - mu @ low) / spread
        high = np.eye(n)[mu.argmax()]
        for t in np.linspace(0, 1, count)[1:]:
            constraints = [{"type": "eq", "fun": budget},
                           {"type": "ineq", "fun": lambda w, t=t: direction @ w - t,
                            "jac": lambda w: direction}]
            w = quadratic(cov, (1-t)*low + t*high, constraints)
            if direction @ w < t - 1e-7:
                raise ValueError("target missed")
            points.append(point(mu, cov, w))
    return json.dumps({"assets": list(returns.columns), "frontier": points,
                       "equal": point(mu, cov, np.full(n, 1/n)),
                       "current": point(mu, cov, current)}, allow_nan=False)
