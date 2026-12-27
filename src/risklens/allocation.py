"""Long-only historical JPY allocation. Annual arithmetic means, zero risk-free rate."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def moments(returns: pd.DataFrame):
    if (min(returns.shape) < 2 or returns.columns.has_duplicates
            or returns.index.has_duplicates or not np.isfinite(returns.to_numpy(float)).all()):
        raise ValueError("need complete aligned daily JPY returns and unique assets/dates")
    values = returns.to_numpy(float)
    cov = np.cov(values, rowvar=False, ddof=1) * 252
    if np.any(cov.diagonal() <= 0):
        raise ValueError("zero variance asset")
    return values.mean(axis=0) * 252, cov


def solve(fun, jac, start, constraints=(), bounds=None):
    result = minimize(fun, start, jac=jac, method="SLSQP", constraints=constraints,
                      bounds=bounds or [(0, None)] * len(start),
                      options={"ftol": 1e-12, "maxiter": 1000})
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"optimization failed: {result.message}")
    return result.x


def quadratic(cov, start, constraints, bounds=None):
    matrix = cov / np.max(cov.diagonal())
    return solve(lambda x: x @ matrix @ x, lambda x: 2 * matrix @ x,
                 start, constraints, bounds)


def budget(x):
    return x.sum() - 1


def minimum_variance(cov):
    n = len(cov)
    return quadratic(cov, np.full(n, 1/n), [{"type": "eq", "fun": budget}])


def maximum_sharpe(mu, cov):
    # For nonpositive means the triangle inequality makes a single asset optimal.
    vertices = np.eye(len(mu))
    if mu.max() <= 0:
        return vertices[np.argmax(mu / np.sqrt(cov.diagonal()))]
    # Homogeneous rescaling: fix positive excess return and minimize variance.
    m = mu / mu.max()
    x = quadratic(cov, vertices[mu.argmax()],
                  [{"type": "eq", "fun": lambda y: m @ y - 1, "jac": lambda y: m}])
    w = x / x.sum()
    if w @ cov @ w <= 1e-14 * cov.diagonal().max():
        raise ValueError("Sharpe undefined at zero volatility")
    return w


def risk_parity(cov):
    # First order condition x_i (C x)_i = 1. Normalize after solving.
    c = cov / cov.diagonal().max()
    x = solve(lambda y: .5 * y @ c @ y - np.log(y).sum(),
              lambda y: c @ y - 1/y, np.ones(len(c)),
              bounds=[(1e-10, None)] * len(c))
    if not np.allclose(x * (c @ x), 1, atol=1e-5):
        raise ValueError("equal risk contributions unavailable")
    return x / x.sum()


def allocations(returns):
    mu, cov = moments(returns)
    return {"minimum": minimum_variance(cov), "sharpe": maximum_sharpe(mu, cov),
            "parity": risk_parity(cov)}
