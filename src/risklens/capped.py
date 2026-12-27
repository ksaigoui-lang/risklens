"""Long-only allocations with a uniform issuer cap. The lab UI remains uncapped."""
from itertools import combinations
from math import comb

import numpy as np

from risklens.allocation import budget, moments, quadratic, solve


def _best_vertex(mu, cov, cap):
    # For nonpositive feasible means a best vertex exists by the triangle inequality.
    n = len(mu)
    k = int(1 / cap)
    rest = 1 - k * cap
    if comb(n, k) * (n-k if rest > 0 else 1) > 100000:
        raise ValueError("too many vertices for nonpositive capped means")
    best, score = None, -np.inf
    for subset in combinations(range(n), k):
        v = np.zeros(n)
        v[list(subset)] = cap
        for i in (np.flatnonzero(v == 0) if rest > 0 else [None]):
            w = v.copy()
            if i is not None:
                w[i] = rest
            variance = w @ cov @ w
            if variance > 0 and mu @ w / np.sqrt(variance) > score:
                best, score = w, mu @ w / np.sqrt(variance)
    if best is None:
        raise ValueError("no positive volatility vertex")
    return best


def capped_allocations(returns, cap=.30):
    """Constrained log risk budgeting can have unequal contributions at binding caps."""
    mu, cov = moments(returns)
    n = len(mu)
    if not 1/n <= cap <= 1:
        raise ValueError("infeasible cap")
    equal = np.full(n, 1/n)
    if cap == 1/n:
        if equal @ cov @ equal <= 0:
            raise ValueError("undefined volatility")
        return {k: equal.copy() for k in ("minimum", "sharpe", "risk_budget")}
    minimum = quadratic(cov, equal, [{"type": "eq", "fun": budget}], [(0, cap)]*n)
    # Apply the same cap to unnormalized vectors before rescaling.
    a = np.full((n, n), float(cap)) - np.eye(n)
    limit = {"type": "ineq", "fun": lambda x: a @ x, "jac": lambda x: a}
    top = np.zeros(n)
    for i in np.argsort(-mu):
        top[i] = min(cap, max(0., 1-top.sum()))
    if mu @ top <= 1e-12 * np.max(np.abs(mu)):
        sharpe = _best_vertex(mu, cov, cap)
    else:
        m = mu / (mu @ top)
        x = quadratic(cov, top, [limit, {"type": "eq", "fun": lambda y: m @ y - 1,
                                         "jac": lambda y: m}])
        sharpe = x / x.sum()
    if sharpe @ cov @ sharpe <= 1e-14 * cov.diagonal().max():
        raise ValueError("undefined Sharpe ratio")
    c = cov / cov.diagonal().max()
    y = solve(lambda z: .5*z @ c @ z - np.log(z).sum(),
              lambda z: c @ z - 1/z, np.ones(n), [limit], [(1e-10, None)]*n)
    result = {"minimum": minimum, "sharpe": sharpe, "risk_budget": y/y.sum()}
    for w in result.values():
        if w.min() < 0 or w.max() > cap + 1e-8 or abs(w.sum()-1) > 1e-8:
            raise ValueError("cap or budget violation")
    return result
