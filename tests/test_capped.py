import numpy as np
import pandas as pd
import pytest

from risklens.allocation import allocations
from risklens.capped import capped_allocations
from risklens.optimization_app import sample


@pytest.mark.parametrize("days", [125, 250, 500])
def test_cap(days):
    result = capped_allocations(sample(days)[0].returns_df)
    for w in result.values():
        assert w.min() >= .1 - 1e-8
        assert w.max() == pytest.approx(.3)
        assert w.sum() == pytest.approx(1)


def test_inactive():
    r = sample(250)[0].returns_df
    base = allocations(r)
    result = capped_allocations(r, 1.)
    for k in ("minimum", "sharpe", "risk_budget"):
        assert result[k] == pytest.approx(base["parity" if k == "risk_budget" else k], abs=1e-5)


def test_unique():
    for w in capped_allocations(sample(250)[0].returns_df, .25).values():
        np.testing.assert_allclose(w, [.25]*4)


def test_negative():
    r = pd.DataFrame([[1, 1], [-1, 1], [1, -1], [-1, -1]])*.001 - [.01, .02]
    assert capped_allocations(r, .6)["sharpe"] == pytest.approx([.6, .4])


@pytest.mark.parametrize("cap", [.24, 1.1, np.nan])
def test_invalid(cap):
    with pytest.raises(ValueError):
        capped_allocations(sample(250)[0].returns_df, cap)
