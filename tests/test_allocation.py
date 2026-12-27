import numpy as np
import pandas as pd
import pytest

from risklens.allocation import allocations, maximum_sharpe, minimum_variance, moments, risk_parity


def test_independent():
    data = pd.DataFrame([[1, 1], [1, -1], [-1, 1], [-1, -1]]) * .01 + .001
    for w in allocations(data).values():
        np.testing.assert_allclose(w, [.5, .5], atol=1e-6)


def test_correlated():
    np.testing.assert_allclose(minimum_variance(np.array([[1, 2], [2, 4]])), [1, 0], atol=1e-7)


def test_unequal():
    c = np.diag([1., 4.])
    assert minimum_variance(c) == pytest.approx([.8, .2])
    assert risk_parity(c) == pytest.approx([2/3, 1/3], abs=1e-6)
    assert maximum_sharpe(np.array([1., 2.]), c) == pytest.approx([2/3, 1/3])


def test_negative():
    assert maximum_sharpe(np.array([-2., -1.]), np.eye(2)) == pytest.approx([0, 1])


@pytest.mark.parametrize("data", [[[1, 1]], [[1, 1], [1, 2]], [[1, 2], [None, 3]]])
def test_bad(data):
    with pytest.raises(ValueError):
        moments(pd.DataFrame(data))
