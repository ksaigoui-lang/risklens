import numpy as np
import pandas as pd
import pytest

from risklens.walk_forward import walk_forward


def test_hand():
    r = pd.DataFrame([[1, 1], [1, -1], [-1, 1], [-1, -1], [-4, 0], [4, 0]]) / 100
    row = walk_forward(r, 4, 2).iloc[0]
    assert row.weights == pytest.approx((.5, .5))
    assert row.vol == pytest.approx(.02*np.sqrt(504))
    assert row.sharpe == pytest.approx(0)
    assert row.dd == pytest.approx(-.02)
    assert row.var95 == pytest.approx(.01)
    assert row.breaches == 1


def test_future_isolation():
    r = pd.DataFrame(np.random.default_rng(15).normal(.001, .01, (370, 4)))
    a = walk_forward(r)
    r.iloc[310:] *= -3
    b = walk_forward(r)
    pd.testing.assert_frame_equal(a.iloc[:4], b.iloc[:4])
    pd.testing.assert_frame_equal(a[["weights", "var95"]], b[["weights", "var95"]])
    assert a.train_end.tolist() == [249]*4 + [309]*4
    assert a.start.tolist() == [250]*4 + [310]*4
    assert not a.vol.equals(b.vol)


def test_insufficient():
    with pytest.raises(ValueError):
        walk_forward(pd.DataFrame(np.ones((309, 2))))
