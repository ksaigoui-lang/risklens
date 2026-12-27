import pandas as pd
import pytest

from risklens.comparison_data import demo_levels
from risklens.diversification import diversification


def test_order():
    r = demo_levels().iloc[:, :8].pct_change().dropna()
    d = diversification(r)
    assert d["plateau"] == 5
    assert d["curve"][-1] == pytest.approx(.21046473)
    assert d["curve"][6] > d["curve"][5]
    assert diversification(r.iloc[:, ::-1])["plateau"] == 6


def test_short():
    assert diversification(pd.DataFrame([[1, 1], [0, 0]]))["plateau"] is None


def test_identical():
    assert diversification(pd.DataFrame([[1]*4, [0]*4]))["plateau"] == 1
