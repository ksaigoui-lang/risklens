import pandas as pd
import pytest

from risklens.technical import indicators


def test_flat():
    row = indicators(pd.Series([42] * 200)).iloc[-1]
    assert (row.filter(regex="ema|sma|upper|lower") == 42).all()
    assert row.macd == row.signal == row.histogram == 0
    assert row.rsi == 50


@pytest.mark.parametrize("sign,target", [(1, 100), (-1, 0)])
def test_trend(sign, target):
    r = indicators(30 + sign * pd.Series(range(20))).rsi
    assert r.iloc[:14].isna().all()
    assert (r.iloc[14:] == target).all()


def test_wilder():
    r = indicators(pd.Series([1, 2] * 8)).rsi
    assert r.iloc[14] == 50
    assert r.iloc[15] == pytest.approx(100 * 7.5 / 14)


def test_ramp():
    t = indicators(pd.Series(range(1, 201)))
    assert t.ema200.count() == 1
    assert t.signal.first_valid_index() == 33
    assert t.sma200.iloc[-1] == 100.5
    assert t.upper.iloc[19] == pytest.approx(10.5 + 133**.5)
    assert t.ema12.iloc[11] == pytest.approx(12 - 5.5*(1-(11/13)**11))


def test_gap():
    with pytest.raises(ValueError):
        indicators(pd.Series([1, None, 2]))
