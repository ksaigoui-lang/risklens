import math

import pandas as pd
import pytest

from risklens.stretch import stretch


def test_one_jump():
    # One log(2) and 249 zeros give sample sd log(2)/sqrt(250).
    s = stretch(pd.Series([100.]*250 + [200.]))
    assert s["rsi14"]["value"] == 100
    assert s["sma200_gap_pct"]["value"] == pytest.approx(100*99.5/100.5)
    assert s["percent_b"]["value"] == pytest.approx(.5+math.sqrt(19)/4)
    assert s["z20"]["value"] == pytest.approx(.92*math.sqrt(250/20))


def test_wilder_update():
    assert stretch(pd.Series([1, 2]*8))["rsi14"]["value"] == pytest.approx(750/14)


def test_flat():
    s = stretch(pd.Series([50.]*251))
    assert s["rsi14"]["value"] == 50
    assert s["sma200_gap_pct"]["value"] == 0
    assert s["percent_b"]["value"] is s["z20"]["value"] is None


def test_short():
    s = stretch(pd.Series(range(1, 251)))
    assert s["z20"]["status"] == "履歴不足"
    assert s["sma200_gap_pct"]["status"] == "ok"


def test_gap():
    with pytest.raises(ValueError):
        stretch(pd.Series([1., None, 2.]))
