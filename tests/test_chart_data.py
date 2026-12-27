import json
from unittest.mock import Mock

import pandas as pd
import pytest

from risklens.chart_data import chart_json


def rows(ticker, *values):
    source = Mock()
    source.close.side_effect = [pd.Series(v, index=pd.date_range("2025-01-01", periods=len(v)))
                                for v in values]
    return json.loads(chart_json(source, ticker, "2025-01-01", "2025-02-01"))


def test_common():
    data = rows("U", [10, 40, 8], [100, None, 110])
    assert len(data) == 2 and data[-1]["date"] == "2025-01-03"
    assert data[-1]["jpy"] == 880 and data[-1]["drawdown"] == -.12
    assert data[-1]["ema12"] is None


def test_vol():
    data = rows("1234.T", [100]*20 + [110])
    assert data[-2]["vol20"] is None
    assert data[-1]["vol20"] == pytest.approx(.1*(252/20)**.5)


@pytest.mark.parametrize("bad", ["X.L", "A,B", ""])
def test_invalid(bad):
    with pytest.raises(ValueError):
        rows(bad)
