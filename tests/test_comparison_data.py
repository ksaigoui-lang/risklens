import json
from unittest.mock import Mock

import pandas as pd
import pytest

from risklens.comparison_data import comparison_json, demo_levels, market_json


def test_market():
    source = Mock()
    rows = [[10, 11, 100, 12], [5, 6, 9, 5], [20, 21, 40, 20],
            [30, 31, 32, 30], [100, 110, None, 100]]
    source.close.side_effect = [pd.Series(v, index=pd.date_range("2025-01-01", periods=4))
                                for v in rows]
    result = json.loads(market_json(source, ["u", "1234.T"], "2025-01-01", "2025-01-05"))
    assert result["names"] == ["U", "1234.T"]
    assert result["paths"][0] == pytest.approx([100, 121, 120])
    assert result["paths"][1] == pytest.approx([100, 120, 100])
    assert len(result["dates"]) == 3


@pytest.mark.parametrize("bad", [["a"], ["a", "A"], ["U", "a.x"], ["U"]*9])
def test_bad(bad):
    with pytest.raises(ValueError):
        market_json(Mock(), bad, "", "")


def test_demo():
    result = json.loads(comparison_json(demo_levels()))
    assert len(result["metrics"]) == 8
    assert len(result["dates"]) == 251
