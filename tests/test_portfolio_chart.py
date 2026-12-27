from unittest.mock import Mock

import pandas as pd
import pytest

from risklens.portfolio_chart import portfolio_data


def test_demo_risk():
    data = portfolio_data()
    assert data["risk"] == [[95, 19322, 25441], [99, 28195, 30266]]
    assert len(data["rows"]) == 251
    assert data["rows"][0]["yen"] == 1000000


def test_equal_weight(monkeypatch):
    monkeypatch.setattr("risklens.portfolio_chart.period", lambda: ("2024-01-01", "2025-01-01"))
    source = Mock()
    idx = pd.date_range("2024-01-01", periods=251)
    flat = pd.Series(100., index=idx)
    source.close.side_effect = [pd.Series([100.] + [80.]*250, index=idx)] + [flat]*4
    row = portfolio_data(source)["rows"][1]
    assert row["yen"] == 950000
    assert row["dd"] == pytest.approx(-5)
