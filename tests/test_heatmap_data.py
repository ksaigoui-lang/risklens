import json
from dataclasses import replace

import pandas as pd
import pytest

from risklens import AssetClass, HoldingInput, build_jpy_return_panel
from risklens.heatmap_data import holdings_heatmap, pnl_calendar


@pytest.fixture
def panel():
    idx = pd.date_range("2025-01-06", periods=3)
    return build_jpy_return_panel([
        HoldingInput("X", "X", AssetClass.US_EQUITY, 10),
        HoldingInput("Y", "Y", AssetClass.JP_EQUITY, 1000),
        HoldingInput("Z", "Z", AssetClass.JPY_CASH, 500),
    ], {"X": pd.Series([100, None, 110], index=idx), "Y": pd.Series([100, 102, 90], index=idx)},
        usdjpy_spot=100, usdjpy_history=pd.Series([100, 101, 105], index=idx),
        is_synthetic_history=True)


def test_calendar(panel):
    row, = pnl_calendar(panel)
    assert row["date"] == "2025-01-08"
    assert row["pnl_jpy"] == pytest.approx(55)
    assert row["return_rate"] == pytest.approx(.022)


def test_map(panel):
    rows = holdings_heatmap(panel)
    assert [r["value_jpy"] for r in rows] == [1000, 1000, 500]
    assert [r["return_rate"] for r in rows] == pytest.approx([.155, -.1, 0])
    json.dumps(rows, allow_nan=False)


def test_missing(panel):
    rows = holdings_heatmap(replace(panel, returns_df=panel.returns_df.drop(columns="X")))
    assert rows[0]["return_rate"] is None and rows[0]["status"] == "取得不可"


def test_misaligned(panel):
    with pytest.raises(ValueError):
        pnl_calendar(replace(panel, portfolio_pnl_jpy=panel.portfolio_pnl_jpy.iloc[:0]))
