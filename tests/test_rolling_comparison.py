import json

import pandas as pd
import pytest

from risklens.rolling_comparison import RollingComparison, rolling_pairs


def test_stress():
    app = object.__new__(RollingComparison)
    data = json.loads(app.route("/compare", {"mode": ["demo"]})[1])
    assert data["plateau"] == 5
    assert len(data["pairs"]) == 28
    r = data["pairs"][0]["values"]
    assert len(r) == 191
    assert r[-61] == pytest.approx(.04330036)
    assert r[-1] == pytest.approx(.61694475)


@pytest.mark.parametrize("n,expected", [(59, []), (60, [None])])
def test_short_or_constant(n, expected):
    frame = pd.DataFrame({"X": range(n), "Y": [1]*n})
    assert rolling_pairs(frame)["pairs"][0]["values"] == expected


def test_alignment():
    frame = pd.DataFrame({"X": range(61), "Y": [-i for i in range(61)]})
    assert rolling_pairs(frame)["pairs"][0]["values"] == pytest.approx([-1, -1])
