import json

import pytest

from risklens.compare_app import Comparison


def test_page():
    app = object.__new__(Comparison)
    assert "RiskLens | 銘柄比較" in app.route("/", {})[1]
    assert len(json.loads(app.route("/compare", {"mode": ["demo"]})[1])["paths"]) == 8


def test_no_other_routes():
    with pytest.raises(ValueError):
        Comparison.route(None, "/history", {})
