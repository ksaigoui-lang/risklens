import json

import pytest

from risklens.chart_server import Charts


def test_demo():
    mime, body = Charts.route(None, "/history", {"ticker": ["DEMO"]})
    assert mime == "application/json"
    assert len(json.loads(body)) == 256


def test_static_allowlist():
    with pytest.raises(ValueError):
        Charts.route(None, "/../prices.py", {})
