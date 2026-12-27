import pytest

from risklens.optimization_app import report


@pytest.mark.parametrize("days", [125, 250, 500])
def test_report(days):
    data = report(days)
    assert len(data["frontier"]) == 41
    for name in ("sharpe", "minimum", "parity", "equal", "current"):
        p = data[name]
        assert min(p["weights"]) >= 0
        assert sum(p["weights"]) == pytest.approx(1)
        assert sum(p["contributions"]) == pytest.approx(1)
        assert p["es"] >= p["var"]
    assert data["parity"]["contributions"] == pytest.approx([.25]*4, abs=1e-5)


def test_bad_days():
    with pytest.raises(ValueError):
        report(501)
