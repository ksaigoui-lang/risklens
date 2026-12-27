import pandas as pd
import pytest

from risklens.comparison import compare

B = pd.DataFrame({"US": [.01, -.01, .01, -.01], "JP": [.01, .01, -.01, -.01]})


def test_known():
    out = compare(B.assign(C=2*B.US), B)
    assert out["correlation"][0] == pytest.approx([1, 0, 1])
    assert out["metrics"]["C"]["beta"] == pytest.approx({"US": 2, "JP": 0})
    assert out["metrics"]["US"]["vol"] == pytest.approx(.01*336**.5)
    assert out["metrics"]["US"]["sharpe"] == pytest.approx(0)


def test_initial_loss():
    m = compare(B.assign(C=[-.2, .05, 0, 0]), B)["metrics"]["C"]
    assert m["dd"] == pytest.approx(-.2)


def test_constant():
    out = compare(B.assign(C=0), B)
    assert out["correlation"][2] == [None]*3
    assert out["metrics"]["C"]["sharpe"] is None


@pytest.mark.parametrize("bad", [B.iloc[::-1], B*0, B.shift()])
def test_invalid(bad):
    with pytest.raises(ValueError):
        compare(B, bad)
