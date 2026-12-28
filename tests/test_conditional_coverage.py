import math

import pytest

from risklens.conditional_coverage import coverage, demo_html


def test_balanced_transitions():
    c = coverage([0, 0, 1, 1, 0], .6)
    assert c["transitions"] == [1, 1, 1, 1]
    assert c["lr_cc"] == pytest.approx(0)
    assert c["p_ind"] == 1


def test_cluster():
    c = coverage([0]*5+[1]*5, .5)
    # counts (4,1,0,4), pooled hits 5/9
    expected = 2*math.log((.8**4*.2) / ((4/9)**4*(5/9)**5))
    assert c["lr_ind"] == pytest.approx(expected)
    assert c["lr_cc"] == pytest.approx(expected)
    assert c["p_cc"] == pytest.approx(math.exp(-expected/2))


def test_empty_row():
    c = coverage([0]*10)
    assert c["lr_ind"] == 0 and c["sparse"]
    assert c["lr_cc"] == pytest.approx(-20*math.log(.95))


@pytest.mark.parametrize("bad", [[1], [0, 2], [0, .5]])
def test_invalid(bad):
    with pytest.raises(ValueError):
        coverage(bad)


def test_demo():
    assert demo_html().count("<tr>") == 7
