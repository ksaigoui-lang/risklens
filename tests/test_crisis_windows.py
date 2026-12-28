import numpy as np
import pandas as pd
import pytest

from risklens.crisis_windows import crisis_windows


def test_endpoint_windows():
    dates = pd.bdate_range("2023-11-01", "2024-12-31")
    x = np.arange(len(dates))
    r = pd.DataFrame({"a": x, "b": x*2, "c": -x}, index=dates)
    result = list(crisis_windows(r, "2024-08"))
    assert [row[3] for row in result] == [60, 22, 60]
    assert all(row[-1] == pytest.approx(-1/3) for row in result)
    assert str(result[0][2]) == "2024-07-31"
    assert str(result[-1][1]) == "2024-09-02"


def test_short_history():
    r = pd.DataFrame(np.ones((200, 2)), index=pd.bdate_range("2024-01-01", periods=200))
    with pytest.raises(ValueError):
        list(crisis_windows(r, "2024-02"))
