from io import BytesIO

import pytest

from risklens import fred
from risklens.prices import PriceError


def test_yield(monkeypatch):
    data = b"observation_date,DGS10\n2025-01-01,.\n2025-01-02,4.5\n2025-01-03,5"
    monkeypatch.setattr(fred, "urlopen", lambda url, timeout: BytesIO(data))
    s = fred.fred_series("DGS10", "2025-01-01", "2025-01-03")
    assert s.isna().tolist() == [True, False]
    assert s.iloc[1] == 4.5


@pytest.mark.parametrize("value", ["0", ".", "bad"])
def test_invalid_fx(monkeypatch, value):
    data = f"observation_date,DEXJPUS\n2025-01-01,{value}".encode()
    monkeypatch.setattr(fred, "urlopen", lambda url, timeout: BytesIO(data))
    with pytest.raises(PriceError, match="DEXJPUS"):
        fred.fred_series("DEXJPUS", "2025-01-01", "2025-01-03")
