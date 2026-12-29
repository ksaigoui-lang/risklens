import json
from datetime import date, timedelta

import pandas as pd

from risklens.positions import symbol_position
from risklens.valuation import METRICS


class Synthetic:
    def close(self, ticker, start, end):
        self.day = date.fromisoformat(end)-timedelta(days=1)
        return pd.Series(range(1, 252), index=pd.date_range(end=self.day, periods=251))

    def current(self, ticker):
        return self.day, dict.fromkeys(METRICS, 3.)

    def history(self, ticker):
        return {k: {self.day-timedelta(days=i*90): v for i, v in enumerate([1, 2, 4, 5], 1)}
                for k in METRICS}


def test_complete():
    out = symbol_position("SYNTH", prices=Synthetic())
    assert not out["data_quality"]
    assert out["as_of"] == out["valuation_as_of"]
    assert len(out["stretch"]) == 4 and len(out["valuation"]) == 6
    assert all(m["value"] is not None for m in out["stretch"].values())
    assert all(m["percentile"] == 50 for m in out["valuation"].values())
    json.dumps(out, allow_nan=False)


def test_independent_dates():
    class Old(Synthetic):
        def current(self, ticker):
            return self.day-timedelta(days=2), dict.fromkeys(METRICS, 2.)
    out = symbol_position("SYNTH", prices=Old())
    assert out["as_of"] != out["valuation_as_of"]
    assert "基準日" in out["data_quality"][0]


def test_failure():
    class Offline:
        def close(self, *args):
            raise TimeoutError
    out = symbol_position("SYNTH", prices=Offline())
    assert len(out["data_quality"]) == 10
    assert out["as_of"] is None
    json.dumps(out, allow_nan=False)


def test_partial():
    out = symbol_position("SYNTH", prices=Synthetic(), fundamentals=object())
    assert len(out["data_quality"]) == 6
    assert out["stretch"]["rsi14"]["value"] == 100
