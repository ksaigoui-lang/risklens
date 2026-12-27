from unittest.mock import Mock

import pandas as pd
import pytest

from risklens.daily_charts import DailyCache
from risklens.prices import PriceError, load_prices


def test_daily(tmp_path):
    source = Mock()
    source.close.return_value = pd.Series([10., None, 12.],
        index=pd.date_range("2025-01-01", periods=3, tz="Asia/Tokyo"))
    cache = DailyCache(source, tmp_path)
    cache.today = Mock(side_effect=["day1", "day1", "day2", "day2"])

    def read(ticker):
        return load_prices(cache, [ticker], "2025-01-01", "2025-01-05", include_fx=False)[0][ticker]

    pd.testing.assert_series_equal(read("1234.T"), read("1234.T"), check_freq=False)
    assert source.close.call_count == 1
    read("1234.T")
    read("9876.T")
    assert source.close.call_count == 3


def test_failure_not_cached(tmp_path):
    source = Mock()
    source.close.side_effect = TimeoutError()
    with pytest.raises(PriceError):
        load_prices(DailyCache(source, tmp_path), ["U"], "2025-01-01", "2025-01-05")
    assert not list(tmp_path.iterdir())
