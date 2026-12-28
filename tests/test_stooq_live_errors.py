"""Offline regression: live HTML error bodies must never become price data."""
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError

import pytest

from risklens.stooq import PriceError, StooqSource

FIXTURES = Path(__file__).parent / "fixtures" / "stooq"


def test_http_error_preserves_status_and_symbol():
    def missing(url, timeout):
        raise HTTPError(url, 404, "Not Found", {}, BytesIO())

    with pytest.raises(PriceError, match="AAPL.*HTTP Error 404: Not Found"):
        StooqSource(opener=missing).close("AAPL", "2025-11-01", "2026-12-28")


@pytest.mark.parametrize("file", ["live-not-found.html", "live-browser-check.html"])
def test_html_rejected_even_if_transport_succeeds(file):
    def html(url, timeout):
        return BytesIO((FIXTURES / file).read_bytes())

    with pytest.raises(PriceError, match="Stooq AAPL: expected Date and Close"):
        StooqSource(opener=html).close("AAPL", "2025-11-01", "2026-12-28")
