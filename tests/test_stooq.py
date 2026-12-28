"""Offline fixture-based verification tests for Task 4 StooqSource and Yahoo->Stooq fallback."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest

from risklens import AssetClass, HoldingInput, build_jpy_return_panel
from risklens.prices import FX, PriceError, load_prices
from risklens.stooq import FallbackPriceSource, StooqSource, parse_stooq_csv, to_stooq_symbol

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "stooq"


def _fixture_opener(url: str, timeout: float = 15.0):
    sym = parse_qs(urlsplit(url).query)["s"][0]
    path = FIXTURE_DIR / f"{sym}.csv"
    if not path.exists():
        return BytesIO(b"No data\n")
    return BytesIO(path.read_bytes())


def test_to_stooq_symbol_mapping() -> None:
    assert to_stooq_symbol("AAPL") == "aapl.us"
    assert to_stooq_symbol("BRK-B") == "brk-b.us"
    assert to_stooq_symbol("7203.T") == "7203.jp"
    assert to_stooq_symbol("6758.t") == "6758.jp"
    assert to_stooq_symbol(FX) == "usdjpy"
    assert to_stooq_symbol("^N225") == "^nkx"
    assert to_stooq_symbol("aapl.us") == "aapl.us"
    with pytest.raises(PriceError):
        to_stooq_symbol("   ")


def test_stooq_source_from_saved_csv_fixtures_and_hand_calculated_jpy_returns() -> None:
    """Offline end-to-end test from saved Stooq CSV fixtures through load_prices and JPY panel."""
    source = StooqSource(opener=_fixture_opener)
    url = source.build_url("7203.T", "2026-01-05", "2026-01-10")
    assert "s=7203.jp" in url and "d1=20260105" in url and "d2=20260109" in url

    px, fx = load_prices(source, ["AAPL", "7203.T"], "2026-01-05", "2026-01-10", include_fx=True)
    assert list(px.keys()) == ["AAPL", "7203.T"]
    assert len(px["AAPL"]) == 5
    assert len(px["7203.T"]) == 4  # 2026-01-07 holiday omitted (never zero-filled)
    assert fx is not None and len(fx) == 5

    # Hand-check aligned JPY return on 2026-01-06 (50% AAPL / 50% 7203.T):
    #   AAPL: 200 -> 220 (+10%), USDJPY: 150 -> 153 (+2%) => JPY return = 1.10 * 1.02 - 1 = +12.20%
    #   7203.T: 1000 -> 1020 (+2.00%)
    #   50/50 portfolio return on 2026-01-06 = (0.122 + 0.02) / 2 = +7.10%
    spot = float(fx.iloc[-1])
    holdings = [
        HoldingInput("AAPL", "AAPL", AssetClass.US_EQUITY, 500_000.0 / spot),
        HoldingInput("7203.T", "7203.T", AssetClass.JP_EQUITY, 500_000.0),
    ]
    panel = build_jpy_return_panel(holdings, px, usdjpy_spot=spot, usdjpy_history=fx)
    assert panel.dropped_missing_days == 1  # 2026-01-07 dropped cleanly before return calculation
    assert panel.n_observations == 3
    assert panel.returns_df.loc[pd.Timestamp("2026-01-06"), "AAPL"] == pytest.approx(0.122, abs=1e-12)
    assert panel.returns_df.loc[pd.Timestamp("2026-01-06"), "7203.T"] == pytest.approx(0.02, abs=1e-12)
    assert panel.portfolio_returns.loc[pd.Timestamp("2026-01-06")] == pytest.approx(0.071, abs=1e-12)


@pytest.mark.parametrize(
    "bad_csv",
    [
        "No data\n",
        "",
        "Date,Open\n2026-01-05,100\n",
        "Date,Close\n2026-01-05,0\n",
        "Date,Close\n2026-01-05,-10\n",
        "Date,Close\n2026-01-05,100\n2026-01-05,101\n",
    ],
)
def test_parse_stooq_csv_rejects_invalid_or_empty_payloads(bad_csv: str) -> None:
    with pytest.raises(PriceError):
        parse_stooq_csv(bad_csv, ticker="AAPL", start="2026-01-01", end="2026-01-10")


def test_fallback_price_source_switches_to_stooq_on_yahoo_failure_and_reports_double_failure() -> None:
    """When primary (Yahoo) fails, FallbackPriceSource transparently serves from StooqSource."""

    class _FailingPrimary:
        def close(self, ticker: str, start: str, end: str) -> pd.Series:
            raise RuntimeError(f"yfinance rate limited on {ticker}")

    stooq = StooqSource(opener=_fixture_opener)
    fb = FallbackPriceSource(primary=_FailingPrimary(), fallback=stooq)

    px, fx = load_prices(fb, ["AAPL", "7203.T"], "2026-01-05", "2026-01-10", include_fx=True)
    assert fb.last_provider_by_ticker == {
        "AAPL": "StooqSource",
        "7203.T": "StooqSource",
        FX: "StooqSource",
    }
    assert px["AAPL"].iloc[0] == pytest.approx(200.0)
    assert fx is not None and fx.iloc[0] == pytest.approx(150.0)

    # When primary succeeds, fallback is NOT called
    class _WorkingPrimary:
        def close(self, ticker: str, start: str, end: str) -> pd.Series:
            return pd.Series([100.0, 101.0], index=pd.to_datetime(["2026-01-05", "2026-01-06"]))

    class _ExplodingFallback:
        def close(self, ticker: str, start: str, end: str) -> pd.Series:
            raise AssertionError("fallback must not be called when primary succeeds")

    fb_ok = FallbackPriceSource(primary=_WorkingPrimary(), fallback=_ExplodingFallback())
    px_ok, _ = load_prices(fb_ok, ["AAPL"], "2026-01-05", "2026-01-10", include_fx=False)
    assert fb_ok.last_provider_by_ticker["AAPL"] == "_WorkingPrimary"
    assert px_ok["AAPL"].iloc[-1] == pytest.approx(101.0)

    # When BOTH primary and fallback fail, PriceError includes both reasons
    with pytest.raises(PriceError, match="rate limited.*no data"):
        load_prices(fb, ["UNKNOWN_TICKER"], "2026-01-05", "2026-01-10", include_fx=False)
