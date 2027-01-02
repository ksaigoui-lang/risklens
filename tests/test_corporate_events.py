"""Tests for corporate earnings calendar, ex-dividend schedule, and pre-earnings position check layer."""
from __future__ import annotations

from datetime import date
import json
import sys
import types
from typing import Any, Mapping

import pandas as pd
import pytest

from risklens.corporate_events import (
    CORPORATE_EVENTS_DISCLAIMER,
    FORBIDDEN_EVENT_WORDS,
    RawCorporateEventData,
    YahooCorporateEventSource,
    corporate_events_to_dict,
    fetch_corporate_events,
)
from risklens.shock import AssetClass, HoldingInput, MissingFxRateError


class _SyntheticEventSource:
    """Deterministic offline event source for testing day-count, past-date, and failure cases."""

    def __init__(
        self,
        records: Mapping[str, RawCorporateEventData | Exception],
    ) -> None:
        self.records = dict(records)
        self.calls: list[str] = []

    def fetch_events(self, ticker: str) -> RawCorporateEventData:
        self.calls.append(ticker)
        if ticker not in self.records:
            raise ConnectionError(f"offline stub: unknown symbol {ticker}")
        entry = self.records[ticker]
        if isinstance(entry, Exception):
            raise entry
        return entry


def test_day_counts_weights_and_pre_earnings_position_materials_match_exact_arithmetic() -> None:
    """合成データで次回決算日・配当落ち日までの日数、配当利回り(小数)、保有比率との並列返却が厳密一致すること。"""
    as_of = date(2027, 1, 2)
    holdings = [
        # $4,000 * 150 = 600,000 JPY (60.0%) -> earnings in 5 days -> within 14d & >= 10% weight
        HoldingInput("SYN-US-1", "合成米国株1", AssetClass.US_EQUITY, 4_000.0),
        # 250,000 JPY (25.0%) -> earnings window [2027-02-04, 2027-02-08] -> 33 days (> 14d)
        HoldingInput("9991.T", "合成国内株1", AssetClass.JP_EQUITY, 250_000.0),
        # 50,000 JPY (5.0%) -> earnings today (0 days) -> within 14d but < 10% weight
        HoldingInput("9992.T", "合成国内株2", AssetClass.JP_EQUITY, 50_000.0),
        # 100,000 JPY (10.0%) -> JPY cash (not queried)
        HoldingInput("CASH-JPY", "合成円現金", AssetClass.JPY_CASH, 100_000.0),
    ]

    src = _SyntheticEventSource(
        {
            "SYN-US-1": RawCorporateEventData(
                earnings_dates=(date(2027, 1, 7),),
                ex_dividend_dates=(date(2027, 1, 22),),
                dividend_yield=0.0045,
            ),
            "9991.T": RawCorporateEventData(
                earnings_dates=(date(2027, 2, 4), date(2027, 2, 8)),
                ex_dividend_dates=(date(2027, 3, 30),),
                dividend_yield=0.0280,
            ),
            "9992.T": RawCorporateEventData(
                earnings_dates=(date(2027, 1, 2),),
                ex_dividend_dates=(date(2027, 1, 2),),
                dividend_yield=0.0150,
            ),
        }
    )

    report = fetch_corporate_events(
        holdings,
        usdjpy=150.0,
        as_of=as_of,
        source=src,
        earnings_notice_days=14,
        position_weight_threshold=0.10,
    )

    assert report.as_of == "2027-01-02"
    assert report.total_base_value_jpy == pytest.approx(1_000_000.0)
    assert src.calls == ["SYN-US-1", "9991.T", "9992.T"]  # Cash never queried

    by_sym = {h.symbol: h for h in report.holdings}

    us1 = by_sym["SYN-US-1"]
    assert us1.weight == pytest.approx(0.60)
    assert us1.next_earnings_date == "2027-01-07"
    assert us1.earnings_window_end is None
    assert us1.days_to_earnings == 5
    assert us1.earnings_reason is None
    assert us1.next_ex_dividend_date == "2027-01-22"
    assert us1.days_to_ex_dividend == 20
    assert us1.dividend_yield == pytest.approx(0.0045)

    jp1 = by_sym["9991.T"]
    assert jp1.weight == pytest.approx(0.25)
    assert jp1.next_earnings_date == "2027-02-04"
    assert jp1.earnings_window_end == "2027-02-08"
    assert jp1.days_to_earnings == 33
    assert jp1.next_ex_dividend_date == "2027-03-30"
    assert jp1.days_to_ex_dividend == 87
    assert jp1.dividend_yield == pytest.approx(0.0280)

    jp2 = by_sym["9992.T"]
    assert jp2.weight == pytest.approx(0.05)
    assert jp2.days_to_earnings == 0
    assert jp2.days_to_ex_dividend == 0

    cash = by_sym["CASH-JPY"]
    assert cash.next_earnings_date is None
    assert cash.days_to_earnings is None
    assert cash.earnings_reason == "円現金は決算・配当の対象外です"

    # Pre-earnings position check items sorted by nearest earnings date first
    assert [p.symbol for p in report.position_check_items] == ["9992.T", "SYN-US-1", "9991.T"]

    pos_map = {p.symbol: p for p in report.position_check_items}
    # 9992.T: 0 days (<= 14d), weight 5% (< 10%) -> matches_notice_criteria is False
    assert pos_map["9992.T"].is_within_notice_window is True
    assert pos_map["9992.T"].exceeds_weight_threshold is False
    assert pos_map["9992.T"].matches_notice_criteria is False

    # SYN-US-1: 5 days (<= 14d), weight 60% (>= 10%) -> matches_notice_criteria is True
    assert pos_map["SYN-US-1"].days_to_earnings == 5
    assert pos_map["SYN-US-1"].weight == pytest.approx(0.60)
    assert pos_map["SYN-US-1"].is_within_notice_window is True
    assert pos_map["SYN-US-1"].exceeds_weight_threshold is True
    assert pos_map["SYN-US-1"].matches_notice_criteria is True

    # 9991.T: 33 days (> 14d), weight 25% (>= 10%) -> matches_notice_criteria is False
    assert pos_map["9991.T"].is_within_notice_window is False
    assert pos_map["9991.T"].exceeds_weight_threshold is True
    assert pos_map["9991.T"].matches_notice_criteria is False


def test_never_returns_past_dates_as_next_event() -> None:
    """過去の日付しか無い場合は推測せず None＋過去日理由を返し、過去と未来が混在する場合は未来日のみを採用すること。"""
    as_of = date(2027, 1, 2)
    holdings = [
        HoldingInput("PAST-ONLY", "過去日のみ銘柄", AssetClass.US_EQUITY, 1_000.0),
        HoldingInput("MIXED-DATES", "過去未来混在銘柄", AssetClass.US_EQUITY, 1_000.0),
    ]
    src = _SyntheticEventSource(
        {
            "PAST-ONLY": RawCorporateEventData(
                earnings_dates=(date(2026, 10, 29),),
                ex_dividend_dates=(date(2026, 11, 12),),
                dividend_yield=0.0031,
            ),
            "MIXED-DATES": RawCorporateEventData(
                earnings_dates=(date(2026, 10, 15), date(2027, 1, 28)),
                ex_dividend_dates=(date(2026, 12, 10), date(2027, 3, 11)),
                dividend_yield=0.012,
            ),
        }
    )

    report = fetch_corporate_events(holdings, usdjpy=150.0, as_of=as_of, source=src)
    by_sym = {h.symbol: h for h in report.holdings}

    past = by_sym["PAST-ONLY"]
    assert past.next_earnings_date is None
    assert past.days_to_earnings is None
    assert past.earnings_reason is not None and "2026-10-29" in past.earnings_reason
    assert past.next_ex_dividend_date is None
    assert past.days_to_ex_dividend is None
    assert past.ex_dividend_reason is not None and "2026-11-12" in past.ex_dividend_reason
    assert past.dividend_yield == pytest.approx(0.0031)

    mixed = by_sym["MIXED-DATES"]
    assert mixed.next_earnings_date == "2027-01-28"
    assert mixed.days_to_earnings == 26
    assert mixed.next_ex_dividend_date == "2027-03-11"
    assert mixed.days_to_ex_dividend == 68


def test_failures_missing_jp_fields_funds_and_demo_return_none_with_explicit_reasons() -> None:
    """通信失敗・タイムアウト・日本株の一部未提供・投信・合成デモで推測せず None と理由を返すこと。"""
    as_of = "2027-01-02"
    holdings = [
        HoldingInput("ERR-TIMEOUT", "タイムアウト銘柄", AssetClass.US_EQUITY, 1_000.0),
        HoldingInput("ERR-NET", "通信失敗銘柄", AssetClass.US_EQUITY, 1_000.0),
        HoldingInput("5555.T", "一部未収録日本株", AssetClass.JP_EQUITY, 150_000.0),
        HoldingInput("FUND-CASH-1", "合成インデックス投信", AssetClass.JPY_CASH, 150_000.0),
        HoldingInput("DEMO-US-A", "デモ米国株A", AssetClass.US_EQUITY, 1_000.0),
    ]
    src = _SyntheticEventSource(
        {
            "ERR-TIMEOUT": TimeoutError("request timed out"),
            "ERR-NET": ConnectionError("dns lookup failed"),
            "5555.T": RawCorporateEventData(
                earnings_dates=(),
                ex_dividend_dates=(date(2027, 3, 30),),
                dividend_yield=None,
                earnings_unavailable_reason="日本株の次回決算日データ未提供（yfinance未収録）",
                dividend_yield_unavailable_reason="実績配当利回りデータ未提供",
            ),
        }
    )

    report = fetch_corporate_events(holdings, usdjpy=150.0, as_of=as_of, source=src)
    by_sym = {h.symbol: h for h in report.holdings}

    # Demo and FUND-CASH-1 must never hit the external source
    assert "FUND-CASH-1" not in src.calls
    assert "DEMO-US-A" not in src.calls

    t_out = by_sym["ERR-TIMEOUT"]
    assert t_out.next_earnings_date is None
    assert t_out.next_ex_dividend_date is None
    assert t_out.dividend_yield is None
    assert t_out.earnings_reason == "通信タイムアウト"
    assert t_out.ex_dividend_reason == "通信タイムアウト"
    assert t_out.dividend_yield_reason == "通信タイムアウト"

    net = by_sym["ERR-NET"]
    assert net.next_earnings_date is None
    assert net.earnings_reason == "通信失敗"

    jp_partial = by_sym["5555.T"]
    assert jp_partial.next_earnings_date is None
    assert jp_partial.days_to_earnings is None
    assert "未提供" in (jp_partial.earnings_reason or "")
    assert jp_partial.next_ex_dividend_date == "2027-03-30"
    assert jp_partial.days_to_ex_dividend == 87
    assert jp_partial.dividend_yield is None
    assert jp_partial.dividend_yield_reason == "実績配当利回りデータ未提供"

    fund = by_sym["FUND-CASH-1"]
    assert fund.next_earnings_date is None
    assert "投資信託" in (fund.earnings_reason or "")

    demo = by_sym["DEMO-US-A"]
    assert demo.next_earnings_date is None
    assert "合成デモ" in (demo.earnings_reason or "")

    # Non-predictive, non-advisory language audit over serialized payload
    payload = corporate_events_to_dict(report)
    assert payload["disclaimer"] == CORPORATE_EVENTS_DISCLAIMER
    serialized = json.dumps(payload, ensure_ascii=False)
    for word in FORBIDDEN_EVENT_WORDS:
        assert word not in serialized, f"禁止表現 {word!r} が含まれています"


def test_missing_fx_rate_for_us_equity_raises_explicit_error() -> None:
    """米国株を含む場合に USD/JPY が未指定ならゼロ埋めせず MissingFxRateError を送出すること。"""
    holdings = [HoldingInput("SYN-US", "合成米株", AssetClass.US_EQUITY, 1_000.0)]
    with pytest.raises(MissingFxRateError):
        fetch_corporate_events(holdings, usdjpy=None, as_of="2027-01-02", source=_SyntheticEventSource({}))


def test_yahoo_corporate_event_source_parses_dict_and_dataframe_calendars_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """YahooCorporateEventSource が yfinance の dict / DataFrame 両形式と小数配当利回りを正しく解釈すること。"""

    class _FakeTicker:
        def __init__(self, sym: str) -> None:
            self.sym = sym

        @property
        def calendar(self) -> Any:
            if self.sym == "FAKE-US":
                return {
                    "Earnings Date": [date(2027, 1, 29)],
                    "Ex-Dividend Date": date(2027, 2, 12),
                }
            if self.sym == "7777.T":
                return pd.DataFrame(
                    {"Value": [[date(2027, 2, 10)], None]},
                    index=["Earnings Date", "Ex-Dividend Date"],
                )
            return {}

        def get_info(self) -> Mapping[str, Any]:
            if self.sym == "FAKE-US":
                return {
                    "exchangeTimezoneName": "America/New_York",
                    "trailingAnnualDividendYield": 0.0052,
                    "dividendYield": 0.52,  # percent-scaled field must NOT cause 100x inflation
                }
            return {"exchangeTimezoneName": "Asia/Tokyo"}

    fake_yf = types.SimpleNamespace(Ticker=_FakeTicker)
    monkeypatch.setitem(sys.modules, "yfinance", fake_yf)

    src = YahooCorporateEventSource()
    us_raw = src.fetch_events("FAKE-US")
    assert us_raw.earnings_dates == (date(2027, 1, 29),)
    assert us_raw.ex_dividend_dates == (date(2027, 2, 12),)
    assert us_raw.dividend_yield == pytest.approx(0.0052)

    jp_raw = src.fetch_events("7777.T")
    assert jp_raw.earnings_dates == (date(2027, 2, 10),)
    assert jp_raw.ex_dividend_dates == ()
    assert jp_raw.ex_dividend_unavailable_reason is not None
    assert jp_raw.dividend_yield is None
    assert jp_raw.dividend_yield_unavailable_reason == "実績配当利回りデータ未提供"
