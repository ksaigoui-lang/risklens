"""Offline fixture tests for JPX official TOPIX parser and fetcher."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import urllib.error

import pytest

from risklens.jpx import (
    JPX_SOURCE_ID,
    JPX_SOURCE_LABEL,
    JpxFormatError,
    fetch_jpx_topix,
    parse_jpx_topix_text,
)
from risklens.network_guard import block_network

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "jpx" / "indices_stock_price3_sample.txt"
JST = timezone(timedelta(hours=9))


class _FakeHttpResponse:
    def __init__(self, payload: bytes, headers: dict[str, str] | None = None) -> None:
        self._payload = payload
        self.headers = headers or {}

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def test_parse_jpx_topix_fixture_extracts_close_change_and_fetched_at() -> None:
    """フィクスチャからTOPIX終値・前日比・前日比%・取得日時を正確にパースできること。"""
    raw_text = FIXTURE_PATH.read_text(encoding="utf-8")
    fixed_dt = datetime(2026, 12, 30, 15, 30, 0, tzinfo=JST)

    with block_network():
        quote = parse_jpx_topix_text(
            raw_text,
            fetched_at=fixed_dt,
            last_modified="Wed, 30 Dec 2026 07:59:30 GMT",
        )

    assert quote.available is True
    assert quote.symbol == "TOPIX"
    assert quote.market_name == "TOPIX (東証株価指数)"
    assert quote.last_close == pytest.approx(3981.45)
    assert quote.change_points == pytest.approx(24.83)
    assert quote.change_pct == pytest.approx(0.0063, abs=1e-9)
    assert quote.change_pct_points == pytest.approx(0.63)
    assert quote.fetched_at == "2026-12-30T15:30:00+09:00"
    assert quote.last_modified == "Wed, 30 Dec 2026 07:59:30 GMT"
    assert quote.source == JPX_SOURCE_ID
    assert quote.source_label == JPX_SOURCE_LABEL
    assert quote.status_label is None
    assert quote.reason_label is None
    assert quote.error_category is None


def test_parse_jpx_topix_handles_negative_change_and_utf8_bom() -> None:
    """マイナス前日比・UTF-8 BOM付きテキストも正しく解釈できること。"""
    raw_text = (
        '\ufeff{"MainStockIndex":{"Topix":{'
        '"marketName":"TOPIX",'
        '"currentPrice":"2,654.10",'
        '"previousDayComparison":"-18.45",'
        '"previousDayRatio":"-0.69"'
        '}}}'
    )
    fixed_utc = datetime(2026, 12, 30, 6, 15, 0, tzinfo=timezone.utc)

    with block_network():
        quote = parse_jpx_topix_text(raw_text, fetched_at=fixed_utc)

    assert quote.available is True
    assert quote.last_close == pytest.approx(2654.10)
    assert quote.change_points == pytest.approx(-18.45)
    assert quote.change_pct == pytest.approx(-0.0069, abs=1e-9)
    assert quote.fetched_at == "2026-12-30T15:15:00+09:00"


@pytest.mark.parametrize(
    "bad_payload",
    [
        "",
        "<html>not json</html>",
        "{}",
        '{"MainStockIndex": {}}',
        '{"MainStockIndex": {"Topix": {"currentPrice": "-", "previousDayComparison": "0.00", "previousDayRatio": "0.00"}}}',
        '{"MainStockIndex": {"Topix": {"currentPrice": "0.00", "previousDayComparison": "0.00", "previousDayRatio": "0.00"}}}',
        '{"MainStockIndex": {"Topix": {"currentPrice": "3,981.45", "previousDayComparison": "-", "previousDayRatio": "0.63"}}}',
        '{"MainStockIndex": {"Topix": {"currentPrice": "3,981.45", "previousDayComparison": "24.83", "previousDayRatio": ""}}}',
    ],
)
def test_parse_jpx_topix_rejects_malformed_or_placeholder_payloads(bad_payload: str) -> None:
    """形式変更・欠損・プレースホルダは0埋めせずJpxFormatErrorを送出すること。"""
    with block_network():
        with pytest.raises(JpxFormatError):
            parse_jpx_topix_text(bad_payload)


def test_fetch_jpx_topix_success_with_injected_opener() -> None:
    """通信層を差し替えたオフライン実行で正常取得・鮮度日時・ヘッダ保持を確認。"""
    fixture_bytes = FIXTURE_PATH.read_bytes()
    fixed_dt = datetime(2026, 12, 30, 16, 0, 5, tzinfo=JST)

    def _fake_opener(req, timeout=15.0):
        return _FakeHttpResponse(
            fixture_bytes,
            headers={"Last-Modified": "Wed, 30 Dec 2026 07:59:30 GMT"},
        )

    with block_network():
        quote = fetch_jpx_topix(opener=_fake_opener, now_fn=lambda: fixed_dt)

    assert quote.available is True
    assert quote.last_close == pytest.approx(3981.45)
    assert quote.change_pct == pytest.approx(0.0063, abs=1e-9)
    assert quote.fetched_at == "2026-12-30T16:00:05+09:00"
    assert quote.to_dict()["source"] == "jpx"


def test_fetch_jpx_topix_returns_unavailable_on_network_failure_without_zero_fill() -> None:
    """通信失敗時は『取得不可＋通信失敗』を返し、0や推定値で埋めないこと。"""
    fixed_dt = datetime(2026, 12, 30, 16, 5, 0, tzinfo=JST)

    def _failing_opener(req, timeout=15.0):
        raise urllib.error.URLError("DNS lookup failed")

    with block_network():
        quote = fetch_jpx_topix(opener=_failing_opener, now_fn=lambda: fixed_dt)

    assert quote.available is False
    assert quote.last_close is None
    assert quote.change_points is None
    assert quote.change_pct is None
    assert quote.change_pct_points is None
    assert quote.fetched_at == "2026-12-30T16:05:00+09:00"
    assert quote.status_label == "取得不可"
    assert quote.reason_label == "通信失敗"
    assert quote.error_category == "network"


def test_fetch_jpx_topix_returns_unavailable_on_format_change_without_zero_fill() -> None:
    """JPXファイル形式変更時は『取得不可＋形式変更』を返し、0や推定値で埋めないこと。"""
    fixed_dt = datetime(2026, 12, 30, 16, 10, 0, tzinfo=JST)

    def _changed_format_opener(req, timeout=15.0):
        return _FakeHttpResponse(b'{"UnexpectedRoot": {}}')

    with block_network():
        quote = fetch_jpx_topix(opener=_changed_format_opener, now_fn=lambda: fixed_dt)

    assert quote.available is False
    assert quote.last_close is None
    assert quote.change_points is None
    assert quote.change_pct is None
    assert quote.fetched_at == "2026-12-30T16:10:00+09:00"
    assert quote.status_label == "取得不可"
    assert quote.reason_label == "形式変更"
    assert quote.error_category == "format"
