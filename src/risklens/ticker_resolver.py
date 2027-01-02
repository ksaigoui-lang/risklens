"""Server-side ticker resolution from company names (EN/JA), TSE codes, or tickers.

Design rules:
- Zero `gs_quant` imports.
- Centralizes resolution for both `/history` and `/api/stock-detail`.
- Resolution order:
    1. `DEMO` -> `DEMO` (synthetic demo)
    2. Built-in alias dictionary (EN/JA major US & JP stocks) -> instant offline match
    3. Explicit TSE code (`5803.T`) or bare 4-char TSE code (`5803`, `123A`) -> `<CODE>.T`
    4. Direct US ticker (`NVDA`, `AAPL`, `BRK-B`) -> `<TICKER>`
    5. Yahoo Finance Search API fallback -> unique match or explicit `AmbiguousTickerError`
       with selectable candidates (never silently guesses when multiple candidates match).
"""
from __future__ import annotations

import json
import re
import unicodedata
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Protocol, Sequence

_TSE_FULL_RE = re.compile(r"^[0-9]{3}[0-9A-Z]\.T$")
_TSE_BARE_RE = re.compile(r"^[0-9]{3}[0-9A-Z]$")
_US_TICKER_RE = re.compile(r"^[A-Z]{1,5}(?:-[A-Z])?$")
_SUPPORTED_SYMBOL_RE = re.compile(r"^(?:[A-Z]{1,5}(?:-[A-Z])?|[0-9]{3}[0-9A-Z]\.T)$")
_SUPPORTED_QUOTE_TYPES = frozenset({"EQUITY", "ETF"})

_CORP_SUFFIX_RE = re.compile(
    r"(?:^株式会社|株式会社$|\(株\)$|ホールディングス$|グループ$"
    r"|\b(?:inc\.?|corp\.?|corporation|co\.?,?\s*ltd\.?|ltd\.?|limited|plc|holdings?|group)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TickerCandidate:
    """Selectable candidate returned when Yahoo Search yields multiple matches."""

    symbol: str
    name: str
    exchange: str = ""
    quote_type: str = "EQUITY"

    def to_dict(self) -> dict[str, str]:
        return {
            "symbol": self.symbol,
            "name": self.name,
            "exchange": self.exchange,
            "quote_type": self.quote_type,
        }


@dataclass(frozen=True)
class ResolvedTicker:
    """Canonical ticker resolved from a user query."""

    symbol: str
    query: str
    name: Optional[str] = None
    source: str = "direct"


class TickerResolutionError(ValueError):
    """Base error for ticker lookup and validation."""

    error_code: str = "invalid_ticker"


class TickerNotFoundError(TickerResolutionError):
    """Raised when no supported US/TSE ticker matches the query."""

    error_code: str = "ticker_not_found"


class AmbiguousTickerError(TickerResolutionError):
    """Raised when multiple plausible candidates match; UI should let the user choose."""

    error_code: str = "ambiguous_ticker"

    def __init__(self, query: str, candidates: Sequence[TickerCandidate]) -> None:
        self.query = query
        self.candidates: tuple[TickerCandidate, ...] = tuple(candidates)
        names = " / ".join(f"{c.symbol}({c.name})" for c in self.candidates[:4])
        super().__init__(
            f"「{query}」に複数の候補が見つかりました。候補から銘柄を選択してください: {names}"
        )


class TickerSearchProvider(Protocol):
    """Pluggable search backend (Yahoo Finance in production, stub in offline tests)."""

    def search(self, query: str, *, max_results: int = 10) -> Sequence[Mapping[str, Any]]:
        ...


class YahooSearchProvider:
    """Yahoo Finance Search API client (uses `yfinance.Search` with urllib fallback)."""

    def search(self, query: str, *, max_results: int = 10) -> Sequence[Mapping[str, Any]]:
        try:
            import yfinance as yf

            if hasattr(yf, "Search"):
                res = yf.Search(query, max_results=max_results)
                quotes = getattr(res, "quotes", None)
                if isinstance(quotes, list):
                    return quotes
        except Exception:
            pass

        url = (
            "https://query1.finance.yahoo.com/v1/finance/search?"
            + urllib.parse.urlencode({"q": query, "quotesCount": max_results, "newsCount": 0})
        )
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; RiskLens/1.0)",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise TickerNotFoundError(
                f"「{query}」の銘柄検索に失敗しました（外部検索APIに接続できませんでした）。ティッカー（例: NVDA・5803.T）で直接指定してください。"
            ) from exc
        quotes = payload.get("quotes")
        return quotes if isinstance(quotes, list) else []


def _normalize_key(text: str) -> str:
    """NFKC-normalize, lowercase, and collapse spaces/punctuation for alias matching."""
    norm = unicodedata.normalize("NFKC", text).strip().lower()
    norm = re.sub(r"[\s　]+", " ", norm)
    return norm


def _strip_corp_suffix(text: str) -> str:
    cleaned = _CORP_SUFFIX_RE.sub("", text)
    cleaned = re.sub(r"[\s　,./・]+", " ", cleaned).strip()
    return cleaned


# Canonical alias table: (symbol, display_name, [aliases...])
_ALIAS_SPECS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    # --- Major US equities ---
    ("NVDA", "NVIDIA", ("nvidia", "エヌビディア", "エヌヴィディア")),
    ("AAPL", "Apple", ("apple", "アップル")),
    ("MSFT", "Microsoft", ("microsoft", "マイクロソフト")),
    ("GOOGL", "Alphabet (Google)", ("alphabet", "google", "アルファベット", "グーグル")),
    ("AMZN", "Amazon", ("amazon", "アマゾン")),
    ("META", "Meta Platforms", ("meta", "facebook", "メタ", "フェイスブック")),
    ("TSLA", "Tesla", ("tesla", "テスラ")),
    ("AVGO", "Broadcom", ("broadcom", "ブロードコム")),
    ("AMD", "AMD", ("amd", "エーエムディー", "アドバンストマイクロデバイセズ")),
    ("INTC", "Intel", ("intel", "インテル")),
    ("TSM", "TSMC", ("tsmc", "台湾積体電路製造", "台湾セミコンダクター")),
    ("NFLX", "Netflix", ("netflix", "ネットフリックス")),
    ("ORCL", "Oracle", ("oracle", "オラクル")),
    ("CRM", "Salesforce", ("salesforce", "セールスフォース")),
    ("ADBE", "Adobe", ("adobe", "アドビ")),
    ("CSCO", "Cisco", ("cisco", "シスコ")),
    ("PLTR", "Palantir", ("palantir", "パランティア")),
    ("BRK-B", "Berkshire Hathaway", ("berkshire", "berkshire hathaway", "バークシャー", "バークシャーハサウェイ")),
    ("JPM", "JPMorgan Chase", ("jpmorgan", "jp morgan", "jpmorgan chase", "jpモルガン")),
    ("LLY", "Eli Lilly", ("eli lilly", "lilly", "イーライリリー")),
    ("PFE", "Pfizer", ("pfizer", "ファイザー")),
    ("COST", "Costco", ("costco", "コストコ")),
    ("WMT", "Walmart", ("walmart", "ウォルマート")),
    ("KO", "Coca-Cola", ("coca-cola", "coca cola", "コカコーラ", "コカ・コーラ")),
    ("JNJ", "Johnson & Johnson", ("johnson & johnson", "johnson and johnson", "ジョンソンエンドジョンソン", "ジョンソン・エンド・ジョンソン")),
    ("XOM", "Exxon Mobil", ("exxon", "exxon mobil", "エクソン", "エクソンモービル")),
    ("DIS", "Walt Disney", ("disney", "walt disney", "ディズニー")),
    ("V", "Visa", ("visa", "ビザ")),
    ("MA", "Mastercard", ("mastercard", "マスターカード")),
    ("NKE", "Nike", ("nike", "ナイキ")),
    ("SBUX", "Starbucks", ("starbucks", "スターバックス")),
    ("MCD", "McDonald's", ("mcdonalds", "mcdonald's", "マクドナルド")),
    ("F", "Ford Motor", ("ford", "ford motor", "フォード")),
    # --- Major Japanese equities (TSE .T) ---
    ("5803.T", "フジクラ", ("フジクラ", "藤倉", "fujikura")),
    ("5801.T", "古河電気工業", ("古河電工", "古河電気工業", "furukawa electric")),
    ("5802.T", "住友電気工業", ("住友電工", "住友電気工業", "sumitomo electric")),
    ("7203.T", "トヨタ自動車", ("トヨタ", "トヨタ自動車", "toyota", "toyota motor")),
    ("6758.T", "ソニーグループ", ("ソニー", "ソニーグループ", "sony")),
    ("7974.T", "任天堂", ("任天堂", "ニンテンドー", "nintendo")),
    ("9984.T", "ソフトバンクグループ", ("ソフトバンクグループ", "ソフトバンクg", "sbg", "softbank group")),
    ("9434.T", "ソフトバンク", ("ソフトバンク", "softbank")),
    ("6861.T", "キーエンス", ("キーエンス", "keyence")),
    ("8035.T", "東京エレクトロン", ("東京エレクトロン", "東エレク", "tokyo electron")),
    ("6857.T", "アドバンテスト", ("アドバンテスト", "advantest")),
    ("6920.T", "レーザーテック", ("レーザーテック", "lasertec")),
    ("6146.T", "ディスコ", ("ディスコ", "disco")),
    ("6501.T", "日立製作所", ("日立", "日立製作所", "hitachi")),
    ("7011.T", "三菱重工業", ("三菱重工", "三菱重工業", "mitsubishi heavy", "mitsubishi heavy industries")),
    ("7012.T", "川崎重工業", ("川崎重工", "川崎重工業", "kawasaki heavy")),
    ("7013.T", "IHI", ("ihi", "石川島播磨")),
    ("8306.T", "三菱UFJフィナンシャル・グループ", ("三菱ufj", "三菱ufjフィナンシャル", "mufg")),
    ("8316.T", "三井住友フィナンシャルグループ", ("三井住友", "三井住友フィナンシャル", "smfg")),
    ("8411.T", "みずほフィナンシャルグループ", ("みずほ", "みずほフィナンシャル", "mizuho")),
    ("8058.T", "三菱商事", ("三菱商事", "mitsubishi corp", "mitsubishi corporation")),
    ("8031.T", "三井物産", ("三井物産", "mitsui & co")),
    ("8001.T", "伊藤忠商事", ("伊藤忠", "伊藤忠商事", "itochu")),
    ("8053.T", "住友商事", ("住友商事", "sumitomo corp", "sumitomo corporation")),
    ("8002.T", "丸紅", ("丸紅", "marubeni")),
    ("9983.T", "ファーストリテイリング", ("ファーストリテイリング", "ファストリ", "ユニクロ", "fast retailing", "uniqlo")),
    ("6098.T", "リクルートホールディングス", ("リクルート", "リクルートホールディングス", "recruit")),
    ("4063.T", "信越化学工業", ("信越化学", "信越化学工業", "shin-etsu")),
    ("4519.T", "中外製薬", ("中外製薬", "chugai")),
    ("4502.T", "武田薬品工業", ("武田薬品", "武田薬品工業", "takeda")),
    ("9432.T", "NTT", ("ntt", "日本電信電話")),
    ("9433.T", "KDDI", ("kddi",)),
    ("7267.T", "本田技研工業", ("ホンダ", "本田技研", "本田技研工業", "honda")),
    ("7261.T", "マツダ", ("マツダ", "mazda")),
    ("7269.T", "スズキ", ("スズキ", "suzuki")),
    ("7270.T", "SUBARU", ("スバル", "subaru")),
    ("6752.T", "パナソニック ホールディングス", ("パナソニック", "panasonic")),
    ("7751.T", "キヤノン", ("キヤノン", "キャノン", "canon")),
    ("7731.T", "ニコン", ("ニコン", "nikon")),
    ("4755.T", "楽天グループ", ("楽天", "楽天グループ", "rakuten")),
    ("4661.T", "オリエンタルランド", ("オリエンタルランド", "oriental land")),
    ("6902.T", "デンソー", ("デンソー", "denso")),
    ("6981.T", "村田製作所", ("村田製作所", "村田", "murata")),
    ("6954.T", "ファナック", ("ファナック", "fanuc")),
    ("6367.T", "ダイキン工業", ("ダイキン", "ダイキン工業", "daikin")),
    ("2914.T", "日本たばこ産業", ("jt", "日本たばこ産業")),
    ("3382.T", "セブン＆アイ・ホールディングス", ("セブン&アイ", "セブンアイ", "seven & i")),
    ("8267.T", "イオン", ("イオン", "aeon")),
)

TICKER_ALIASES: dict[str, tuple[str, str]] = {}
for _sym, _disp, _names in _ALIAS_SPECS:
    for _alias in _names:
        TICKER_ALIASES[_normalize_key(_alias)] = (_sym, _disp)


def _filter_supported_candidates(quotes: Sequence[Mapping[str, Any]]) -> list[TickerCandidate]:
    """Filter Yahoo Search results to supported US / TSE equities & ETFs, preserving order."""
    seen: set[str] = set()
    out: list[TickerCandidate] = []
    for row in quotes:
        if not isinstance(row, Mapping):
            continue
        raw_sym = str(row.get("symbol") or "").strip().upper()
        if not raw_sym or raw_sym in seen:
            continue
        if not _SUPPORTED_SYMBOL_RE.fullmatch(raw_sym):
            continue
        qtype = str(row.get("quoteType") or "EQUITY").strip().upper()
        if qtype and qtype not in _SUPPORTED_QUOTE_TYPES:
            continue
        name = str(row.get("shortname") or row.get("longname") or raw_sym).strip()
        exchange = str(row.get("exchDisp") or row.get("exchange") or "").strip()
        seen.add(raw_sym)
        out.append(
            TickerCandidate(
                symbol=raw_sym,
                name=name,
                exchange=exchange,
                quote_type=qtype or "EQUITY",
            )
        )
    return out


def resolve_ticker(
    raw_query: str,
    *,
    search_provider: Optional[TickerSearchProvider] = None,
) -> ResolvedTicker:
    """Resolve a company name (EN/JA), TSE 4-char code, or ticker into a canonical ticker."""
    raw = unicodedata.normalize("NFKC", raw_query or "").strip()
    if not raw:
        raise TickerResolutionError(
            "銘柄名またはティッカーを入力してください（例: NVIDIA・フジクラ・NVDA・5803.T）"
        )

    upper = raw.upper()
    if upper == "DEMO":
        return ResolvedTicker(symbol="DEMO", query=raw, name="合成デモ", source="demo")

    # 1. Alias dictionary (checked BEFORE US ticker regex so 4-5 char names like APPLE/TESLA/SONY/VISA hit alias)
    norm_key = _normalize_key(raw)
    if norm_key in TICKER_ALIASES:
        sym, disp = TICKER_ALIASES[norm_key]
        return ResolvedTicker(symbol=sym, query=raw, name=disp, source="alias")

    stripped_key = _strip_corp_suffix(norm_key)
    if stripped_key and stripped_key in TICKER_ALIASES:
        sym, disp = TICKER_ALIASES[stripped_key]
        return ResolvedTicker(symbol=sym, query=raw, name=disp, source="alias")

    # 2. Explicit TSE code (e.g. 5803.T, 7203.T, 123A.T)
    if _TSE_FULL_RE.fullmatch(upper):
        return ResolvedTicker(symbol=upper, query=raw, source="direct")

    # 3. Bare 4-char TSE code (e.g. 5803, 7203, 123A) -> <CODE>.T
    if _TSE_BARE_RE.fullmatch(upper):
        return ResolvedTicker(symbol=f"{upper}.T", query=raw, source="tse_code")

    # 4. Direct US ticker (1-5 ASCII letters with optional class suffix like BRK-B)
    if _US_TICKER_RE.fullmatch(upper):
        return ResolvedTicker(symbol=upper, query=raw, source="direct")

    # 5. Yahoo Finance Search API fallback
    provider: TickerSearchProvider = (
        search_provider if search_provider is not None else YahooSearchProvider()
    )
    quotes = provider.search(raw, max_results=10)
    candidates = _filter_supported_candidates(quotes)

    if not candidates:
        raise TickerNotFoundError(
            f"「{raw}」に一致する銘柄が見つかりませんでした。ティッカー（例: NVDA・5803.T）または別の会社名でお試しください。"
        )

    if len(candidates) == 1:
        c = candidates[0]
        return ResolvedTicker(symbol=c.symbol, query=raw, name=c.name, source="yahoo_search")

    # Check if there is a unique exact match on symbol or full company name
    # (never strip corporate suffixes here so broad queries like "Mitsubishi" stay ambiguous)
    q_norm = _normalize_key(raw)
    exact_matches = [
        c
        for c in candidates
        if c.symbol.lower() == q_norm or _normalize_key(c.name) == q_norm
    ]
    if len(exact_matches) == 1:
        c = exact_matches[0]
        return ResolvedTicker(symbol=c.symbol, query=raw, name=c.name, source="yahoo_search")

    # Multiple plausible candidates -> do NOT guess silently; return candidates for user selection
    raise AmbiguousTickerError(raw, candidates[:8])
