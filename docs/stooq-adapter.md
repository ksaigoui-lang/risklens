# Stooq 価格取得アダプタと Yahoo Finance フォールバック設計（`docs/stooq-adapter.md`）

## 1. 実装概要

- **実装モジュール**: `src/risklens/stooq.py`
  - `StooqSource`: 既存プロトコル `risklens.prices.PriceSource`（`close(ticker, start, end) -> pd.Series`）に準拠した Stooq 日次 CSV 取得アダプタ。
  - `FallbackPriceSource`: プライマリ取得元（既定 `YahooSource`）が例外・未インストール・空系列で失敗した際にのみフォールバック取得元（既定 `StooqSource`）へ切り替えるラッパ。双方失敗時は両方のエラー理由を保持した `PriceError` を送出し、欠損値の 0 埋めは行わない。
- **画面への接続**: `src/risklens/optimization_app.py` の既定価格ソース（`default_market_source()`）に `DailyCache(FallbackPriceSource(YahooSource(), StooqSource()))` を接続済み。

## 2. ティッカー変換規約（`to_stooq_symbol`）

| RiskLens / Yahoo 形式 | Stooq 形式 | 備考 |
| --- | --- | --- |
| `AAPL`, `MSFT`, `BRK-B` | `aapl.us`, `msft.us`, `brk-b.us` | 米国株は `.us` を自動付与 |
| `7203.T`, `6758.T` | `7203.jp`, `6758.jp` | 東証 `.T` を `.jp` へ変換 |
| `USDJPY=X`, `JPY=X` | `usdjpy` | 為替スポット |
| `^N225`, `^GSPC`, `^DJI`, `^IXIC` | `^nkx`, `^spx`, `^dji`, `^ndq` | 主要株価指数 |

- URL 形式: `https://stooq.com/q/d/l/?s=<symbol>&d1=<YYYYMMDD>&d2=<YYYYMMDD(end-1日)>&i=d`（`load_prices` の半開区間 `[start, end)` と整合させるため `d2 = end - 1日`）。
- 異常処理: `No data` 応答、必須列（`Date`, `Close`）欠落、不正日付・重複日付、0以下・非有限終値はすべて `PriceError` を送出する。

## 3. 実通信照合の状況と再現手順

- **2026-12-28 検証環境での実通信確認**:
  - 本リモート VM 環境から `https://stooq.com/q/d/l/?s=aapl.us&i=d` へ `curl` を実行したところ、**接続タイムアウト（`curl: (28) Connection timed out`）** となり、`stooq.com` への実通信が通らなかった（`query1.finance.yahoo.com` および `fred.stlouisfed.org` は HTTP 200）。
  - したがって、**同一銘柄・同一期間での yfinance vs Stooq 実通信終値比較は本環境では未検証**とし、単体・統合テストはすべて保存済み合成 CSV フィクスチャ（`tests/fixtures/stooq/*.csv`）でオフライン完結させている。
- **実通信が通る環境での検算手順**:
  ```bash
  PYTHONPATH=src python -c "
  import numpy as np, pandas as pd
  from risklens.prices import YahooSource, load_prices
  from risklens.stooq import StooqSource

  start, end = '2026-01-01', '2026-12-26'
  for ticker in ('AAPL', '7203.T'):
      y_px, _ = load_prices(YahooSource(), [ticker], start, end, include_fx=False)
      s_px, _ = load_prices(StooqSource(), [ticker], start, end, include_fx=False)
      df = pd.concat([y_px[ticker].rename('yahoo'), s_px[ticker].rename('stooq')], axis=1).dropna()
      rel_diff = ((df['yahoo'] - df['stooq']).abs() / df['yahoo']).max()
      print(ticker, 'common_days=', len(df), 'max_rel_diff=', f'{rel_diff:.6%}')
  "
  ```
- **比較時の注意**: Stooq の日次終値は配当・分割調整の反映タイミングや為替のカットオフ時刻（NY 引け vs 東京時刻）が Yahoo Finance `Adj Close` / `USDJPY=X` と若干異なる場合があるため、配当権利落ちをまたぐ長期比較では数 bps〜配当利回り分の差が生じ得る。
