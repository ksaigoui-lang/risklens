# Stooq 日次終値の実通信検証

2026-12-28 04:53 UTC（実行環境時刻）。対象は2025-11-01以上、2026-12-28未満。HTTP応答は受信できたが、4系列とも価格CSVを取得できなかった。タイムアウトは発生していない。

| 対象 | Stooq記号 | StooqSource | 共通日数 | 最大差異率 | 平均差異率 |
|---|---|---|---|---|---|
| AAPL | aapl.us | HTTP 404 | 算出不可 | — | — |
| MSFT | msft.us | HTTP 404 | 算出不可 | — | — |
| 7203.T | 7203.jp | HTTP 404 | 算出不可 | — | — |
| USD/JPY | usdjpy | HTTP 404 | 算出不可 | — | — |

## 経路と応答

- 既存の StooqSource（urllib、15秒）から `https://stooq.com/q/d/l/?s=aapl.us&d1=20251101&d2=20261227&i=d` の s を表の記号に置換。全件 `HTTP Error 404: Not Found`。AAPL の本文は `The page you requested does not exist or has been moved`。
- urllib で期間指定を外した `/q/d/l/?s=記号&i=d` を stooq.com と stooq.pl の両方で確認。各4件とも HTTP 404、text/html。
- curl では stooq.com の同一AAPL期間指定URL、両ドメインのAAPL期間指定なしURL、stooq.com のトップページで HTTP 200、text/html。本文は `This site requires JavaScript to verify your browser. Please enable JavaScript and reload.`。ブラウザ確認の回避は行っていない。

## 判定保留

本環境の既存取得経路では実価格へのフォールバックは成立しなかった。URL移転、記号の誤り、配信制限のどれが原因かは確定できない。実応答の冒頭だけをエラー用フィクスチャとして保存し、HTTP例外とHTML本文を価格として受理しないことを検証した。正常な実CSVのパースは未検証。アダプタ変更なし。

Stooqの価格がないためyfinanceとの比較は停止。ゼロ補完、別データによる代用は行っていない。CSV取得後の比較では各銘柄で双方の非欠損共通日を直近250件まで取り、100 × |Stooq Close / Yahoo 終値 − 1| の最大・平均を集計する。株式はYahooの Close と Adj Close を区別し、為替は Close を使用する。Stooq側の配当・分割調整と通貨は未確認で、1%基準による実用性は判定できない。
