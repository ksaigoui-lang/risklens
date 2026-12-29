# 銘柄ごとの過去分布内の位置

`from risklens.positions import symbol_position` で読み込み、`symbol_position("AAPL")` を呼ぶ。公開価格での確認には yfinance 1.9.0 を使用した。通常取引の終了時刻を東京15時30分、米国東部16時とし、直近730暦日から取得する。短縮取引日は通常の終了時刻まで当日を除く。既存の YahooSource を継承し、価格と倍率は独立に処理する。テストでは prices と fundamentals を差し替えられる。prices だけを渡すと同じオブジェクトから両方を取得する。

- as_of は最終有効終値の日付。valuation_as_of は配信元の regularMarketTime の市場現地日付。決算の公表日を示すものではない。異なるときは data_quality に記録する。
- stretch と valuation の各項目には value と status がある。欠損は null。data_quality に項目ごとの理由も返す。外部通信を伴うのは明示的に呼び出したときだけ。
- stretch は現地通貨の調整後終値を使用。欠損行を除き、観測数で窓を数える。非取引日を含む日付の飛びを埋めない。

| 項目 | 定義 |
|---|---|
| rsi14 | 14変化の平均で初期化したWilder方式。横ばいは既存仕様の50 |
| sma200_gap_pct | 100 × (終値 / 直近200件の単純平均 − 1) |
| percent_b | (終値 − 下限) / (上限 − 下限)。20件平均 ± 母標準偏差の2倍。0〜1の外も保持 |
| z20 | 直近250件の日次対数リターンの平均 μ と標本標準偏差 s を用い、(直近20件の和 − 20μ) / (√20 × s)。直近20件も推定窓に含める。日次の自己相関を考慮しない尺度換算 |
| per / provider_per | Yahoo の trailingPE / forwardPE をそのまま区別して返す |
| pbr / psr | priceToBook / priceToSalesTrailing12Months |
| dividend_yield_pct | trailingAnnualDividendYield × 100 |
| fcf_yield_pct | freeCashflow / marketCap × 100。両者の通貨一致と正の時価総額が必要。負のFCFも保持 |

valuation は各項目に percentile、history_count、history_start、history_end を持つ。基準日より前の有効な四半期値が4件以上の場合、100 ×（現在値未満の件数 ＋ 同値件数の半分）/ 有効件数。履歴取得は get_valuation_measures を使用し、Current 列を除外。取得元が対応しない利回り履歴は補完しない。ValuationSource.history で同じ単位の日付別データを供給すれば利回りも集計できる。件数によって順位の刻みが大きく変わる。過去の配信内容の改訂は復元しない。
