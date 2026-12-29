# 投資信託の指数近似

証券会社CSVの投信行は引き続き `cash_equivalents` に分ける。新たに投信名を保持するため、変換後のローカルJSONも機密情報としてリポジトリ外で管理する。旧JSONで名称が「投信相当額」の行は対応付けできない。元のCSVをローカルで再変換する。既存の画面や通常の保有計算には自動適用しない。

## 呼び出し例

以下は架空の名称を使った例。既存の `load_local_holdings` が返した snapshot と、テスト用の合成 PriceSource を渡す。

```python
from risklens.fund_proxy import Benchmark, fund_risk

rules = {
    "合成ファンド甲": "^GSPC",
    "合成ファンド乙": Benchmark("^GSPC", currency="USD", fx_hedged=True),
    "合成ファンド丙": Benchmark("^N225", currency="JPY"),
}
result = fund_risk(snapshot.holdings, rules, "2025-01-06", "2025-01-10",
                   usdjpy_spot=100, source=synthetic_source, is_synthetic_history=True)
```

- 文字列指定は米ドル建て・ヘッジなし。円建て指数は明示的に JPY を指定する。通貨や指数を名前から推測しない。名称はCSVと同じNFKC正規化と前後の空白除去後に完全一致させる。同名の複数行は別の内部IDと評価額を維持する。
- 本番の取得元は既存の YahooSource。source を省略すると価格取得時に外部通信が発生する。送信対象は株式・指数の記号と必要な場合のドル円、取得期間。終了日は含めない。投信名・内部ID・評価額は送信しない。
- 米ドル建てヘッジなしは既存の米国株用処理で (1 + 指数リターン) × (1 + ドル円リターン) − 1 を計算。投信の評価額は円のまま維持する。米国株の評価には基準ドル円の明示が必要。円評価の投信しか外貨要因がない場合は、内部換算とその逆換算に同一の最終有効レートを用いる。ヘッジあり・円建て指数は現地通貨リターンのみ。全参加系列の共通価格日でリターン計算前に整列する。
- 未設定投信は excluded_funds と warnings に返す。比率の分母にも含めず、残る資産だけで集計する。通常の円現金は分母に残す。対象価格が一つもなければ panel、var_es_95、risk_contribution は None。指定済みの指数・為替の取得失敗は PriceError を送出する。
- approximations は投信ごとの symbol、benchmark、currency、fx_hedged、value_jpy、is_approximation を保持する。panel.returns_df の列とリスク寄与度の行は symbol で照合する。95% VaR・ES は取得期間の共通観測に対する等確率ヒストリカル法で、現在の評価比率を固定する。
- 指数終値と投信基準価額には配当、信託報酬、為替評価時刻、休日、連動誤差などの差がある。ヘッジコストは含めていない。実績口座損益を表さない。
