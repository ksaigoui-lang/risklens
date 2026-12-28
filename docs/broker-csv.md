# 保有明細CSVのローカル変換

SBI証券を主対象、楽天証券を予備とする。証券会社の口座管理や保有商品一覧から保有明細をCSVで取得する。取引履歴は対象外。画面や出力時期で項目が変わるため、実際のヘッダーと通貨を手元で確認する。検証済みなのは合成例のみ。

**実CSVと変換後のJSONはリポジトリ外の非公開ディレクトリで管理する。** 口座情報、氏名、明細やファイルをチャット、ログ、Gitに貼り付けない。インポート処理は外部通信を行わない。JSONも平文の保有情報なので共有や同期に注意する。

## 手順

PythonでRiskLensを読み込める環境（例としてリポジトリ直下で `PYTHONPATH=src python`）から実行する。ホーム直下の専用ディレクトリに入力を置く。

```python
from pathlib import Path
from risklens.broker_csv import read_broker_csv, save_local_json
from risklens.local_loader import load_local_holdings

base = Path.home() / "risklens-private"
result = read_broker_csv(base / "positions.local.csv", broker="sbi")
for warning in result.warnings:
    print(warning.line, warning.reason)
```

行番号はファイル先頭を1とし、全体の警告は0。警告と `result.totals()` を手元で原本と照合する。未変換行や重複があると出力は一部の明細だけになる。必要な修正と再取込を済ませてから次を実行する。

```python
path = save_local_json(result, base / "positions.local.json")
snapshot = load_local_holdings(path)
```

保存先のディレクトリは事前に作る。既存の `*.local.json` 除外規則に合わせ、末尾が同形式の新規ファイルだけを作成する。Git管理下は除外設定にかかわらず拒否。POSIXでは所有者のみ読み書き可能。上書きはしない。米国株の円換算時は別途基準のドル円が必要。

## 対応範囲

- UTF-8（BOM可）、Shift_JIS（CP932で読込）。カンマ入り数値はCSVの引用符で囲む。
- SBIでは「株式（現物/特定預り）」「米国株式（現物/特定預り）」「投資信託（金額/特定預り）」等の区分と、直後のヘッダーを順次解釈する。銘柄（コード）は「5803 合成電線」「合成電線（5803）」の形に対応。単独コード列・銘柄名列にも対応する。
- 楽天は `broker="rakuten"` として、商品区分・銘柄コード・銘柄名・保有数量・平均取得価額・現在値・評価額・通貨の表を使用する。
- 国内株はJPYで `5803.T` の形式、米国株はUSDで英字ティッカーのまま保持する。明示された通貨と商品区分の矛盾、円換算した米国株評価額、取得単価の欠損、重複銘柄等は警告対象。米国株は取得単価・現在値・評価額すべて米ドル建ての表を使用する。
- 株式の数量は quantity、取得単価は acquisition_price_native、現在値は unit_price_native、評価額は market_value_native。金額はJSONに十進文字列で保存。既存ローダーに合わせて数量×現在値の許容差は0.05通貨単位または計算値の0.01%の大きいほう。評価額を逆算して補わない。
- 円建て投信は `cash_equivalents` に分離し、各行で警告する。JSONでは行別の内部識別子を付けて jpy_cash とし、価格取得から外す。投信自体の値動きを計算に含めないため、リスクを過小評価し得る。
- 検算用の「合計,通貨,金額」行があれば通貨別に照合する。実ファイルの集計行の形式が異なる場合は原本と個別に照合する。

## 合成例

`tests/fixtures/brokers/` の両社各2ファイルは同一の架空明細。株式4件と投信2件で、JPYは株式20,000円と投信15,000円の計35,000円、USDは350.75ドル。為替換算による通貨の合算は行わない。
