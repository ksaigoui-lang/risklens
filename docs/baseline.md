# ベースライン調査記録（`docs/baseline.md`）

## 1. 作業ディレクトリ・Git状態・実行環境

| 項目 | 確認結果 |
| --- | --- |
| 作業ディレクトリ | `/Users/saigoukei/Developer/risklens` |
| Git ブランチ | `main`（`origin/main` 追跡） |
| 調査開始時の HEAD | `1add152c3430c96b60658d62ec7a26c09444efc0`（`Initial commit`, 2026-12-26 23:35:18 +0900） |
| 調査開始時の変更状態 | クリーン（未追跡・変更ファイルなし） |
| 既存トラック済みファイル | `README.md`（2行）、`.gitignore`（223行、Python 標準テンプレート） |
| OS / CPU | macOS 26.0.1（Build `25A362`） / `arm64` |
| ホスト Python | `/usr/bin/python3`（`Python 3.9.6`, Apple CommandLineTools）。Python 3.10+ は未導入 |
| ホスト環境保護 | システム Python に `gs_quant` 等は未導入・未変更。検証は `.gitignore` 対象の `.venv/` に隔離 |

既存 `README.md` の内容（全文）:

- `# risklens`
- `日米株ポートフォリオの円建てリスク分析ツール（個人研究）`

---

## 2. 既存ダッシュボード相当ファイルの探索結果

以下のファイルおよび相当物をリポジトリ全階層で探索した。

- `build.py`（またはデータ生成・集計スクリプト）: **不在**
- `data.json`（またはポートフォリオ・時系列出力データ）: **不在**
- `dashboard.html`（または画面テンプレート・フロントエンド資産）: **不在**
- 依頼文で言及された「添付の開発方針」に相当する文書ファイル: **作業ディレクトリおよびプロンプト添付内に不在**

方針に従い、**存在しない既存ダッシュボードの架空仕様は一切作成しない**。本フェーズでは、既存ファイル（`README.md`、`.gitignore`）を変更せず、独立した合成データ検証基盤・`gs-quant` 一次調査・比較テストのみを構築した。

---

## 3. 既存仕様の確認一覧（実ファイル不在のため未確認）

実ファイル（`build.py` / `data.json` / `dashboard.html` 相当）が配置された際に確定させるべきベースライン項目を以下に整理する。現時点ではいずれも **実ファイル不在・未確認** である。

| 確認軸 | 現在のステータス | 実ファイル配置後に確認すべき事項 |
| --- | --- | --- |
| 入力から画面までの経路 | 実ファイル不在・未確認 | 保有データ入力形式、前処理、集計バッチ、出力 JSON スキーマ、HTML 描画経路 |
| データ元 | 実ファイル不在・未確認 | 日本株・米国株・USD/JPY・ベンチマークの取得元（CSV / API / ベンダ）とキャッシュ方式 |
| 時刻・締切 | 実ファイル不在・未確認 | 東証引け（JST）・米国市場引け（ET）・為替基準時刻（仲値 / NYクローズ）の対応日ルール |
| 通貨・為替換算 | 実ファイル不在・未確認 | USD 資産の JPY 換算式、為替欠損日の補間方式、為替寄与と株価寄与の分離有無 |
| 調整方法 | 実ファイル不在・未確認 | 株式分割・配当（調整後終値か生終値か）、コーポレートアクション、売買・入出金の扱い |
| 現行指標の式 | 実ファイル不在・未確認 | リターン定義（単純/対数）、窓長、最小観測数、年率化係数、標準偏差分母（`N-1`/`N`）、VaR・DD の定義 |
| 既存計算との差分比較 | 比較対象なし（未確認） | 既存本番計算が存在しないため差分比較は未実施 |

---

## 4. 秘密情報・保有額の保護ルール

- 実口座情報、保有株数・評価額、API キー、GS Marquee 認証情報（`GS_CLIENT_ID` / `GS_CLIENT_SECRET` 等）は本リポジトリ・テスト・ログに一切含めない。
- `.gitignore` により `.env`、`.envrc`、`.venv`、キャッシュ類は追跡対象外となっている。
- 今回の比較検証では決定論的な合成データ（`src/risklens/synthetic.py`）のみを使用し、計算実行時には環境変数 `GS_*` を除去したうえでアウトバウンド通信を遮断している。

---

## 5. 独立合成データ検証のベースライン設計

日米株保有者の「円でいくら失いうるか、何が原因か、どの仮定で結果が変わるか」という目標に沿い、データ生成と計算を明確に分離したオフライン検証基盤を作成した。

### モジュール構成と責務分離

| ファイル | 責務 | `gs_quant` 依存 |
| --- | --- | --- |
| `src/risklens/synthetic.py` | 決定論的合成日次系列の生成（データ層）。日本株 JPY、米国株 USD、USD/JPY、円換算米国株 JPY、ベンチマーク JPY、同期欠損版、日米祝日非対称欠損版 | なし |
| `src/risklens/specs.py` | 計算仮定を明示する不変仕様 `MetricSpec` と結果型 `MetricResult` | なし |
| `src/risklens/metrics_pandas.py` | 独立した純 pandas / numpy 実装（`volatility` / `correlation` / `beta`） | なし |
| `src/risklens/gs_quant_adapter.py` | **GS Quant 専用隔離モジュール**。インポート・パラメータ変換・明示的エラー送出を担当（フォールバック禁止） | **ここに限定** |
| `src/risklens/network_guard.py` | 計算中の `socket` / `urllib` / `http.client` を遮断するコンテキストマネージャ `block_network()` | なし |
| `scripts/run_comparison.py` | 16ケース比較＋`1.6.35` 非対称欠損診断を再実行する CLI | なし（アダプタ経由） |
| `tests/test_gs_quant_comparison.py` | 独立計算検証、GS Quant 比較、通信遮断、無認証検証、AST 隔離検査、非フォールバック検査（計32テスト） | なし（アダプタ経由） |

### 比較時に明示的に揃えた8つの計算仮定（`MetricSpec`）

1. **価格かリターンか（`input_kind`）**: `prices`（価格系列）と `returns`（事前計算済みリターン系列）の両方を検証。
2. **単純か対数か（`return_kind`）**: 単純リターン $R_t = P_t / P_{t-1} - 1$ と対数リターン $r_t = \ln(P_t / P_{t-1})$ の両方を検証。
3. **窓（`window`）**: ローリング窓長（`20`、`60`、全期間 `259` リターン）を明示。
4. **最小観測数（`min_periods`）**: フル窓（`20/20`, `60/60`, `259/259`）とランプアップ（`20/10`）の両方を明示的に一致させた。
5. **年率化（`annualization_factor`）**: 周波数自動推定に頼らず明示的に `252` を指定（$\times \sqrt{252}$）。
6. **標準偏差の分母・平均仮定（`ddof`, `assume_zero_mean`）**: 標本統計量（`ddof=1`, 分母 $N-1$, `assume_zero_mean=False`）およびゼロ平均 RMS / スワップ規約（`ddof=0`, 分母 $N$, `assume_zero_mean=True`）の両方を検証。
7. **欠損処理（`missing_policy`）**: 欠損禁止（`raise`）およびリターン計算前の共通非欠損日アライン（`drop_pair_before_returns`）を明示。さらに日米祝日ズレを模した非対称欠損で `gs-quant==1.6.35` 生呼び出しの乖離を別途診断。
8. **出力単位（`volatility_unit`）**: GS Quant の `volatility` はパーセント表記（20% = `20.0`）を返すため、`percent` と `decimal`（`0.20`）の両方を契約上明示して比較。`correlation` / `beta` は無次元比率（`ratio`）。

---

## 6. 再現手順（隔離環境・テスト・比較スクリプト）

```bash
# 1. リポジトリルートへ移動
cd /Users/saigoukei/Developer/risklens

# 2. 既存システム Python を汚さない隔離仮想環境を作成
/usr/bin/python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip

# 3. 固定版の gs-quant==1.6.35 と pytest を導入
# （Python 3.9 + pip 26 環境で aenum/_py2.py の compileall 例外を避けるため環境変数と --no-compile を付与）
PYTHONIOENCODING=utf-8 .venv/bin/python -m pip install --no-compile -r requirements-gs-quant.txt

# 4. 自動テストを実行（32件: 独立pandas検証・GS比較・通信遮断・無認証・隔離・非フォールバック）
.venv/bin/pytest -v

# 5. 比較マトリクス CLI を実行（16ケースの最大誤差表＋1.6.35非対称欠損診断を出力）
PYTHONPATH=src .venv/bin/python scripts/run_comparison.py
```

詳細な `gs-quant` 一次調査・差分分析・5分類・比較実測値は [docs/gs-quant-map.md](gs-quant-map.md) を参照。
