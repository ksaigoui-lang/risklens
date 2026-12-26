# GS Quant 一次調査・機能分類・検証マップ（`docs/gs-quant-map.md`）

## 1. 一次資料・バージョン固定・ライセンス

| 項目 | 記録内容 |
| --- | --- |
| 一次資料リポジトリ | `https://github.com/goldmansachs/gs-quant` |
| 調査基準日 | 2026-12-26 |
| **固定した導入版（採用候補）** | **`gs-quant==1.6.35`** |
| 対応 Git タグ | `release-1.6.35` |
| 対応コミット | `2e92405f5ea404d374b6e38f0881ac37a391a913`（`2026-06-03 08:31:16 +0000`, `Chore: Make release 1.6.35`） |
| 導入版の選定理由 | ホスト環境（macOS arm64）で利用可能な Python は `3.9.6` のみ。`gs-quant>=2.0.0`（2026-06-04 以降）は `requires-python = ">=3.10"` を要求するため、既存環境を壊さず隔離 `.venv` に導入できる最新安定リリース `1.6.35`（`requires-python = ">=3.9"`）を選定・固定した。 |
| PyPI 最新リリース（参考） | `2.5.1`（タグ `release-2.5.1`, コミット `e3d98c600811fa4a77016919aebe3ea964c2e61c`, `2026-12-09 13:44:47 +0000`, `requires-python = ">=3.10"`） |
| 現行 `master`（参考） | コミット `3c41af62822a5aea08e9ccb6c6fa04306d3ee165`（`2026-12-16 11:50:17 +0000`, `Remove Internal Paths and PyPI Host from GitLab CI`） |
| ライセンス | **Apache License 2.0**（`Apache-2.0`, ルート `LICENSE` および `pyproject.toml` で確認） |
| 権利表記（`NOTICE` / `NOTICE.txt`） | `gs-quant / Copyright 2018 Goldman Sachs`、`Copyright 2018-2019 Goldman Sachs`、`This product contains code copyright Scott Weinstein, licensed under Apache 2.0 license` |

---

## 2. 参照した一次ソースファイル（README のみに依存しない確認）

`goldmansachs/gs-quant` のソースツリー（`release-1.6.35`、`release-2.5.1`、`origin/master`）を取得し、以下を直接確認した。

| リポジトリ内パス | 主な確認内容 |
| --- | --- |
| `pyproject.toml`, `setup.py` | `requires-python`、宣言依存パッケージ、任意依存（`turbo`, `mcp` 等）、Apache-2.0 メタデータ |
| `LICENSE`, `NOTICE`, `NOTICE.txt` | Apache License 2.0 本文と著作権・第三者表記 |
| `gs_quant/__init__.py` | import 時の副作用（`get_environment_summary`, `nest_asyncio`, `tracing` のみでネットワーク通信なし） |
| `gs_quant/session.py` | `GsSession` 認証機構・未初期化時 `MqUninitialisedError` 送出 |
| `gs_quant/timeseries/__init__.py` | サブモジュール一括 re-export 構成 |
| `gs_quant/timeseries/econometrics.py` | `volatility`, `vol_swap_volatility`, `correlation`, `corr_swap_correlation`, `beta`, `max_drawdown`, `returns`, `prices`, `index`, `annualize`, `excess_returns`, `sharpe_ratio` の全実装と `master` との差分 |
| `gs_quant/timeseries/statistics.py` | `std`, `exponential_std`, `var`, `cov`, `mean` (`MeanType.QUADRATIC`), `zscores`, `winsorize`, `percentile`, `percentiles`, `LinearRegression`, `RollingLinearRegression` と `master` の `linear_trend` 追加 |
| `gs_quant/timeseries/helper.py` | `Window`, `normalize_window`, `apply_ramp`, `rolling_offset`, `plot_function`, `plot_session_function`, `plot_measure` |
| `gs_quant/timeseries/analysis.py` | `lag`, `diff`, `smooth_spikes`, `smooth_outliers`, `repeat`, `count`, `consecutive` |
| `gs_quant/timeseries/datetime.py` | `align`, `interpolate`, `align_calendar`（`@requires_session` 確認） |
| `gs_quant/timeseries/algebra.py` | 四則・フィルタ・`weighted_sum`・`geometrically_aggregate` と `master` の `filter_dates` 修正 |
| `gs_quant/timeseries/technicals.py` | `moving_average`, `exponential_moving_average`, `exponential_volatility`, `bollinger_bands`, `macd`, `seasonally_adjusted` |
| `gs_quant/timeseries/backtesting.py` | ローカル関数 `backtest_basket` / `basket_series` と、Marquee API 依存クラス `Basket` の境界 |
| `gs_quant/timeseries/tca.py` | `covariance` が `Dataset(Dataset.GS.QES_INTRADAY_COVARIANCE)` を呼ぶ API 依存であることを確認 |
| `gs_quant/timeseries/measures_portfolios.py`, `measures_risk_models.py` | `@plot_measure` / `@plot_measure_entity` と `GsPortfolioApi` / `FactorRiskModel` 呼び出し（認証必須）および指標体系の設計確認 |
| `gs_quant/markets/report.py`, `scenario.py`, `factor_analytics.py`, `portfolio_manager.py`, `position_set.py`, `factor.py`, `hedge.py`, `optimizer.py` | Marquee API 依存（`GsReportApi`, `GsFactorScenarioApi`, `GsRiskApi`, `GsPortfolioApi`, `GsAssetApi`, `GsHedgeApi`, `GsSession`）およびレポート・シナリオ構造の設計確認 |
| `gs_quant/models/risk_model.py`, `gs_quant/risk/scenarios.py`, `gs_quant/backtests/generic_engine.py` | `GsRiskModelApi` / `PricingContext` 依存とショック定義データモデルの設計確認 |
| `gs_quant/analytics/processors/statistics_processors.py` | `BaseProcessor` / `DataCoordinateOrProcessor` ラッパー構成の確認 |
| `gs_quant/test/timeseries/test_econometrics.py` | GS 自身のユニットテストにおける `volatility`, `correlation`, `beta`, `max_drawdown`, `sharpe_ratio` の期待仕様 |
| `origin/master:gs_quant/timeseries/event_study.py` | `master` 新規追加のイベントスタディ構成確認 |

---

## 3. 依存パッケージ（宣言依存と隔離環境実測値）

`release-1.6.35` の `pyproject.toml` に宣言された直接依存（全23パッケージ + Python 3.9 未満向け条件付き1件）と、隔離 `.venv` に実際に導入されたバージョンを示す。

| パッケージ | `release-1.6.35` 宣言 | `origin/master` 宣言 | `.venv` 実導入版（Python 3.9.6） |
| --- | --- | --- | --- |
| `aenum` | `aenum` | `aenum` | `3.1.18` |
| `backoff` | `backoff` | `backoff` | `2.2.1` |
| `backports.zoneinfo` | `python_version < '3.9'` | 削除 | 未導入（3.9のため不要） |
| `cachetools` | `cachetools` | `cachetools` | `6.2.6` |
| `certifi` | `certifi` | `certifi` | `2026.11.20` |
| `dataclasses_json` | `dataclasses_json` | `dataclasses_json>=0.6.5` | `0.6.7` |
| `deprecation` | `deprecation` | `deprecation` | `2.1.0` |
| `httpx` | `httpx>=0.28.1` | `httpx>=0.28.1` | `0.28.1` |
| `inflection` | `inflection` | `inflection` | `0.5.1` |
| `lmfit` | `lmfit` | `lmfit` | `1.3.4` |
| `more_itertools` | `more_itertools` | `more_itertools` | `10.8.0` |
| `msgpack` | `msgpack` | `msgpack` | `1.1.2` |
| `nest-asyncio` | `nest-asyncio` | `nest-asyncio` | `1.6.0` |
| `numpy` | `numpy>1.17.0,<2.4.0` | `numpy>1.17.0` | `2.0.2` |
| `opentelemetry-api` | `opentelemetry-api` | `opentelemetry-api` | `1.41.1` |
| `opentelemetry-sdk` | `opentelemetry-sdk` | `opentelemetry-sdk` | `1.41.1` |
| `pandas` | `pandas>=1.4` | `pandas>=1.4` | `2.3.3` |
| `pydash` | `pydash<7.0.0` | `pydash>=7.0.4` | `6.0.2` |
| `python-dateutil` | `python-dateutil>=2.7.0` | `python-dateutil>=2.7.0` | `3.0.0` |
| `pyyaml` | 未宣言 | `pyyaml`（追加） | — |
| `requests` | `requests` | `requests` | `2.32.5` |
| `scipy` | `scipy>=1.2.0` | `scipy>=1.2.0` | `1.13.1` |
| `statsmodels` | `statsmodels>=0.13.0` | `statsmodels>=0.14.5` | `0.14.6` |
| `tqdm` | `tqdm` | `tqdm` | `4.70.1` |
| `websockets` | `websockets` | `websockets` | `15.0.1` |

### 導入・実行時の環境注意点（実測確認済み）

1. **Python 3.9 + pip 26 + `aenum/_py2.py` のバイトコンパイル問題**:
   - `aenum==3.1.18` に同梱される Python 2 用ファイル `aenum/_py2.py` の構文エラーを Python 3.9 の `compileall.py` が処理する際、stdout エンコーディングが `None` だと `TypeError` でインストールが中断する。
   - 回避策: `PYTHONIOENCODING=utf-8 .venv/bin/python -m pip install --no-compile -r requirements-gs-quant.txt` で正常導入を確認済み。
2. **macOS CommandLineTools LibreSSL 警告**:
   - `urllib3` import 時に `NotOpenSSLWarning`（LibreSSL 2.8.3）が出るが、オフライン計算には影響しない。
3. **依存の重さ**:
   - `gs-quant` はローカル時系列関数のみ使う場合でも `httpx`, `requests`, `websockets`, `opentelemetry-*`, `lmfit`, `statsmodels`, `scipy` 等を一括要求するため、本番本体とは隔離し専用アダプタ（`src/risklens/gs_quant_adapter.py`）に閉じ込める設計が妥当。

---

## 4. 導入版（`release-1.6.35`）と現行 `master`（および `release-2.5.1`）の差分

### `release-2.5.1` vs `origin/master`
- 差分は `.gitlab-ci.yml` の1ファイルのみ（3行追加・12行削除、GS 社内パス・社内 PyPI ホストの削除）。計算コードおよび依存関係に差はない。

### `release-1.6.35` vs `origin/master`（全体527ファイル変更、`gs_quant/timeseries` 配下35ファイル変更）

日次リスク分析に直結する主要差分は以下の通り。

| 対象 | `release-1.6.35` の挙動 | `origin/master`（`2.5.1` 相当）での変更 | 本プロジェクトへの影響・対策 |
| --- | --- | --- | --- |
| `pyproject.toml` | `requires-python = ">=3.9"`, `numpy<2.4.0`, `pydash<7.0.0`, `turbo` extra あり | `requires-python = ">=3.10"`, Python 3.14 分類子追加, `pyyaml` 追加, `turbo` 削除, `mcp` extra 追加 | Python 3.9 環境では `1.6.35` 固定が必須。Python 3.10+ へ移行すれば `2.5.1+` へ更新可能 |
| `econometrics.volatility` | `returns()` → `std(..., Window(w, 0))` または `mean(..., QUADRATIC)` → 年率化 → `* 100` → `apply_ramp` | **変更なし** | `1.6.35` と `master` で完全に同一実装 |
| `econometrics.beta` | `x` と `b` で**別々に `returns()`** を計算し、`ret_series.rolling(w, 0).cov(ret_benchmark) / ret_benchmark.rolling(w, 0).var()` を実行。定数ベンチマーク未ガード、`result[0:3] = np.nan` | `_paired_returns(x, b, prices)` で**先に共通非欠損日へ inner join してからリターン計算**。`_is_constant_in_window` で定数ベンチマークを `NaN` 化、`_blank_ramp`、`result.iloc[:3] = np.nan` | **重大**: 日米祝日ズレ等の非対称欠損で `1.6.35` をそのまま呼ぶと共分散と分散の母集団がズレる（今回の合成実験で最大誤差 **`0.775243`** を確認）。アダプタ側で事前共通日アラインを強制することで解消（誤差 `0.000e+00`） |
| `econometrics.correlation` | 個別に `returns()` 後 `dropna()`。`assume_zero_mean=True` 経路で内側の `mean(..., w)` / `volatility(..., w)` と外側の `apply_ramp(..., w)` が**二重ランプ**になり `type_=PRICES` かつ `w.r > 0` で先頭1点が余分に `NaN` 化、かつ `_get_annualization_factor` を不要に呼び出す | `_paired_returns` で事前共通日アライン。`assume_zero_mean=True` は `_rolling(ret_x * ret_y, w).sum() / sqrt(...)` の直接式へ置換し `_get_annualization_factor` 依存・二重ランプを解消。定数窓を `NaN` 化、`_TrailingOffsetWindow` 導入 | アダプタ側で事前共通日アラインを実施し、`assume_zero_mean=True` 時は `Window(w, 0)` を渡して外側で1回だけランプ適用することで `1.6.35` でも厳密一致（最大誤差 `2.953e-14`）を確認 |
| `econometrics.max_drawdown` | `rolling_max = x.rolling(w, 0).max(); (x / rolling_max - 1).rolling(w, 0).min()`（窓内ボトムに対し窓外ピークを参照し得るバグあり） | `_max_drawdown_in_window` 導入により、ピーク・ボトム双方を窓内に限定する修正を実施 | **`1.6.35` の `max_drawdown` は直接利用不可**（設計参照とし独自実装する） |
| `econometrics.returns` / `index` | `obs` は整数または相対日付文字列。`index` は先頭値基準のみ | `'ytd'` / `'qtd'` lookback（`lookback_start`）追加、`index(..., date=...)` 追加 | 本検証の1日リターンには影響なし |
| `statistics.py` | `mode` が scipy 返り値の配列化で不整合あり、`linear_trend` なし | `stats.mode(y).mode[0]` 修正、`linear_trend` 追加 | `std`/`var`/`cov`/`mean`（今回利用範囲）にはロジック変更なし |
| 新規モジュール（`master`） | 存在せず | `event_study.py`（`_event_study/*`）、`etf_classification.py`、`measures_bonds.py`、`measures_etf.py` を追加 | 主に Marquee / イベント・ETF・債券向け拡張（本ツールの基礎計算には不要） |

---

## 5. 利用候補の5分類

README ではなくソースコードおよび実実行結果に基づき、全候補を「直接利用／設計参照／独自実装／認証が必要／未確認」に分類した。

| 分類 | 対象（モジュール・関数／クラス） | 根拠（参照ソース・実測結果） | 本ツールでの位置づけ・制約 |
| --- | --- | --- | --- |
| **直接利用** | `gs_quant.timeseries.econometrics.volatility` | `econometrics.py:563-690`（`master` と実装差なし）。オフライン・無認証・通信遮断で 8条件（価格/リターン、単純/対数、窓20/60/259、ランプ20/10、ddof=1/ゼロ平均、percent/decimal、欠損除去）すべて最大誤差 `<= 8.065e-13` を実測確認。 | **条件付き直接利用（検証・参照エンジン）**: `annualization_factor=252` を明示指定し、出力単位 `%` を契約上明示、専用アダプタ経由で呼び出す。 |
| **直接利用** | `gs_quant.timeseries.econometrics.correlation` | `econometrics.py:766-882`。オフライン・無認証・通信遮断で 7条件＋非対称欠損アラインすべて最大誤差 `<= 2.953e-14` を実測確認。 | **条件付き直接利用**: `1.6.35` では事前共通日アライン必須、`assume_zero_mean=True` 時は二重ランプ回避（`Window(w, 0)` + 単一スライス）が必要。 |
| **直接利用** | `gs_quant.timeseries.econometrics.beta` | `econometrics.py:961-1051`。オフライン・無認証・通信遮断で 6条件＋非対称欠損アラインすべて最大誤差 `<= 2.442e-14` を実測確認。 | **条件付き直接利用**: `1.6.35` では (a) 事前共通日アライン必須、(b) 対数リターン時は `returns(..., LOGARITHMIC)` + `prices=False`、(c) `min_periods >= 4`（先頭3点強制 `NaN` のため）、(d) `ddof=1` のみ。 |
| **直接利用** | `gs_quant.timeseries.econometrics.returns` | `econometrics.py:272-348`。純ローカル計算（`lag` + 算術/対数差分）。`volatility` / `beta`（対数）の内部および比較テストでオフライン動作確認済み。 | アダプタ内部の補助関数として利用可能。 |
| **設計参照** | `gs_quant.timeseries.econometrics.max_drawdown`（特に `master` の `_max_drawdown_in_window`） | `econometrics.py:1054-1093` および `master` 差分。`1.6.35` には窓外ピーク参照バグがあるため直接利用せず、`master` の「窓内ピーク・ボトム完結」定義を設計参照とする。 | 独自実装のローリング最大ドローダウン仕様の参照元。 |
| **設計参照** | `gs_quant.timeseries.helper.Window(w, r)` | `helper.py:139-220`。窓長 `w` とランプアップ `r` を分離する概念は有用だが、内部で `rolling(w, 0)`（`min_periods=0`）を固定する点に注意が必要。 | `MetricSpec(window, min_periods)` 設計の参照元。内部欠損時の最小観測数チェックは独自仕様で厳格化。 |
| **設計参照** | `gs_quant.markets.report.FactorRiskReport` / `PerformanceReport`, `gs_quant.timeseries.measures_portfolios.py` | `report.py:42-90, 419, 948`、`measures_portfolios.py:35-1150`。実行自体は Marquee API 必須だが、Risk / Attribution・Percent / Notional・Portfolio / Positions・Proportion of Risk・Tracking Error・Downside Risk・Realized VaR の出力切り口は「何が原因か」の説明設計に有用。 | 将来の円建てリスク分解・寄与度レポート構造の設計参照（コード自体は実行しない）。 |
| **設計参照** | `gs_quant.markets.scenario.FactorShock` / `FactorShockParameters` / `HistoricalSimulationParameters`, `gs_quant.risk.scenarios.MarketDataShockBasedScenario` | `scenario.py:35-200`, `risk/scenarios.py:32-65`。ファクターショック指定とヒストリカルシナリオ表現のデータモデルが整理されている（評価実行は Marquee 側）。 | 将来の「円高ショック・米株急落時に円でいくら失うか」シナリオ定義の設計参照。 |
| **設計参照** | `gs_quant.timeseries.backtesting.backtest_basket` / `basket_series` | `backtesting.py:57-181`。日次・週次・月次リバランスと取引コストを扱う純ローカル実装だが、単一通貨前提で為替・税制・日本株単元や現物保有額ベースの評価には非対応。 | 合成リバランス比較やベンチマーク構築時の設計参照。 |
| **独自実装** | 円建て損失推定・要因分解・仮定感度分析（コア業務ロジック） | `gs-quant` のオフライン機能には、日米株の円換算リターン分解（$r_{\mathrm{JPY}} = (1 + r_{\mathrm{USD}})(1 + r_{\mathrm{FX}}) - 1 = r_{\mathrm{USD}} + r_{\mathrm{FX}} + r_{\mathrm{USD}} r_{\mathrm{FX}}$）、円建て Historical / Parametric VaR・CVaR（Expected Shortfall）、銘柄別・通貨別・ファクター別限界リスク寄与（MCR / Component Risk）、日米営業日カレンダーズレのポリシー切替、仮定変更による感度比較表は含まれない。 | **本ツールの中核として純 pandas / numpy で独自実装**（`src/risklens/metrics_pandas.py` を出発点として拡張）。 |
| **認証が必要** | `gs_quant.timeseries.econometrics.sharpe_ratio`, `excess_returns_`（`Currency`/`Asset` 指定時） | `econometrics.py:80-108, 190-269`（`@plot_session_function`, `GsDataApi.get_market_data`）。オフライン無認証テストで `sharpe_ratio(..., RiskFreeRateCurrency.USD)` が `MqUninitialisedError` で失敗することを実測確認。 | 本ツールでは利用しない（無リスク金利を明示数値で渡す独自計算またはローカル計算のみ扱う）。※ `excess_returns(prices, float)` と `get_ratio_pure` はローカル経路を持つが本検証では未採用。 |
| **認証が必要** | `gs_quant.timeseries.datetime.align_calendar` | `datetime.py:770-792`（`@requires_session`, `GsCalendar.get`）。 | 利用しない。日米祝日カレンダーはローカル定義で扱う。 |
| **認証が必要** | `gs_quant.timeseries.measures*.py` 全般、`tca.covariance`, `backtesting.Basket` | `@plot_measure` / `@plot_measure_entity` + `GsDataApi` / `GsAssetApi` / `GsPortfolioApi` / `Dataset.get_data` を呼ぶ。 | 今回は GS API 接続を行わないため利用対象外。 |
| **認証が必要** | `gs_quant.session.GsSession`, `gs_quant.markets.*`（`PortfolioManager`, `Factor`, `FactorAnalytics`, `Hedge`, `Optimizer`, `PositionSet.resolve`, `Report` 実行部）, `gs_quant.models.risk_model.*`, `gs_quant.backtests.generic_engine.GenericBacktestEngine` | `GsSession`, `GsPortfolioApi`, `GsFactorRiskModelApi`, `GsRiskApi`, `GsHedgeApi`, `GsReportApi`, `PricingContext` による Marquee サーバ通信が必須。 | 今回は GS API 接続を行わないため利用対象外（データモデルのみ設計参照）。 |
| **未確認** | `gs_quant.timeseries.statistics` の他ローカル関数（`LinearRegression`, `RollingLinearRegression`, `exponential_std`, `zscores`, `winsorize`, `percentile`, `percentiles`）および `technicals.exponential_volatility` | ソースコード上は `statsmodels` / `scipy` / `pandas` のローカル計算に見えるが、**本フェーズでは独立計算との比較テストを実行していない**。 | 未実行のため合格扱いしない。次フェーズのオフライン比較検証候補（特に `RollingLinearRegression` / `exponential_volatility`）。 |
| **未確認** | `gs_quant.timeseries.technicals` の季節調整系（`seasonally_adjusted`, `trend`）、`statistics.SIRModel` / `SEIRModel`、`analytics.processors.*` のオフライン単体利用 | ソース確認は一部のみ、オフライン実行テスト未実施。本ツールの主目的との優先度が低い。 | 当面採用しない。 |
| **未確認** | `gs-quant==2.5.1` および `origin/master` の実機実行検証、`quant-extensions`（`turbo`）有無による数値差 | ホスト環境に Python 3.10+ が存在しないため `2.5.1` / `master` の実機実行は未実施（ソース差分比較のみ実施）。`quant-extensions` も未導入。 | Python 3.10+ 環境を用意できた段階で同一テストスイートを再実行して確認する。 |

---

## 6. 隔離設計とフォールバック禁止

- **単一モジュール隔離**: `src/risklens/gs_quant_adapter.py` のみが `gs_quant` を lazy import する。`tests/test_gs_quant_comparison.py::test_gs_quant_imports_confined_to_adapter_module` の AST 走査により、`src/`・`scripts/`・`tests/` 全体で他に `gs_quant` import が存在しないことを機械検証している。
- **黙ってフォールバックしない保証**:
  - `gs_quant` 未導入・import 失敗 → `GsQuantUnavailableError` を送出
  - `gs-quant==1.6.35` が忠実に表現できない仮定（例: `assume_zero_mean=False` かつ `ddof=0`、`beta` で `min_periods < 4`） → `GsQuantUnsupportedSpecError` を送出
  - `gs_quant` 実行時例外 → `GsQuantExecutionError` を送出
  - 独立 pandas 実装（`src/risklens/metrics_pandas.py`）へ自動的に切り替える処理は一切持たず、テスト3件（import失敗・実行時失敗・未対応Spec）で非フォールバックを検証済み。
- **通信遮断・無認証検証**: `src/risklens/network_guard.py` の `block_network()` で `socket.socket.connect` / `connect_ex` / `create_connection` / `getaddrinfo` / `urllib.request.urlopen` / `http.client.HTTP(S)Connection.connect` を全遮断し、`GsSession.current_is_set == False` の状態で計算を実行・検証している。

---

## 7. オフライン比較検証の実測結果（2026-12-26 実行）

- 実行コマンド 1: `.venv/bin/pytest -v` → **32 passed, 0 failed**（1.76s）
- 実行コマンド 2: `PYTHONPATH=src .venv/bin/python scripts/run_comparison.py` → **16/16 PASS**、全体最大絶対誤差 **`8.065e-13`**（許容誤差 `1.0e-12`、インデックス一致・`NaN` マスク完全一致を確認）

| Case | Metric | Input | Return | Window/Min | Ann | ddof / Mean | Missing Policy | Unit | 比較点数 | 最大絶対誤差 | 合否 |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- | ---: | ---: | --- |
| `V1_vol_prices_simple_w20_pct` | volatility | prices | simple | 20/20 | 252 | 1 / mean | raise | percent | 240 | `3.553e-15` | PASS |
| `V2_vol_prices_log_w60_dec` | volatility | prices | log | 60/60 | 252 | 1 / mean | raise | decimal | 200 | `2.165e-15` | PASS |
| `V3_vol_returns_simple_w20_dec` | volatility | returns | simple | 20/20 | 252 | 1 / mean | raise | decimal | 240 | `2.776e-17` | PASS |
| `V4_vol_prices_log_zero_mean_w20` | volatility | prices | log | 20/20 | 252 | 0 / 0m | raise | percent | 240 | `8.065e-13` | PASS |
| `V5_vol_ramp_w20_min10` | volatility | prices | simple | 20/10 | 252 | 1 / mean | raise | percent | 250 | `3.553e-15` | PASS |
| `V6_vol_missing_drop_w20` | volatility | prices | simple | 20/20 | 252 | 1 / mean | drop_pair_before_returns | percent | 235 | `3.553e-15` | PASS |
| `C1_corr_prices_simple_w20` | correlation | prices | simple | 20/20 | 252 | 1 / mean | raise | ratio | 240 | `0.000e+00` | PASS |
| `C2_corr_prices_log_w60` | correlation | prices | log | 60/60 | 252 | 1 / mean | raise | ratio | 200 | `9.215e-15` | PASS |
| `C3_corr_returns_log_w20` | correlation | returns | log | 20/20 | 252 | 1 / mean | raise | ratio | 240 | `0.000e+00` | PASS |
| `C4_corr_prices_log_zero_mean_w20` | correlation | prices | log | 20/20 | 252 | 0 / 0m | raise | ratio | 240 | `2.953e-14` | PASS |
| `C5_corr_asym_holidays_aligned_w20` | correlation | prices | simple | 20/20 | 252 | 1 / mean | drop_pair_before_returns | ratio | 230 | `0.000e+00` | PASS |
| `B1_beta_prices_simple_w20` | beta | prices | simple | 20/20 | 252 | 1 / mean | raise | ratio | 240 | `0.000e+00` | PASS |
| `B2_beta_prices_log_w60` | beta | prices | log | 60/60 | 252 | 1 / mean | raise | ratio | 200 | `2.442e-14` | PASS |
| `B3_beta_returns_simple_w20` | beta | returns | simple | 20/20 | 252 | 1 / mean | raise | ratio | 240 | `0.000e+00` | PASS |
| `B4_beta_ramp_w20_min10` | beta | prices | simple | 20/10 | 252 | 1 / mean | raise | ratio | 250 | `0.000e+00` | PASS |
| `B5_beta_asym_holidays_aligned_w20` | beta | prices | simple | 20/20 | 252 | 1 / mean | drop_pair_before_returns | ratio | 230 | `0.000e+00` | PASS |

- **指標別の最大絶対誤差サマリ**:
  - `volatility`: `8.065e-13`（`V4`, 対数リターン + ゼロ平均 RMS + `%` 単位。`log(P_t) - log(P_{t-1})` と `log(P_t / P_{t-1})` の丸め差 × $\sqrt{252} \times 100$ 由来）
  - `correlation`: `2.953e-14`（`C4`, 対数リターン + ゼロ平均）
  - `beta`: `2.442e-14`（`B2`, 対数リターン。単純リターン系はすべて `0.000e+00`）
- **診断結果（`1.6.35` の注意点実証）**:
  - 日米祝日ズレを模した非対称欠損データに対し、`gs-quant==1.6.35` の `beta()` を事前アラインなしで直接呼んだ場合、共通日アライン済み pandas 計算との最大絶対誤差は **`0.775243`** に達した。
  - `gs_quant_adapter.py` による事前共通日アライン（`drop_pair_before_returns`）を適用すると最大絶対誤差は **`0.000e+00`** へ収束した。

---

## 8. 次に採用する関数と理由

目標「日米株の保有者が『円でいくら失いうるか、何が原因か、どの仮定で結果が変わるか』を説明できる日次分析ツール」に対し、次フェーズで採用すべき優先順序は以下の通り。

1. **最優先で採用（検証済み・アダプタ経由でクロスチェック利用／本番は独立 pandas を主系）**:
   - `volatility`、`correlation`、`beta`（`src/risklens/metrics_pandas.py` を本番主系とし、`src/risklens/gs_quant_adapter.py` をオフライン検算エンジンとして継続利用）
   - **理由**: 既に32テスト・16条件で最大誤差 `<= 8.065e-13` を実証済み。特に `volatility` は `1.6.35` と `master` で差分がなく安定している。一方、日米祝日欠損・`min_periods` 厳格制御・軽量依存（`gs-quant` の23依存を本番必須にしない）を考えると、本番主系は独立 pandas 実装を置き、GS Quant は専用アダプタで検算する構成が最も安全で説明可能性が高い。
2. **次に追加検証して採用判断する GS Quant 候補（オフライン比較テスト対象）**:
   - `gs_quant.timeseries.statistics.RollingLinearRegression` / `LinearRegression`（および `gs_quant.timeseries.technicals.exponential_volatility`）
   - **理由**: 「何が原因か」を説明するには単一ベンチマークに対する `beta` だけでなく、円建てポートフォリオリターンを「日本株指数・米国株指数・USD/JPY為替」へ多変量回帰して寄与度と $R^2$ を示すことが有効。また「どの仮定で結果が変わるか」を示すには等重みローリング `volatility` と EWMA（`exponential_volatility`）の差が直感的な比較軸になる。両者ともソース上はローカル計算だが未検証のため、次フェーズで同じ通信遮断・独立実装比較テストを通してから採用判断する。
3. **次に独自実装すべきコア関数（`gs-quant` にはオフライン相当機能がない領域）**:
   - 円換算リターン・株価/為替寄与分解（$r_{\mathrm{JPY}} = r_{\mathrm{local}} + r_{\mathrm{FX}} + r_{\mathrm{local}} r_{\mathrm{FX}}$）
   - 円建て損失額指標（1日/10日 Historical & Parametric VaR、Expected Shortfall / CVaR、窓内完結型 Max Drawdown）
   - 銘柄・通貨・ファクター別の限界リスク寄与度（MCR / Component Volatility）と仮定感度比較（単純 vs 対数、窓20/60/252日、等重み vs EWMA、欠損処理）
   - **理由**: ユーザー価値の核心である「円でいくら失いうるか」「何が原因か（株か為替か個別銘柄か）」「どの仮定で結果が変わるか」に直接答える機能であり、GS Marquee 認証なしで完結させるために独自実装が不可欠。
