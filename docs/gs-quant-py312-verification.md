# Python 3.12 環境における GS Quant 最新版（`2.5.1`）実機照合記録（`docs/gs-quant-py312-verification.md`）

## 1. 実施概要・実行環境

Stage 0 時点ではホスト環境の Python 3.9 制約により `gs-quant==1.6.35` のみ実機実行し、`2.5.1` はソース差分調査に留まっていた（[docs/gs-quant-map.md](file:///home/antigravity/ksaigoui-lang/risklens/docs/gs-quant-map.md) Section 4 / 5 参照）。本タスクでは **Python 3.12.16 隔離環境**を構築し、PyPI 最新リリース **`gs-quant==2.5.1`**（および最新の `pandas 3.1.2` / `numpy 2.5.5`）を用いたオフライン・無認証実機照合を完了した。

| 項目 | Python 3.9 互換基準環境（`.venv`） | Python 3.12 最新検証環境（外部隔離 venv） |
| --- | --- | --- |
| Python バージョン | `3.12.16`（`>=3.9` 互換構成） | `3.12.16`（`requires-python >= 3.10`） |
| **`gs-quant`** | **`1.6.35`**（`release-1.6.35`） | **`2.5.1`**（`release-2.5.1`, commit `e3d98c6`） |
| `numpy` | `2.3.5`（`<2.4.0` 制約） | **`2.5.5`** |
| `pandas` | `2.3.3` | **`3.1.2`** |
| `scipy` | `1.17.1` | **`1.18.1`** |
| `statsmodels` | `0.14.6` | **`0.15.0`** |
| `pydash` | `6.0.2`（`<7.0.0` 制約） | **`8.1.0`** |
| 通信遮断・無認証 | `block_network()` 有効・`GsSession` 未初期化 | `block_network()` 有効・`GsSession` 未初期化 |

### 再現手順

```bash
# Python 3.12 隔離環境の作成と gs-quant==2.5.1 の導入
uv venv /tmp/venv-gs251
uv pip install --python /tmp/venv-gs251/bin/python -r requirements-gs-quant-py312.txt

# 全テストスイートの実行（1.6.35 / 2.5.1 双方で 115 passed, 0 failed）
/tmp/venv-gs251/bin/pytest -v

# 24ケース比較マトリクス CLI の実行
PYTHONPATH=src /tmp/venv-gs251/bin/python scripts/run_comparison.py
```

---

## 2. 24ケース比較マトリクス実測結果（`1.6.35` vs `2.5.1`）

両バージョンとも **全 24/24 ケース PASS**（許容誤差 `1.0e-12`、インデックスおよび `NaN` マスク完全一致）。

| Case ID | 指標 | 条件要約 | 比較点数 | `1.6.35` 最大誤差 | `2.5.1` 最大誤差 | 合否 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `V1_vol_prices_simple_w20_pct` | `volatility` | prices/simple, w=20/20, ann=252, ddof=1 | 240 | `3.553e-15` | `3.553e-15` | PASS |
| `V2_vol_prices_log_w60_dec` | `volatility` | prices/log, w=60/60, ann=252, ddof=1 | 200 | `1.832e-15` | `2.165e-15` | PASS |
| `V3_vol_returns_simple_w20_dec` | `volatility` | returns/simple, w=20/20, ann=252, ddof=1 | 240 | `2.776e-17` | `2.776e-17` | PASS |
| `V4_vol_prices_log_zero_mean_w20` | `volatility` | prices/log, w=20/20, ann=252, ddof=0 (0m) | 240 | `7.851e-13` | `6.999e-13` | PASS |
| `V5_vol_ramp_w20_min10` | `volatility` | prices/simple, w=20/10, ann=252, ddof=1 | 250 | `3.553e-15` | `3.553e-15` | PASS |
| `V6_vol_missing_drop_w20` | `volatility` | prices/simple, w=20/20, sync_na drop | 235 | `3.553e-15` | `3.553e-15` | PASS |
| `C1_corr_prices_simple_w20` | `correlation` | prices/simple, w=20/20, ddof=1 | 240 | `0.000e+00` | `0.000e+00` | PASS |
| `C2_corr_prices_log_w60` | `correlation` | prices/log, w=60/60, ddof=1 | 200 | `8.771e-15` | `9.659e-15` | PASS |
| `C3_corr_returns_log_w20` | `correlation` | returns/log, w=20/20, ddof=1 | 240 | `0.000e+00` | `0.000e+00` | PASS |
| `C4_corr_prices_log_zero_mean_w20` | `correlation` | prices/log, w=20/20, ddof=0 (0m) | 240 | `2.709e-14` | `3.053e-14` | PASS |
| `C5_corr_asym_holidays_aligned_w20` | `correlation` | prices/simple, w=20/20, asym_na drop | 230 | `0.000e+00` | `0.000e+00` | PASS |
| `B1_beta_prices_simple_w20` | `beta` | prices/simple, w=20/20, ddof=1 | 240 | `0.000e+00` | `0.000e+00` | PASS |
| `B2_beta_prices_log_w60` | `beta` | prices/log, w=60/60, ddof=1 | 200 | `2.376e-14` | `2.642e-14` | PASS |
| `B3_beta_returns_simple_w20` | `beta` | returns/simple, w=20/20, ddof=1 | 240 | `0.000e+00` | `0.000e+00` | PASS |
| `B4_beta_ramp_w20_min10` | `beta` | prices/simple, w=20/10, ddof=1 | 250 | `0.000e+00` | `0.000e+00` | PASS |
| `B5_beta_asym_holidays_aligned_w20` | `beta` | prices/simple, w=20/20, asym_na drop | 230 | `0.000e+00` | `0.000e+00` | PASS |
| `EV1_exp_vol_prices_simple_d094_pct` | `exponential_volatility` | prices/simple, decay=0.94, min=2, ann=252 | 258 | `1.421e-14` | `1.776e-14` | PASS |
| `EV2_exp_vol_prices_simple_d075_pct` | `exponential_volatility` | prices/simple, decay=0.75, min=2, ann=252 | 258 | `1.066e-14` | `7.105e-15` | PASS |
| `EV3_exp_vol_prices_log_d094_dec` | `exponential_volatility` | prices/log, decay=0.94, min=10, ann=252 | 250 | `5.773e-15` | `5.773e-15` | PASS |
| `EV4_exp_vol_missing_drop_d090` | `exponential_volatility` | prices/simple, decay=0.90, sync_na drop | 253 | `7.105e-15` | `1.066e-14` | PASS |
| `R1_rols_1f_returns_w20_int` | `rolling_ols` | returns/simple, w=20, K=1, intercept=True | 240 | `2.665e-15` | `2.220e-15` | PASS |
| `R2_rols_3f_jpy_port_w60_int` | `rolling_ols` | returns/simple, w=60, K=3, intercept=True | 200 | `8.546e-15` | `8.545e-15` | PASS |
| `R3_rols_2f_returns_w20_noint` | `rolling_ols` | returns/simple, w=20, K=2, intercept=False | 240 | `5.329e-15` | `6.106e-15` | PASS |
| `R4_rols_2f_asym_holidays_prices_w30` | `rolling_ols` | prices/simple, w=30, K=2, asym_na drop | 225 | `9.548e-15` | `8.882e-15` | PASS |

---

## 3. 実機実行で確認された `1.6.35` → `2.5.1` の挙動変化（修正済み vs 未修正）

### 3.1 `2.5.1` で上流修正された項目（実機確認済み）

1. **日米非対称祝日下の生 `beta()` 呼び出し**:
   - `1.6.35` 生呼び出し誤差: **`0.775243`** $\rightarrow$ `2.5.1` 生呼び出し誤差: **`0.000000`**（`_paired_returns` による事前共通日 inner join 化が RiskLens の事前アライン仕様と一致）。
2. **`correlation(..., assume_zero_mean=True)` の先頭 off-by-one `NaN`**:
   - `1.6.35` 生呼び出し: `index[20]` が `NaN` $\rightarrow$ `2.5.1` 生呼び出し: `index[20]` から有効値を出力（二重ランプ解消）。
3. **ローリング `max_drawdown` の窓外ピーク参照バグ**:
   - 価格 `[100, 120, 80, 90, 95]`, `w=3` の最終窓 `[80, 90, 95]` に対し、`1.6.35` は窓外ピーク `120` を参照して `-0.333333` を返したが、`2.5.1`（`_max_drawdown_in_window`）は **`0.000000`** を返し、RiskLens 自作 `compute_rolling_max_drawdown` と全点 `<= 1e-12` で一致した。
4. **定数ベンチマーク（非ゼロ定数リターン `+0.1%`）に対する `beta()`**:
   - `2.5.1` の `_is_constant_in_window` により浮動小数点丸め誤差除算が抑止され、全窓 `NaN` として RiskLens 自作 `compute_beta` と一致した。

### 3.2 `2.5.1` でも**未修正のまま残存**している罠（実機確認済み）

1. **`RollingLinearRegression` の定数説明変数による切片列サイレント脱落・列番号ずれ**:
   - `2.5.1`（`statsmodels 0.15.0`）でも `sm.add_constant(df)` が `has_constant='skip'` で呼ばれるため、定数系列 $0.01$ を含めると `coefficient(0)` が真の切片 `0.005` ではなく **`0.5`** を返し、`coefficient(2)` が `KeyError` になる現象がそのまま再現した。
2. **`exponential_volatility` の3つの罠**:
   - `beta=0.0` で全点 `NaN`（docstring との不整合）、中間 `NaN` での古いボラティリティ横引き出力、および平均観測間隔 `[2.1, 6.0)` 日での `MqValueError` クラッシュはいずれも `2.5.1` でそのまま再現した。
3. **`beta` の先頭3点強制 `NaN` 化（`result.iloc[:3] = np.nan`）および `prices=True` 時の単純リターン固定**:
   - `2.5.1` でも仕様として維持されている。

以上の結果から、**本番計算エンジンを純 `pandas` / `numpy` の自作実装（`metrics_pandas.py` / `risk_metrics.py`）に置き、`gs-quant` は隔離アダプタ経由のオフライン検算専用とするアーキテクチャが、`2.5.1` 移行後も引き続き最適である**ことが実証された。
