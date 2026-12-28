# GS Quant 仕様蒸留メモ（`docs/gs-quant-distill.md`）

## 1. 出典・ライセンス・設計方針

- **参照プロジェクト**: Goldman Sachs `gs-quant`（<https://github.com/goldmansachs/gs-quant>）
- **ライセンス**: **Apache License 2.0**（リポジトリ直下 `LICENSE`、`NOTICE` / `NOTICE.txt`: `Copyright 2018 Goldman Sachs`, `Copyright 2018-2019 Goldman Sachs`, `This product contains code copyright Scott Weinstein, licensed under Apache 2.0 license`）
- **直接精読したバージョン**:
  - `gs-quant==1.6.35`（タグ `release-1.6.35`, コミット `2e92405f5ea404d374b6e38f0881ac37a391a913`）
  - `gs-quant==2.5.1`（タグ `release-2.5.1`, コミット `e3d98c600811fa4a77016919aebe3ea964c2e61c`）
- **本プロジェクトの実装方針**:
  - `gs-quant` のソースコードは一切丸写しせず、数学的定義・入出力契約・境界条件・既知の罠のみを蒸留して、純 `numpy` / `pandas` による独立自作実装（`src/risklens/metrics_pandas.py`）を構築する。
  - `gs-quant` 本体は専用隔離アダプタ（`src/risklens/gs_quant_adapter.py`）のみに閉じ込め、通信遮断（`block_network()`）・無認証（`GsSession` 未初期化）下の照合検算エンジンとしてのみ使用する。

---

## 2. 対象5計算のソース仕様蒸留

### 2.1 `volatility`（`gs_quant/timeseries/econometrics.py:563-690`）

- **シグネチャ**: `volatility(x, w=Window(None, 0), returns_type=Returns.SIMPLE, annualization_factor=None, assume_zero_mean=False)`
- **内部処理**:
  1. `returns_type is not None` の場合、`returns(x, type=returns_type)`（`analysis.lag(x, 1, LagMode.TRUNCATE)` すなわち `x.shift(1)` を用いた1期リターン。先頭要素は `NaN`）へ変換。`None` の場合は `x` をそのままリターン系列として扱う。
  2. 内部窓を `Window(w.w, 0)`（`min_periods=0`）に固定し、
     - `assume_zero_mean=False`: `statistics.std(ret, Window(w.w, 0))` $\rightarrow$ 標本標準偏差（分母 $N-1$, `ddof=1`）
       $$\sigma_{\text{daily}, t} = \sqrt{\frac{1}{N - 1} \sum_{i=t-w+1}^{t} (R_i - \bar{R}_t)^2}$$
     - `assume_zero_mean=True`: `statistics.mean(ret, Window(w.w, 0), MeanType.QUADRATIC)` $\rightarrow$ ゼロ平均 RMS（分母 $N$, `ddof=0`、バリアンススワップ規約）
       $$\sigma_{\text{daily}, t} = \sqrt{\frac{1}{N} \sum_{i=t-w+1}^{t} R_i^2}$$
  3. 年率化: `annualization_factor` 明示時は $\times \sqrt{F}$、省略時は `_get_annualization_factor(vol)` でインデックス平均日数差から推定（日次 `< 2.1` 日 $\rightarrow 252$）。
  4. 単位・ランプ: `.mul(100)` でパーセント表記（20% $\rightarrow$ `20.0`）に変換後、`apply_ramp(..., w)` で先頭 `w.r` 要素をスライス除去（`x[w.r:]`）。
- **`1.6.35` と `2.5.1` の差分**: ロジック変更なし。

---

### 2.2 `correlation`（`gs_quant/timeseries/econometrics.py:766-882`［`1.6.35`］ / `860-954`［`2.5.1`］）

- **シグネチャ**: `correlation(x, y, w=Window(None, 0), type_=SeriesType.PRICES, returns_type=Returns.SIMPLE, assume_zero_mean=False)`
- **数式**:
  - `assume_zero_mean=False`: 窓内標本ピアソン相関（平均控除あり、`ddof=1` 相当）
    $$\rho_t = \frac{\sum_{i=t-w+1}^{t} (R_i - \bar{R}_t)(S_i - \bar{S}_t)}{\sqrt{\sum_{i=t-w+1}^{t} (R_i - \bar{R}_t)^2 \sum_{i=t-w+1}^{t} (S_i - \bar{S}_t)^2}}$$
  - `assume_zero_mean=True`: ゼロ平均コサイン相関（コリレーションスワップ規約）
    $$\rho_t^{(0)} = \frac{\sum_{i=t-w+1}^{t} R_i S_i}{\sqrt{\sum_{i=t-w+1}^{t} R_i^2 \sum_{i=t-w+1}^{t} S_i^2}}$$
- **出力単位**: 無次元比率 `[-1, 1]`（定数窓は `NaN`）。

---

### 2.3 `beta`（`gs_quant/timeseries/econometrics.py:961-1051`［`1.6.35`］ / `1033-1101`［`2.5.1`］）

- **シグネチャ**: `beta(x, b, w=Window(None, 0), prices=True)`
- **数式**:
  $$\beta_t = \frac{\mathrm{Cov}(R_x, R_b)_t}{\mathrm{Var}(R_b)_t}$$
  （いずれも `ddof=1` の標本共分散・標本分散。`prices=True` 時は単純リターン固定）。
- **固有仕様**: 小標本での極端値抑制のため、ランプ適用前に先頭3点（`result[0:3] = np.nan` / `result.iloc[:3] = np.nan`）を無条件で `NaN` 化する。

---

### 2.4 `RollingLinearRegression`（`gs_quant/timeseries/statistics.py:1173-1257`［`1.6.35`］ / `1244-1328`［`2.5.1`］）

- **シグネチャ**: `RollingLinearRegression(X, y, w, fit_intercept=True)`
  - `X`: 単一 `pd.Series` または `list[pd.Series]`（$K$ 個の説明変数。価格からリターンへの自動変換は行わず、渡された観測値をそのまま回帰する）
  - `y`: 被説明変数 `pd.Series`
  - `w`: ローリング窓長（整数）。推定パラメータ数 $p = K + \mathbb{I}(\text{fit\_intercept})$ に対し **$w > p$** が必須（残差自由度 $w - p \ge 1$）。
- **前処理**: `X` と `y` から `NaN` / `±inf` を除去したうえで共通インデックスへ inner align する。
- **推定と各メソッドの数式**:
  各窓 $W_t = \{t - w + 1, \dots, t\}$ の計画行列 $A_t \in \mathbb{R}^{w \times p}$（`fit_intercept=True` 時は先頭列が定数 $1$、列番号 `0..K`；`False` 時は列番号 `1..K`）と目的ベクトル $\mathbf{y}_t \in \mathbb{R}^w$ に対し最小二乗解 $\hat{\boldsymbol{\theta}}_t = \arg\min_{\boldsymbol{\theta}} \|\mathbf{y}_t - A_t \boldsymbol{\theta}\|_2^2$ を求める。
  - `coefficient(i)`: `i=0` が切片（`fit_intercept=True` 時のみ）、`i=1..K` が第 $i$ 説明変数の回帰係数系列。
  - `fitted_values()`: 各窓の**末尾時点 $t$** における当てはめ値 $\hat{y}_t = \mathbf{a}_t^\top \hat{\boldsymbol{\theta}}_t$。
  - `standard_deviation_of_errors()`: 残差標準誤差
    $$\hat{\sigma}_{\varepsilon, t} = \sqrt{\frac{\mathrm{RSS}_t}{w - p}}, \quad \mathrm{RSS}_t = \|\mathbf{y}_t - A_t \hat{\boldsymbol{\theta}}_t\|_2^2$$
  - `r_squared()`:
    - `fit_intercept=True`（中心化 $R^2$）: $R_t^2 = 1 - \dfrac{\mathrm{RSS}_t}{\sum_{s \in W_t} (y_s - \bar{y}_{W_t})^2}$
    - `fit_intercept=False`（非中心化 $R^2$、`statsmodels.RollingOLS` 準拠）: $R_t^2 = 1 - \dfrac{\mathrm{RSS}_t}{\sum_{s \in W_t} y_s^2}$
- **インデックス仕様**: `econometrics` 系関数と異なり `apply_ramp` を呼ばないため、整列後インデックスの先頭 `w - 1` 点は `NaN` のまま残る。
- **RiskLens 自作実装**: `statsmodels` を使わず、`numpy.linalg.lstsq`（SVD 最小二乗）＋明示定数列付加＋ランク落ち（$\mathrm{rank}(A_t) < p$）検知で独立実装（`compute_rolling_linear_regression`）。

---

### 2.5 `exponential_volatility`（`gs_quant/timeseries/technicals.py:345-375`、`statistics.py:584-625`）

- **シグネチャ**: `exponential_volatility(x, beta=0.75)`
- **内部処理**: `annualize(exponential_std(returns(x), beta)).mul(100)`、ここで `exponential_std(r, beta)` は `r.ewm(alpha=1 - beta, adjust=False).std()`。
- **数式（再帰 EWMA 不偏標本分散）**:
  有効リターン系列 $r_0, r_1, \dots, r_{T-1}$ と減衰率 $\lambda \in (0, 1)$（GS Quant 引数名 `beta`、平滑化係数 $\alpha = 1 - \lambda$）に対し、時点 $t \ge 1$ における `adjust=False` の正規化重みは
  $$w_{t, 0} = \lambda^t, \qquad w_{t, k} = (1 - \lambda)\lambda^{t - k} \quad (1 \le k \le t), \qquad \sum_{k=0}^{t} w_{t, k} \equiv 1$$
  重み付き平均 $\mu_t = \sum_{k=0}^t w_{t,k} r_k = \lambda \mu_{t-1} + (1 - \lambda) r_t$、不偏補正係数（有効サンプルサイズ補正）は
  $$\mathrm{DF}_t = \frac{\left(\sum_{k=0}^t w_{t,k}\right)^2}{\left(\sum_{k=0}^t w_{t,k}\right)^2 - \sum_{k=0}^t w_{t,k}^2} = \frac{1}{1 - W_t^{(2)}}, \qquad W_t^{(2)} = \lambda^2 W_{t-1}^{(2)} + (1 - \lambda)^2 \quad (W_0^{(2)} = 1)$$
  年率化ボラティリティ（`%`）は $\sigma_{\text{EWMA}, t} = \sqrt{\mathrm{DF}_t \sum_{k=0}^t w_{t,k}(r_k - \mu_t)^2} \times \sqrt{F} \times 100$。
- **RiskLens 自作実装**: GS Quant の docstring 式 $[{\mathrm{EWMA}}(r^2) - {\mathrm{EWMA}}(r)^2] \cdot \mathrm{DF}_t$ は低ボラティリティ系列で桁落ち（負の分散）を起こし得るため、RiskLens では $\delta_t = r_t - \mu_{t-1}$ を用いた **Welford 型再帰更新式**
  $$S_t = \lambda S_{t-1} + \lambda(1 - \lambda)\delta_t^2 \quad (S_0 = 0), \qquad \hat{\sigma}_{\text{daily}, t} = \sqrt{\frac{S_t}{1 - W_t^{(2)}}}$$
  で純 `numpy` 実装した（`compute_exponential_volatility`）。

---

## 3. 蒸留で特定した仕様の罠・再現条件・回避策

### 罠1：日米休日ズレ（非対称欠損）による `beta` の重大誤差（`1.6.35` で最大誤差 `0.775243`）

- **再現条件**:
  - 日本株価格系列 `x`（日本の祝日のみ `NaN`）と米国株／グローバルベンチマーク価格系列 `b`（米国の祝日のみ `NaN`）を、`gs-quant==1.6.35` の `beta(x, b, w=20, prices=True)` にそのまま渡す。
- **原因（ソース根拠: `econometrics.py:1015-1016, 1045-1046`）**:
  1. 共通営業日へ揃える前に `x` と `b` で**別々に `returns()`** を計算するため、片方の市場が1日休場するだけで休場日当日と翌営業日の **2日分のリターンが `NaN` 化**し、連休明けの2日分累積変動が消失する。
  2. さらに分子 `ret_series.rolling(w, 0).cov(ret_benchmark)` は**両系列とも非欠損の日集合 $S_x \cap S_b$** で共分散を計算する一方、分母 `ret_benchmark.rolling(w, 0).var()` は**ベンチマーク単独で非欠損の日集合 $S_b$**（日本の祝日とその翌日を含む）で分散を計算する。分子と分母で母集団も自由度（$N_{xb}-1$ vs $N_b-1$）も食い違うため、最小二乗傾きとして数学的に破綻する。
  3. 合成日米祝日データ（260営業日中、日本単独祝日5日・米国単独祝日5日）での実測最大絶対誤差は **`0.775243`**。
- **上流 `2.5.1` での状況**: `_paired_returns` 導入により共通非欠損日へ inner join してからリターン計算する方式へ修正済み。
- **RiskLens の回避策**:
  - `metrics_pandas`・`jpy_returns`・`gs_quant_adapter` の全層で、**リターン計算前に全対象価格系列（米国株保有時は USD/JPY も含む）を共通非欠損日へ厳密アライン**（`MissingPolicy.DROP_PAIR_BEFORE_RETURNS`、0埋め・前値埋め禁止）してからリターンを算出する。これにより `1.6.35` でも誤差 `0.000e+00` で完全一致する。

---

### 罠2：`correlation(..., assume_zero_mean=True)` の二重ランプによる off-by-one 先頭 `NaN`

- **再現条件**:
  - `gs-quant==1.6.35` で `type_=SeriesType.PRICES`（既定）、`assume_zero_mean=True`、かつ整数窓 `w=20`（または `w.r > 0` の `Window`）を指定して `correlation(x, y, w=20, assume_zero_mean=True)` を呼ぶ。
- **原因（ソース根拠: `econometrics.py:849-864, 881`）**:
  1. `normalize_window(x, 20)` により `Window(w=20, r=20)` が生成される。
  2. 価格からリターンを計算後、`dropna()` で先頭1行（`index[0]`）が落ち、長さ $L-1$（`index[1..L-1]`）の `clean_ret` になる。
  3. `assume_zero_mean=True` 分岐内で `mean(clean_ret1 * clean_ret2, w)` および `volatility(clean_ret, w, ...)` に **`r=20` を持ったままの `w` を渡す**ため、内側で1回目の `apply_ramp`（`clean_ret[20:]` $\rightarrow$ `index[21:]`）が走り、**20個目のリターンが揃う最初の有効点 `index[20]` が切り落とされる**（さらに不要な `_get_annualization_factor` まで呼ばれる）。
  4. その後 `interpolate(corr, x, Interpolate.NAN)` で `x.index` に戻すと `index[20]` が `NaN` となり、外側の2回目の `apply_ramp(..., w)`（`[20:]`）の結果、**先頭要素 `index[20]` が off-by-one で `NaN` になる**（中間欠損が $k$ 日あれば先頭最大 $k$ 点が余分に `NaN` 化する）。
- **上流 `2.5.1` での状況**: `_rolling(ret_x * ret_y, w).sum() / sqrt(...)` の直接式に置換され解消。
- **RiskLens の回避策**:
  - 自作実装（`metrics_pandas.compute_correlation`）では二次モーメント比を直接計算して単一スライスのみ適用。
  - `gs_quant_adapter.compute_correlation` では内側へ `Window(spec.window, 0)`（`r=0`）を渡し、外側で `.iloc[ramp:]` を1回だけ適用することで、`1.6.35`・`2.5.1` の双方で完全一致を実現（`test_trap_zero_mean_correlation_off_by_one_nan_and_workaround` で検証済み）。

---

### 罠3：`RollingLinearRegression` の定数説明変数による切片サイレント脱落・係数インデックスずれ（`1.6.35`・`2.5.1` 共通未修正）

- **再現条件**:
  - `fit_intercept=True` で、説明変数リスト `X` の中に全期間定数の系列（例: 固定金利・現金リターン $x_1 \equiv 0.01$）が含まれる状態で `RollingLinearRegression([x_1, x_2], y, w=6, fit_intercept=True)` を実行する。
- **原因（ソース根拠: `statistics.py:1207-1208`［`1.6.35`］ / `1278-1279`［`2.5.1`］）**:
  - `df = sm.add_constant(df)` は `statsmodels` の既定引数 `has_constant='skip'` で動作する。`df` 内に定数列が1つでもあると **`1.0` の切片列を追加せずスキップ**し、直後の `df.columns = range(len(df.columns))` が `x_1` を列 `0`（切片扱い）、`x_2` を列 `1` に振り直してしまう。
  - 実測例: 真の式 $y = 0.005 + 1.2 x_2$（$x_1 \equiv 0.01$）に対し、`coefficient(0)` が真の切片 `0.005` ではなく **`0.5`**（$= 0.005 / 0.01$）を返し、`coefficient(1)` が第2変数の傾き **`1.2`** を返し、`coefficient(2)` は **`KeyError: 2`** でクラッシュする。
- **付随する仕様差**:
  - `fit_intercept=False` 時は列番号が `1..K` になり、$R^2$ が**非中心化 $R^2 = 1 - \mathrm{RSS} / \sum y^2$** に切り替わる。
  - `econometrics` 系と異なり先頭 `w - 1` 個の `NaN` がスライス除去されない。
- **RiskLens の回避策**:
  - 自作実装（`compute_rolling_linear_regression`）では `statsmodels` を一切使わず、`fit_intercept=True` 時は常に明示的な `np.ones((w, 1))` 列を先頭結合した計画行列を `np.linalg.lstsq`（SVD）で解き、ランク落ち（$\mathrm{rank} < p$）の窓は係数をずらさず明示的に `NaN` とする。
  - `gs_quant_adapter` 側でも定数説明変数＋`fit_intercept=True` を事前検知して `GsQuantUnsupportedSpecError` を送出し、誤ったインデックスずれ結果の混入を防止（`test_trap_rolling_regression_constant_predictor_intercept_drop` で検証済み）。

---

### 罠4：`exponential_volatility` / `exponential_std` の5重の暗黙仕様と破綻条件（`1.6.35`・`2.5.1` 共通）

- **再現条件と原因（ソース根拠: `technicals.py:345-375`, `statistics.py:584-625`, `econometrics.py:489-515`）**:
  1. **`beta=0.0` の docstring 不整合**: `exponential_std` の docstring は `0 (inclusive) and 1 (exclusive)` と記載しているが、`beta=0.0`（$\alpha=1.0$）では最新1点のみに重み $1$ が乗り有効サンプルサイズ $1$（不偏補正の分母 $1 - \sum w^2 = 0$）となるため、**全期間すべて `NaN`** を返す。
  2. **中間 `NaN` での古いボラティリティ横引き＋二重減衰**: 価格系列の途中1日（$t_0$）が祝日等で `NaN` になると、`returns(x)` で $t_0, t_0+1$ の2日分が `NaN` になり、さらに `ewm(..., adjust=False).std()`（`ignore_na=False` 既定）が**欠損日にも直前のボラティリティ数値を非 `NaN` として横引き出力**したうえ、欠損スロットごとに過去重みを $\beta$ 倍ずつ余分に減衰させる。
  3. **祝日除外後の平均間隔デッドゾーンによるクラッシュ**: `annualization_factor` 引数を持たず `annualize()` を強制呼び出しするため、欠損除去や週3日データ等で隣接観測日の平均暦日差が `[2.1, 6.0)` 日に入ると `_get_annualization_factor` が **`MqValueError: Cannot infer annualization factor`** で失敗する。
  4. **価格・単純リターン固定**: `returns_type` 引数がなく常に `returns(x)`（単純リターン）を実行するため、リターン系列を誤って渡すと $r_t / r_{t-1} - 1$ を計算してゼロ除算・異常値を出す。
  5. **引数名 `beta` と既定値 `0.75`**: 市場ベータではなく減衰率 $\lambda$ を表し、既定値 `0.75`（半減期 $\approx 2.41$ 営業日）は RiskMetrics 標準 $\lambda = 0.94$（半減期 $\approx 11.2$ 営業日）より極端に短期反応型である。
- **RiskLens の回避策**:
  - `ExponentialVolatilitySpec` で `decay`（厳密に $0 < \text{decay} < 1$、既定 `0.94`）、`input_kind`（`PRICES` / `RETURNS`）、`return_kind`（`SIMPLE` / `LOG`）、`annualization_factor`（既定 `252`）、`missing_policy`、`volatility_unit` をすべて明示契約化し、Welford 型再帰更新で自作実装（`test_trap_exponential_volatility_zero_beta_interior_nan_and_sparse_calendar` で検証済み）。

---

### 罠5：定数系列・分散ゼロ時の浮動小数点丸め誤差除算と二次形式桁落ち

- **再現条件**:
  - `1.6.35` の `beta` でベンチマークが定数リターン（例: 全日 $+0.1\%$）のとき、`rolling.var()` が完全な `0.0` ではなく丸め誤差（$\sim 10^{-32}$）を残すと、`0/0` にならず巨大な偽ベータ値が出力される（`2.5.1` では `_is_constant_in_window` で修正）。
  - 同様に多資産共分散行列 $\Sigma$ の二次形式 $\mathbf{w}^\top \Sigma \mathbf{w}$ でも、完全相殺ポートフォリオ（真の分散 `0`、合成リターン直接分散 $\approx 6.6 \times 10^{-33}$）に対して OpenBLAS（Linux x86_64）上で $\mathbf{w}^\top \Sigma \mathbf{w} \approx 6.78 \times 10^{-21}$（対角分散 $\approx 1.48 \times 10^{-4}$ の約 `0.25 ULP`）の桁落ち残差が生じ、寄与率 $w_i(\Sigma \mathbf{w})_i / (\mathbf{w}^\top \Sigma \mathbf{w})$ が丸め誤差同士の割り算になる。
- **RiskLens の回避策**:
  - ローリング `beta` / `correlation` / `exponential_volatility` では窓内 `max == min` の定数判定マスクを明示適用。
  - `risk_metrics.compute_risk_contribution` でも合成リターン直接分散および最大個別資産分散に対する相対機械イプシロン閾値 `max(1e-24, 1e-14 * max(diag(Σ)))` を併用し、BLAS 実装差（macOS Accelerate / Linux OpenBLAS）に依存せず分散ゼロを確実に「未定義」と判定する。

---

## 4. 自作実装と GS Quant のオフライン照合結果（Task 1 完了時点）

- **検算例（閉形式・手計算一致）**:
  - `compute_exponential_volatility`: 3期リターン `[0.01, -0.02, 0.04]`, `decay=0.80`, 年率 `252` に対し、第1有効点が厳密閉形式 $9\sqrt{14}\% = 33.67491648096547\%$、第2有効点が $\sqrt{0.00032256 / 0.5248} \times \sqrt{252} \times 100\%$ と `1e-12` 以内で一致。
  - `compute_rolling_linear_regression`:
    1. 無雑音3ファクター式 $y = 0.0005 + 0.65 x_1 + 0.35 x_2 + 0.50 x_3$ で切片・3傾き・$R^2=1.0$・残差標準誤差 `0.0` を `1e-13` 以内で完全復元。
    2. 1ファクター回帰の傾き `coefficient(1)` が `compute_beta` と、決定係数 `r_squared` が `compute_correlation**2` と全窓で `1e-12` 以内で一致。
- **GS Quant オフライン比較マトリクス（`scripts/run_comparison.py`、通信遮断・無認証）**:
  - 全 **24/24 ケース PASS**（許容誤差 `1.0e-12`、インデックス・`NaN` マスク完全一致）
  - `exponential_volatility`（4ケース）最大絶対誤差: **`1.421e-14`**
  - `RollingLinearRegression`（4ケース、全係数・$R^2$・当てはめ値・残差標準誤差）最大絶対誤差: **`9.548e-15`**
  - 全体最大絶対誤差: **`7.851e-13`**
