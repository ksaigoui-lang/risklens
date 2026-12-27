# 1銘柄上限のある仮想配分

[期間感応度](allocation-sensitivity.md)と同じ合成系列の末尾250日、円建て算術平均と標本共分散、無リスク金利0%、空売りなし、合計100%で比較。計算用APIで上限を指定する。画面は個別上限なしの比較を表示する。

```python
from risklens.capped import capped_allocations
from risklens.optimization_app import sample

plans = capped_allocations(sample(250)[0].returns_df, cap=0.30)
for name, w in plans.items():
    print(name, (100*w).round(2))
```

| 手法 | 米A | 米B | 日A | 日B |
|---|---:|---:|---:|---:|
| 最小分散 | 30% | 10% | 30% | 30% |
| 最大シャープ | 30% | 10% | 30% | 30% |
| 制約付きリスク予算 | 24.18% | 15.82% | 30% | 30% |

4銘柄で上限30%なら他3銘柄の合計は最大90%となり、各銘柄に最低10%が必要。25%未満の上限は実行不能。リスク予算案は正の変数 x で ½ xᵀΣx − Σ log(xᵢ) を xᵢ ≤ 上限 × Σxⱼ の下で最小化し、合計1に正規化する。上限が効くと寄与率は均等にならない。全実行可能配分の平均が非正の場合、シャープ最大化は頂点を比較し、候補10万超で明示エラーとする。
