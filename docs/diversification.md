# 合成8銘柄の分散効果

2026-12-25を終点とする架空の250期間。乱数シード20261227、米・日を想定した2つの合成指数に固有変動を加えた。最後の60期間は共通変動を強めた。AからHまで順に加え、各期間で等ウェイトに戻した円建て単純リターンの標本標準偏差を√252倍した。

| 銘柄数 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 年率ボラ（%） | 30.39 | 24.21 | 22.86 | 22.08 | 21.38 | 21.32 | 21.40 | 21.05 |

残り2段階以上を観察でき、その先の最低ボラまでの低下幅が0.50ポイント未満になる最初の点を鈍化と定義した。4銘柄時点では1.04ポイント、5銘柄時点では0.33ポイントなので、今回の判定は5銘柄。7銘柄目では一時的に上昇した。逆順では6銘柄で鈍化した。閾値は表示用の仮定で、銘柄数の普遍的な境界ではない。

再計算はリポジトリ直下で実行する。

```sh
PYTHONPATH=src python -c 'from risklens.comparison_data import demo_levels, INDICES
from risklens.diversification import diversification
r = demo_levels().drop(columns=INDICES).pct_change().dropna()
print(diversification(r), diversification(r.iloc[:, ::-1]))'
```
