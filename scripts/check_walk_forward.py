"""Print per-fold results only. No prices persisted."""
from risklens.optimization_app import sample
from risklens.walk_forward import market_returns, walk_forward


def table(label, returns):
    if len(returns) < 490:
        raise ValueError("490 aligned observations required")
    r = returns.tail(490)
    print(f"\n## {label}（{r.index[0].date()}〜{r.index[-1].date()}）\n")
    print("| 評価開始 | 評価終了 | 配分 | 年率ボラ % | シャープ | 最大DD % | 超過数 |")
    print("|---|---|---|---:|---:|---:|---:|")
    for row in walk_forward(r).itertuples():
        print(f"| {row.start.date()} | {row.end.date()} | {row.plan} | {row.vol:.2%} | "
              f"{row.sharpe:.3f} | {row.dd:.2%} | {row.breaches} |")


if __name__ == "__main__":
    table("合成", sample(500)[0].returns_df)
    table("実価格", market_returns("2019-01-01", "2026-12-26"))
