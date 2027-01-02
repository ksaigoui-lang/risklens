"""Historical comparisons on pre-aligned JPY simple returns in decimal units.

Use common price dates BEFORE deriving returns. Rows must represent identical
intervals for every asset and the benchmark. No data fetch or imputation.
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import pandas as pd

from risklens.metrics_pandas import compute_beta, compute_correlation
from risklens.risk_metrics import compute_historical_var_es
from risklens.specs import InputKind, MetricSpec


def _inputs(returns, weights, benchmark):
    idx = returns.index
    if (returns.empty or returns.columns.has_duplicates or idx.has_duplicates
            or not idx.is_monotonic_increasing or idx.hasnans or not idx.equals(benchmark.index)):
        raise ValueError("銘柄とベンチマークの観測日は同一の昇順・重複なしで指定してください")
    w = pd.Series(dict(weights), dtype=float)
    if (w.empty or not np.isfinite(w).all() or (w < 0).any()
            or not math.isclose(w.sum(), 1, abs_tol=1e-12, rel_tol=0)):
        raise ValueError("既存比率は非負、合計100%で指定してください")
    if not w.index.isin(returns.columns).all():
        raise ValueError("既存銘柄のリターンがありません")
    assets = returns.loc[:, w.index].astype(float)
    b = benchmark.astype(float)
    for frame in (assets, b):
        values = frame.to_numpy()
        if not np.isfinite(values).all() or (values < -1).any():
            raise ValueError("円建て単純リターンに欠損または不正値があります")
    return assets, w / w.sum(), b


def _last(metric):
    value = metric.values.iloc[-1]
    return float(value) if math.isfinite(value) else None


def simulate_addition(returns: pd.DataFrame, weights: Mapping[str, float],
                      benchmark: pd.Series, candidate: str, allocation: float, *,
                      base_value_jpy: float, confidence_level: float = .95) -> dict:
    """Reallocate proportionally from existing positions, with fixed JPY notional.

    returns includes a separate candidate column. Delta is after minus before.
    HHI includes every position. Undefined ratios are None, never zero-filled.
    """
    if candidate in weights or not candidate.strip():
        raise ValueError("新規銘柄を指定してください")
    if not 0 < allocation <= 1 or not math.isfinite(base_value_jpy) or base_value_jpy <= 0:
        raise ValueError("追加比率は0超1以下、評価額は正の有限値で指定してください")
    if candidate not in returns or returns.empty:
        return {"ok": False, "error": "missing_candidate", "reason": "候補銘柄のリターンがありません"}
    if returns.columns.has_duplicates:
        raise ValueError("銘柄列が重複しています")
    new = pd.to_numeric(returns[candidate], errors="coerce").astype(float)
    if not np.isfinite(new).all() or (new < -1).any():
        return {"ok": False, "error": "invalid_candidate", "reason": "候補銘柄に欠損または不正値があります"}
    if len(new) < 2:
        return {"ok": False, "error": "short_history", "reason": "比較には共通リターンが2件以上必要です"}
    assets, w, b = _inputs(returns, weights, benchmark)
    spec = MetricSpec(input_kind=InputKind.RETURNS, window=len(b), min_periods=len(b))
    warnings = []

    def summarize(r, mix):
        risk = compute_historical_var_es(-r * base_value_jpy, base_value_jpy=base_value_jpy,
                                        confidence_level=confidence_level)
        warnings.extend(risk.warnings)
        return dict(var_jpy=risk.var_jpy, es_jpy=risk.es_jpy,
                    beta=_last(compute_beta(r, b, spec)), hhi=float(mix @ mix),
                    benchmark_correlation=_last(compute_correlation(r, b, spec)),
                    candidate_correlation=_last(compute_correlation(r, new, spec)))

    original = assets @ w
    updated = w * (1-allocation)
    updated.loc[candidate] = allocation
    before = summarize(original, w)
    after = summarize(original*(1-allocation) + new*allocation, updated)
    delta = {k: None if before[k] is None or after[k] is None else after[k]-before[k]
             for k in before}
    if None in delta.values():
        warnings.append("分散ゼロ等で定義できないβ・相関とその差は未算出です。")
    text = (f"過去{len(b)}期間で候補を{allocation:.2%}とした場合、"
            f"{confidence_level:.2%} VaRの差は{delta['var_jpy']:+,.2f}円、"
            f"ESの差は{delta['es_jpy']:+,.2f}円でした。")
    return dict(ok=True, candidate=candidate, observations=len(b), confidence_level=confidence_level,
                base_value_jpy=base_value_jpy, weights_before=w.to_dict(), weights_after=updated.to_dict(),
                before=before, after=after, delta=delta, warnings=list(dict.fromkeys(warnings)),
                interpretation=text)


def benchmark_attribution(returns: pd.DataFrame, weights: Mapping[str, float],
                          benchmark: pd.Series) -> dict:
    """Attribute the difference of compounded returns for a constant-weight basket.

    Daily active contributions are w_i*(r_i-b). To link across dates, carry
    previous contributions at today's benchmark return and scale today's
    contributions by prior portfolio wealth. Summing gives P_t - B_t because
    P_t - B_t = (P_prev - B_prev)*(1+b_t) + P_prev*(p_t-b_t).
    """
    assets, w, b = _inputs(returns, weights, benchmark)
    portfolio = assets @ w
    daily = assets.sub(b, axis=0).mul(w, axis=1)
    linked = np.zeros(len(w))
    p_wealth = b_wealth = 1.
    rows = []
    for day, p, ref, parts in zip(b.index, portfolio, b, daily.to_numpy()):
        linked = linked*(1+ref) + p_wealth*parts
        p_wealth *= 1+p
        b_wealth *= 1+ref
        rows.append(dict(date=str(day), portfolio_return=p, benchmark_return=ref,
                         difference=p-ref, contributions=dict(zip(w.index, parts.tolist()))))
    diff = p_wealth-b_wealth
    if not math.isclose(math.fsum(linked), diff, abs_tol=1e-12, rel_tol=1e-10):
        raise ArithmeticError("累積差分と銘柄寄与合計が一致しません")
    return dict(portfolio_return=p_wealth-1, benchmark_return=b_wealth-1, difference=diff,
                contributions=dict(zip(w.index, linked.tolist())), daily=rows,
                interpretation=f"過去{len(b)}期間の累積リターンはベンチマーク比で{diff*100:+.3f}ポイントでした。")
