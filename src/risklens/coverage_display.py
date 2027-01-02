"""Display-only VaR diagnostics. No backtest or likelihood estimation here.

Pass a VarBacktestReport and the matching backtest_coverage() output to
backtest_display. Both must use the same panel, evaluation dates, window and
confidence. Never use the report's truncated, loss-ranked worst days as hits.
"""
from __future__ import annotations

from typing import Mapping

from risklens.backtest import VarBacktestReport


def _test(p, alpha):
    if p is None:
        return {"p_value": None, "decision": "検定不能"}
    if not 0 <= p <= 1:
        raise ValueError("invalid p-value")
    return {"p_value": float(p), "decision": "棄却" if p < alpha else "棄却できない"}


def coverage_display(result: Mapping | None, *, evaluation_days: int, exceedance_count: int,
                     confidence_level: float, alpha: float = .05) -> dict:
    """Format one existing coverage() result. Rates and p-values are fractions.

    The first hit cannot always be recovered from transition counts, so supply
    the full count from the corresponding backtest. Suppress both tests at zero.
    """
    n, hits = evaluation_days, exceedance_count
    if not 0 <= hits <= n or not 0 < confidence_level < 1 or not 0 < alpha < 1:
        raise ValueError("invalid evaluation counts or levels")
    p_uc = p_ind = None
    sparse = None
    if not hits:
        text = "検証期間に超過がなかったため、両検定とも検定不能です。" if n else "評価日がなく、両検定とも検定不能です。"
    elif n < 2:
        text = "評価日が1日だけのため、両検定とも検定不能です。"
    else:
        if result is None:
            raise ValueError("missing coverage result")
        a, b, c, d = result["transitions"]
        if (min(a, b, c, d) < 0 or a+b+c+d != n-1
                or hits-b-d not in (0, 1) or hits-c-d not in (0, 1)):
            raise ValueError("transition counts do not match backtest")
        sparse = bool(result["sparse"])
        p_uc = result["p_uc"]
        if p_uc < alpha:
            direction = "高く" if hits/n > 1-confidence_level else "低く"
            frequency = f"超過率は期待超過率より有意に{direction}"
        else:
            frequency = "超過率と期待超過率に有意差は認められず"
        if min(a+b, c+d, a+c, b+d) == 0:
            dependence = "遷移の種類が不足し、独立性は検定不能です。"
        else:
            p_ind = result["p_ind"]
            if p_ind >= alpha:
                dependence = "超過の独立性は棄却できません。"
            elif a*d > b*c:
                dependence = "超過が連続する傾向があり、独立性は棄却されました。"
            else:
                dependence = "超過が連続しにくい傾向があり、独立性は棄却されました。"
        text = frequency + "、" + dependence

    return {
        "evaluation_days": n, "exceedance_count": hits,
        "exceedance_rate": hits/n if n else None,
        "expected_exceedance_rate": 1-confidence_level,
        "confidence_level": confidence_level, "significance_level": alpha,
        "kupiec_pof": _test(p_uc, alpha),
        "christoffersen_independence": _test(p_ind, alpha),
        "interpretation": text,
        "warning": "遷移件数の少ない区分があり、p値は参考値です。" if sparse else None,
    }


def backtest_display(report: VarBacktestReport, results: Mapping | None = None,
                     *, alpha: float = .05) -> dict:
    """Format equal and EWMA results without exposing individual loss amounts."""
    out = {"is_available": report.is_available, "unavailable_reason": report.unavailable_reason,
           "eval_start_date": report.eval_start_date, "eval_end_date": report.eval_end_date,
           "estimation_window": report.estimation_window, "equal": None, "ewma": None}
    if report.is_available:
        for key, stats in (("equal", report.equal_stats), ("ewma", report.ewma_stats)):
            if stats is None:
                raise ValueError("missing model statistics")
            result = (results or {}).get(key)
            if result and stats.exceedance_count and result["p_uc"] != stats.kupiec_p_value:
                raise ValueError("coverage and backtest Kupiec results differ")
            out[key] = coverage_display(result, evaluation_days=stats.evaluation_days,
                                        exceedance_count=stats.exceedance_count,
                                        confidence_level=stats.confidence_level, alpha=alpha)
    return out
