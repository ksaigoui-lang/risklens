"""Out-of-sample Historical VaR/ES backtesting engine for shock/crash coverage analysis.

Design rules:
- Zero `gs_quant` imports, zero `scipy` dependency (uses exact `math.erfc` chi-square(1) identity),
  and zero network calls.
- Strictly out-of-sample (zero look-ahead bias): day t's VaR/ES forecast uses ONLY the trailing
  `estimation_window` observations `{t - estimation_window, ..., t - 1}` prior to day t.
- Quantifies both overall statistical coverage (empirical coverage rate, exceedance count vs
  expected, Kupiec 1995 POF likelihood-ratio test) and acute shock-day coverage (what fraction
  of actual crash-day losses was covered by pre-crash Equal-Weight vs EWMA VaR, plus local-equity
  vs FX loss attribution on each shock day).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from risklens.jpy_returns import AlignedJpyReturnPanel
from risklens.risk_metrics import compute_historical_var_es, make_ewma_weights
from risklens.shock import AssetClass, HoldingInput


@dataclass(frozen=True)
class ShockDayBacktestRow:
    """Out-of-sample VaR coverage breakdown on an acute historical loss day."""

    rank: int
    date: str
    actual_loss_jpy: float                 # positive = loss (JPY)
    actual_return_jpy: float               # negative on loss days (decimal)
    local_equity_pnl_jpy: float            # signed PnL contribution (JPY)
    fx_and_cross_pnl_jpy: float            # signed FX + cross-term PnL contribution (JPY)
    prior_var_jpy: float                   # Equal-Weight VaR estimated strictly up to t-1
    prior_es_jpy: float                    # Equal-Weight ES estimated strictly up to t-1
    prior_ewma_var_jpy: float              # EWMA(lambda) VaR estimated strictly up to t-1
    is_exceedance: bool                    # actual_loss_jpy > prior_var_jpy
    is_ewma_exceedance: bool               # actual_loss_jpy > prior_ewma_var_jpy
    uncovered_excess_loss_jpy: float       # max(0, actual_loss_jpy - prior_var_jpy)
    var_coverage_ratio: Optional[float]    # min(1.0, max(0.0, prior_var / actual_loss)) when loss > 0
    loss_to_var_multiple: Optional[float]  # actual_loss / prior_var when prior_var > 0


@dataclass(frozen=True)
class ModelBacktestStats:
    """Aggregate out-of-sample VaR backtest statistics for a single weighting scheme."""

    model_id: str                          # "equal" or "ewma"
    model_label: str
    confidence_level: float
    estimation_window: int
    evaluation_days: int
    expected_exceedances: float
    expected_coverage_rate: float
    exceedance_count: int
    empirical_exceedance_rate: float
    empirical_coverage_rate: float
    max_uncovered_excess_jpy: float
    mean_uncovered_excess_on_breach_jpy: float
    kupiec_lr_uc: float
    kupiec_p_value: float
    kupiec_reject_5pct: bool               # True if p_value < 0.05 (chi2_1 critical = 3.8415)


@dataclass(frozen=True)
class VarBacktestReport:
    """Complete out-of-sample VaR backtesting report across historical observations."""

    is_available: bool
    unavailable_reason: Optional[str]
    confidence_level: float
    estimation_window: int
    ewma_lambda: float
    total_observations: int
    evaluation_days: int
    eval_start_date: Optional[str]
    eval_end_date: Optional[str]
    equal_stats: Optional[ModelBacktestStats]
    ewma_stats: Optional[ModelBacktestStats]
    worst_shock_days: tuple[ShockDayBacktestRow, ...]
    exceedance_days: tuple[ShockDayBacktestRow, ...]
    warnings: tuple[str, ...]


def compute_kupiec_pof_test(
    evaluation_days: int,
    exceedance_count: int,
    confidence_level: float = 0.95,
) -> tuple[float, float]:
    """Compute Kupiec (1995) Proportion of Failures (POF) LR_uc statistic and chi2(1) p-value.

    Uses the exact identity P(Chi2(1) >= x) = erfc(sqrt(x / 2)) via Python stdlib `math.erfc`.
    """
    if evaluation_days <= 0:
        raise ValueError(f"evaluation_days must be positive, got {evaluation_days}")
    if exceedance_count < 0 or exceedance_count > evaluation_days:
        raise ValueError(
            f"exceedance_count ({exceedance_count}) must be in [0, {evaluation_days}]"
        )
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(f"confidence_level must satisfy 0 < alpha < 1, got {confidence_level}")

    t = float(evaluation_days)
    x = float(exceedance_count)
    p = 1.0 - float(confidence_level)
    p_hat = x / t

    # Log-likelihood under H0: (T - x)*ln(1 - p) + x*ln(p)
    ll_null = (t - x) * math.log(1.0 - p) + (x * math.log(p) if x > 0.0 else 0.0)

    # Log-likelihood under H1: (T - x)*ln(1 - p_hat) + x*ln(p_hat) with 0*ln(0) == 0
    term1 = (t - x) * math.log(1.0 - p_hat) if x < t else 0.0
    term2 = x * math.log(p_hat) if x > 0.0 else 0.0
    ll_alt = term1 + term2

    lr_uc = max(0.0, -2.0 * (ll_null - ll_alt))
    p_value = float(math.erfc(math.sqrt(lr_uc / 2.0)))
    return lr_uc, p_value


def run_historical_var_backtest(
    panel: AlignedJpyReturnPanel,
    holdings: Sequence[HoldingInput],
    *,
    estimation_window: int = 60,
    confidence_level: float = 0.95,
    ewma_lambda: float = 0.94,
    top_shock_count: int = 5,
) -> VarBacktestReport:
    """Run rolling out-of-sample VaR backtest comparing pre-day-t VaR against day-t actual loss."""
    if estimation_window < 5:
        raise ValueError(f"estimation_window must be >= 5, got {estimation_window}")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(f"confidence_level must satisfy 0 < alpha < 1, got {confidence_level}")
    if not (0.0 < ewma_lambda < 1.0):
        raise ValueError(f"ewma_lambda must satisfy 0 < lambda < 1, got {ewma_lambda}")
    if top_shock_count <= 0:
        raise ValueError("top_shock_count must be positive")

    n_total = panel.n_observations
    if n_total <= estimation_window:
        reason = (
            f"共通リターン観測数（{n_total} 日）が推定窓（{estimation_window} 日）以下のため、"
            f"事前予測（アウトオブサンプル）バックテストを実行できません（{estimation_window + 1} 日以上必要）。"
        )
        return VarBacktestReport(
            is_available=False,
            unavailable_reason=reason,
            confidence_level=confidence_level,
            estimation_window=estimation_window,
            ewma_lambda=ewma_lambda,
            total_observations=n_total,
            evaluation_days=0,
            eval_start_date=None,
            eval_end_date=None,
            equal_stats=None,
            ewma_stats=None,
            worst_shock_days=(),
            exceedance_days=(),
            warnings=(reason,),
        )

    losses = panel.portfolio_loss_jpy.to_numpy(dtype="float64")
    port_rets = panel.portfolio_returns.to_numpy(dtype="float64")
    dates = panel.portfolio_loss_jpy.index
    base_jpy = panel.total_base_value_jpy

    # Precompute daily local-equity vs (FX + cross-term) JPY PnL vectors for shock-day attribution
    symbols = list(panel.returns_df.columns)
    local_mat = panel.local_returns_df.to_numpy(dtype="float64")
    cross_mat = panel.cross_term_df.to_numpy(dtype="float64")
    fx_vec = (
        panel.fx_returns.to_numpy(dtype="float64")
        if panel.fx_returns is not None
        else np.zeros(n_total, dtype="float64")
    )

    daily_local_pnl = np.zeros(n_total, dtype="float64")
    daily_fx_cross_pnl = np.zeros(n_total, dtype="float64")
    for col_idx, (sym, h) in enumerate(zip(symbols, holdings)):
        v_i = panel.base_values_jpy[sym]
        if h.asset_class == AssetClass.US_EQUITY and not panel.fx_hedged:
            daily_local_pnl += v_i * local_mat[:, col_idx]
            daily_fx_cross_pnl += v_i * (fx_vec + cross_mat[:, col_idx])
        elif h.asset_class in (AssetClass.JP_EQUITY, AssetClass.US_EQUITY):
            daily_local_pnl += v_i * local_mat[:, col_idx]

    ewma_w = make_ewma_weights(estimation_window, lam=ewma_lambda)
    eval_days = n_total - estimation_window

    day_rows_unranked: list[dict[str, Any]] = []
    eq_breach_excesses: list[float] = []
    ewma_breach_excesses: list[float] = []
    eq_breaches = 0
    ewma_breaches = 0

    for t in range(estimation_window, n_total):
        train_losses = losses[t - estimation_window : t]  # strictly prior to day t!
        eq_est = compute_historical_var_es(
            train_losses,
            base_value_jpy=base_jpy,
            confidence_level=confidence_level,
        )
        ewma_est = compute_historical_var_es(
            train_losses,
            base_value_jpy=base_jpy,
            confidence_level=confidence_level,
            weights=ewma_w,
            ewma_lambda=ewma_lambda,
        )

        actual_loss = float(losses[t])
        prior_var = eq_est.var_jpy
        prior_es = eq_est.es_jpy
        prior_ewma_var = ewma_est.var_jpy

        is_breach = bool(actual_loss > prior_var + 1e-12)
        is_ewma_breach = bool(actual_loss > prior_ewma_var + 1e-12)
        excess_eq = max(0.0, actual_loss - prior_var)
        excess_ewma = max(0.0, actual_loss - prior_ewma_var)

        if is_breach:
            eq_breaches += 1
            eq_breach_excesses.append(excess_eq)
        if is_ewma_breach:
            ewma_breaches += 1
            ewma_breach_excesses.append(excess_ewma)

        if actual_loss > 1e-9:
            cov_ratio: Optional[float] = min(1.0, max(0.0, prior_var / actual_loss))
        else:
            cov_ratio = 1.0 if actual_loss <= prior_var + 1e-12 else None

        loss_mult: Optional[float] = (
            actual_loss / prior_var if prior_var > 1e-9 else None
        )

        day_rows_unranked.append(
            {
                "date": dates[t].strftime("%Y-%m-%d"),
                "actual_loss_jpy": actual_loss,
                "actual_return_jpy": float(port_rets[t]),
                "local_equity_pnl_jpy": float(daily_local_pnl[t]),
                "fx_and_cross_pnl_jpy": float(daily_fx_cross_pnl[t]),
                "prior_var_jpy": prior_var,
                "prior_es_jpy": prior_es,
                "prior_ewma_var_jpy": prior_ewma_var,
                "is_exceedance": is_breach,
                "is_ewma_exceedance": is_ewma_breach,
                "uncovered_excess_loss_jpy": excess_eq,
                "var_coverage_ratio": cov_ratio,
                "loss_to_var_multiple": loss_mult,
            }
        )

    def _build_stats(
        model_id: str,
        model_label: str,
        breaches: int,
        excess_list: list[float],
    ) -> ModelBacktestStats:
        lr_uc, p_val = compute_kupiec_pof_test(eval_days, breaches, confidence_level)
        emp_exc_rate = float(breaches) / float(eval_days)
        return ModelBacktestStats(
            model_id=model_id,
            model_label=model_label,
            confidence_level=confidence_level,
            estimation_window=estimation_window,
            evaluation_days=eval_days,
            expected_exceedances=(1.0 - confidence_level) * float(eval_days),
            expected_coverage_rate=confidence_level,
            exceedance_count=breaches,
            empirical_exceedance_rate=emp_exc_rate,
            empirical_coverage_rate=1.0 - emp_exc_rate,
            max_uncovered_excess_jpy=max(excess_list) if excess_list else 0.0,
            mean_uncovered_excess_on_breach_jpy=(
                float(sum(excess_list) / len(excess_list)) if excess_list else 0.0
            ),
            kupiec_lr_uc=lr_uc,
            kupiec_p_value=p_val,
            kupiec_reject_5pct=bool(p_val < 0.05),
        )

    eq_stats = _build_stats(
        "equal",
        f"等重みヒストリカル VaR（直前 {estimation_window} 日）",
        eq_breaches,
        eq_breach_excesses,
    )
    ewma_stats = _build_stats(
        "ewma",
        f"EWMA 加重 VaR（λ={ewma_lambda:.2f}・直前 {estimation_window} 日）",
        ewma_breaches,
        ewma_breach_excesses,
    )

    # Sort worst shock days descending by actual_loss_jpy
    sorted_by_loss = sorted(
        day_rows_unranked,
        key=lambda d: (d["actual_loss_jpy"], d["date"]),
        reverse=True,
    )
    worst_rows = tuple(
        ShockDayBacktestRow(rank=idx, **row)
        for idx, row in enumerate(sorted_by_loss[:top_shock_count], start=1)
    )
    breach_rows = tuple(
        ShockDayBacktestRow(rank=idx, **row)
        for idx, row in enumerate(
            [r for r in sorted_by_loss if r["is_exceedance"]], start=1
        )
    )

    warnings_list: list[str] = []
    tail_in_window = (1.0 - confidence_level) * float(estimation_window)
    if tail_in_window < 5.0:
        warnings_list.append(
            f"推定窓 {estimation_window} 日における {confidence_level * 100:.0f}% VaR のテール観測数は "
            f"{tail_in_window:.1f} 件相当と薄く、急落直後に階段状に VaR が跳ね上がる特性があります。"
        )
    if eval_days < 100:
        warnings_list.append(
            f"検証対象期間が {eval_days} 営業日と短いため、Kupiec 検定（p値={eq_stats.kupiec_p_value:.3f}）の検出力は限定的です。"
        )
    if eq_stats.kupiec_reject_5pct:
        warnings_list.append(
            f"等重み {confidence_level * 100:.0f}% VaR の超過回数（{eq_breaches}/{eval_days} 日 = "
            f"{eq_stats.empirical_exceedance_rate * 100:.2f}%）が理論値 {(1.0 - confidence_level) * 100:.1f}% から統計的に有意に乖離しています（Kupiec p={eq_stats.kupiec_p_value:.4f} < 0.05）。"
        )

    return VarBacktestReport(
        is_available=True,
        unavailable_reason=None,
        confidence_level=confidence_level,
        estimation_window=estimation_window,
        ewma_lambda=ewma_lambda,
        total_observations=n_total,
        evaluation_days=eval_days,
        eval_start_date=dates[estimation_window].strftime("%Y-%m-%d"),
        eval_end_date=dates[-1].strftime("%Y-%m-%d"),
        equal_stats=eq_stats,
        ewma_stats=ewma_stats,
        worst_shock_days=worst_rows,
        exceedance_days=breach_rows,
        warnings=tuple(warnings_list),
    )


def var_backtest_to_dict(report: VarBacktestReport) -> dict[str, Any]:
    """Serialize `VarBacktestReport` to a JSON-ready dict with plain Japanese explanations."""

    def _stats_dict(st: Optional[ModelBacktestStats]) -> Optional[dict[str, Any]]:
        if st is None:
            return None
        return {
            "model_id": st.model_id,
            "model_label": st.model_label,
            "confidence_level": st.confidence_level,
            "estimation_window": st.estimation_window,
            "evaluation_days": st.evaluation_days,
            "expected_exceedances": st.expected_exceedances,
            "expected_coverage_rate": st.expected_coverage_rate,
            "exceedance_count": st.exceedance_count,
            "empirical_exceedance_rate": st.empirical_exceedance_rate,
            "empirical_coverage_rate": st.empirical_coverage_rate,
            "max_uncovered_excess_jpy": st.max_uncovered_excess_jpy,
            "mean_uncovered_excess_on_breach_jpy": st.mean_uncovered_excess_on_breach_jpy,
            "kupiec_lr_uc": st.kupiec_lr_uc,
            "kupiec_p_value": st.kupiec_p_value,
            "kupiec_reject_5pct": st.kupiec_reject_5pct,
        }

    def _row_dict(r: ShockDayBacktestRow) -> dict[str, Any]:
        return {
            "rank": r.rank,
            "date": r.date,
            "actual_loss_jpy": r.actual_loss_jpy,
            "actual_return_jpy": r.actual_return_jpy,
            "local_equity_pnl_jpy": r.local_equity_pnl_jpy,
            "fx_and_cross_pnl_jpy": r.fx_and_cross_pnl_jpy,
            "prior_var_jpy": r.prior_var_jpy,
            "prior_es_jpy": r.prior_es_jpy,
            "prior_ewma_var_jpy": r.prior_ewma_var_jpy,
            "is_exceedance": r.is_exceedance,
            "is_ewma_exceedance": r.is_ewma_exceedance,
            "uncovered_excess_loss_jpy": r.uncovered_excess_loss_jpy,
            "var_coverage_ratio": r.var_coverage_ratio,
            "loss_to_var_multiple": r.loss_to_var_multiple,
        }

    pct_str = f"{report.confidence_level * 100:.0f}%"
    return {
        "is_available": report.is_available,
        "unavailable_reason": report.unavailable_reason,
        "confidence_level": report.confidence_level,
        "estimation_window": report.estimation_window,
        "ewma_lambda": report.ewma_lambda,
        "total_observations": report.total_observations,
        "evaluation_days": report.evaluation_days,
        "eval_start_date": report.eval_start_date,
        "eval_end_date": report.eval_end_date,
        "equal_stats": _stats_dict(report.equal_stats),
        "ewma_stats": _stats_dict(report.ewma_stats),
        "worst_shock_days": [_row_dict(r) for r in report.worst_shock_days],
        "exceedance_days": [_row_dict(r) for r in report.exceedance_days],
        "warnings": list(report.warnings),
        "meaning": (
            f"各営業日の前日までに得られた直近 {report.estimation_window} 日データだけで事前推定した 1日 {pct_str} VaR が、"
            "翌日の仮想損失（特に急落局面）をどの程度カバーできたかを事後検証した結果。"
        ),
        "conditions": (
            f"未来データを含めない厳密なアウトオブサンプル方式（時点 t の VaR は t-{report.estimation_window}〜t-1 のみで算出）。"
            f"全 {report.total_observations} 日中 {report.evaluation_days} 営業日を検証し、等重みと EWMA（λ={report.ewma_lambda:.2f}）を比較。"
            "統計検定は Kupiec (1995) 超過比率尤度比検定（χ²自由度1）。"
        ),
        "limitations": (
            "カバー率が 95% に近くても、超過した残り 5% の急落日に VaR の何倍もの損失が生じ得る（急落日表の「未カバー超過損」を参照）。"
            "過去の定数ウェイト仮想系列に対するバックテストであり、将来の危機におけるカバー率を保証しない。"
        ),
    }
