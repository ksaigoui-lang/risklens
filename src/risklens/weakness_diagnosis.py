"""Rule-based portfolio weakness diagnosis and what-if VaR simulation entry points.

Design rules:
- Zero `gs_quant` imports and zero network calls; relies only on independent pandas/numpy
  calculations and existing `risklens.jpy_returns` / `risklens.risk_metrics` primitives
  without altering any existing calculation logic.
- Every finding is structured as:
    1) Fact (`fact`): concrete numerical measurements from the input portfolio / historical series.
    2) Interpretation (`interpretation`): neutral explanation bounded strictly to past data.
- Strictly forbids investment advice or recommendation expressions
  (e.g., "買うべき", "売るべき", "おすすめ", "推奨").
- Provides per-finding what-if VaR simulation entry points ("もし○○したらVaRはどう変わるか").
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from risklens.client_profiles import PAST_DATA_DISCLAIMER
from risklens.jpy_returns import AlignedJpyReturnPanel
from risklens.risk_metrics import compute_historical_var_es, compute_risk_contribution
from risklens.shock import AssetClass, HoldingInput

FORBIDDEN_ADVICE_WORDS: tuple[str, ...] = (
    "買うべき",
    "売るべき",
    "おすすめ",
    "オススメ",
    "推奨",
    "購入すべき",
    "売却すべき",
    "投資すべき",
    "買い時",
    "売り時",
    "必勝",
    "儲かる",
)

# Conservative built-in sector lookup for common JP/US tickers when caller does not supply
# an explicit sector_map. Unknown symbols remain explicitly unclassified ("未判定").
KNOWN_TICKER_SECTORS: dict[str, str] = {
    "AAPL": "情報技術",
    "MSFT": "情報技術",
    "NVDA": "情報技術",
    "AVGO": "情報技術",
    "AMD": "情報技術",
    "INTC": "情報技術",
    "ORCL": "情報技術",
    "CRM": "情報技術",
    "GOOGL": "コミュニケーション・サービス",
    "GOOG": "コミュニケーション・サービス",
    "META": "コミュニケーション・サービス",
    "NFLX": "コミュニケーション・サービス",
    "AMZN": "一般消費財",
    "TSLA": "一般消費財",
    "JPM": "金融",
    "BAC": "金融",
    "BRK-B": "金融",
    "JNJ": "ヘルスケア",
    "UNH": "ヘルスケア",
    "LLY": "ヘルスケア",
    "XOM": "エネルギー",
    "CVX": "エネルギー",
    "7203.T": "輸送用機器",
    "7267.T": "輸送用機器",
    "6758.T": "電気機器",
    "6861.T": "電気機器",
    "8035.T": "電気機器",
    "9984.T": "情報・通信",
    "9432.T": "情報・通信",
    "8306.T": "銀行・金融",
    "8316.T": "銀行・金融",
    "8058.T": "卸売・商社",
    "8001.T": "卸売・商社",
    "4502.T": "医薬品",
}


@dataclass(frozen=True)
class DiagnosisThresholds:
    """Explicit numeric thresholds for weakness diagnosis rules (decimal ratios)."""

    top1_warn: float = 0.35
    top3_warn: float = 0.80  # Strictly > 0.75 so equal-weight 4-stock portfolio does not trigger
    hhi_warn: float = 0.30
    usd_share_warn: float = 0.60
    sector_share_warn: float = 0.40
    beta_warn: float = 1.20
    rc_gap_warn: float = 0.15
    corr_pair_warn: float = 0.75
    min_beta_observations: int = 20
    min_corr_observations: int = 20


@dataclass(frozen=True)
class DiagnosisFinding:
    """Single weakness diagnosis item expressed strictly as fact + past-data interpretation."""

    rule_id: str
    category: str
    title: str
    severity_score: float
    fact: str
    interpretation: str
    metrics: dict[str, Any]
    simulation_key: str


@dataclass(frozen=True)
class ImprovementSimulationResult:
    """Before/after 1-day historical VaR & ES comparison for a hypothetical portfolio shift."""

    simulation_id: str
    rule_id: str
    label: str
    alpha: float
    baseline_var_jpy: float
    simulated_var_jpy: float
    delta_var_jpy: float
    delta_var_rate: float
    baseline_es_jpy: float
    simulated_es_jpy: float
    delta_es_jpy: float
    n_observations: int
    start_date: str
    end_date: str
    weight_changes: dict[str, tuple[float, float]]
    assumptions: tuple[str, ...]
    summary_text: str
    disclaimer: str = PAST_DATA_DISCLAIMER


@dataclass(frozen=True)
class WeaknessDiagnosisReport:
    """Full diagnosis output with ranked findings, summary metrics, and what-if simulations."""

    findings: tuple[DiagnosisFinding, ...]
    summary_metrics: dict[str, Any]
    simulations: tuple[ImprovementSimulationResult, ...]
    disclaimer: str = PAST_DATA_DISCLAIMER


def _fmt_pct(val: float, digits: int = 1) -> str:
    return f"{val * 100.0:.{digits}f}%"


def _fmt_jpy(val: float, *, signed: bool = False) -> str:
    rounded = round(float(val))
    if signed and rounded > 0:
        return f"+{rounded:,}円"
    return f"{rounded:,}円"


def _infer_panel_asset_class(
    symbol: str,
    raw_class: Optional[AssetClass],
    panel: Optional[AlignedJpyReturnPanel],
) -> AssetClass:
    """Resolve effective asset class, recognizing `fund_proxy` mapped `FUND-CASH-*` holdings."""
    base_cls = raw_class if raw_class is not None else AssetClass.JP_EQUITY
    if (
        panel is not None
        and symbol.startswith("FUND-CASH-")
        and base_cls == AssetClass.JPY_CASH
        and symbol in panel.returns_df.columns
    ):
        r_jpy = panel.returns_df[symbol]
        if (
            symbol in panel.local_returns_df.columns
            and float((r_jpy - panel.local_returns_df[symbol]).abs().max()) > 1e-12
        ):
            return AssetClass.US_EQUITY
        if float(r_jpy.abs().max()) > 1e-12:
            return AssetClass.JP_EQUITY
    return base_cls


def _align_holdings_to_panel(
    holdings: Sequence[HoldingInput],
    panel: AlignedJpyReturnPanel,
) -> list[HoldingInput]:
    """Order and filter holdings to match `panel.returns_df.columns` 1-to-1 for `compute_risk_contribution`."""
    by_sym = {h.symbol: h for h in holdings}
    aligned: list[HoldingInput] = []
    for sym in panel.returns_df.columns:
        if sym in by_sym:
            orig = by_sym[sym]
            eff_cls = _infer_panel_asset_class(sym, orig.asset_class, panel)
            aligned.append(
                HoldingInput(
                    symbol=sym,
                    name=orig.name,
                    asset_class=eff_cls,
                    market_value_native=orig.market_value_native,
                )
            )
        else:
            eff_cls = _infer_panel_asset_class(sym, None, panel)
            aligned.append(
                HoldingInput(
                    symbol=sym,
                    name=sym,
                    asset_class=eff_cls,
                    market_value_native=max(float(panel.base_values_jpy.get(sym, 1.0)), 1e-6),
                )
            )
    return aligned


def _compute_weights_and_classes(
    holdings: Sequence[HoldingInput],
    *,
    panel: Optional[AlignedJpyReturnPanel] = None,
    usdjpy: Optional[float] = None,
) -> tuple[dict[str, float], dict[str, str], dict[str, AssetClass], float]:
    """Resolve per-symbol JPY weights, display names, asset classes, and total JPY value."""
    if not holdings:
        raise ValueError("保有銘柄が空のため診断できません。")

    by_sym = {h.symbol: h for h in holdings}

    if panel is not None:
        cols = list(panel.returns_df.columns)
        weights = {sym: float(panel.weights[sym]) for sym in cols if sym in panel.weights}
        names = {sym: (by_sym[sym].name if sym in by_sym else sym) for sym in weights}
        classes = {
            sym: _infer_panel_asset_class(
                sym, by_sym[sym].asset_class if sym in by_sym else None, panel
            )
            for sym in weights
        }
        total_jpy = float(panel.total_base_value_jpy)
        return weights, names, classes, total_jpy

    names = {h.symbol: h.name for h in holdings}
    classes = {h.symbol: h.asset_class for h in holdings}

    base_jpy: dict[str, float] = {}
    for h in holdings:
        if h.asset_class == AssetClass.US_EQUITY:
            if usdjpy is None or float(usdjpy) <= 0.0:
                raise ValueError(
                    f"米国株 {h.symbol!r} の円換算には正の USD/JPY レートが必要です。"
                )
            base_jpy[h.symbol] = float(h.market_value_native) * float(usdjpy)
        else:
            base_jpy[h.symbol] = float(h.market_value_native)

    total_jpy = float(sum(base_jpy.values()))
    if total_jpy <= 0.0:
        raise ValueError("評価総額が0円以下のため診断できません。")

    weights = {sym: val / total_jpy for sym, val in base_jpy.items()}
    return weights, names, classes, total_jpy


def _compute_benchmark_beta(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    *,
    min_observations: int = 20,
    variance_zero_tol: float = 1e-24,
) -> tuple[Optional[float], int]:
    """Compute sample beta Cov(r_p, r_b) / Var(r_b) (ddof=1) on inner-aligned dates."""
    aligned = pd.concat(
        [
            portfolio_returns.astype("float64").rename("p"),
            benchmark_returns.astype("float64").rename("b"),
        ],
        axis=1,
        join="inner",
    ).dropna()
    n_obs = len(aligned)
    if n_obs < min_observations:
        return None, n_obs

    p = aligned["p"].to_numpy(dtype="float64")
    b = aligned["b"].to_numpy(dtype="float64")
    b_centered = b - float(np.mean(b))
    b_var = float(np.dot(b_centered, b_centered) / float(n_obs - 1))
    if not np.isfinite(b_var) or b_var <= variance_zero_tol:
        return None, n_obs

    p_centered = p - float(np.mean(p))
    cov_pb = float(np.dot(p_centered, b_centered) / float(n_obs - 1))
    return cov_pb / b_var, n_obs


def _compute_high_correlation_pairs(
    panel: AlignedJpyReturnPanel,
    names: Mapping[str, str],
    *,
    threshold: float,
    min_observations: int,
) -> list[dict[str, Any]]:
    """Find distinct non-constant asset pairs whose sample correlation >= threshold."""
    if panel.n_observations < min_observations:
        return []

    cols = list(panel.returns_df.columns)
    mat = panel.returns_df.to_numpy(dtype="float64")
    n_cols = len(cols)
    centered: list[Optional[np.ndarray]] = []
    norms: list[float] = []

    for idx in range(n_cols):
        col = mat[:, idx]
        if float(np.max(col) - np.min(col)) == 0.0:
            centered.append(None)
            norms.append(0.0)
            continue
        c = col - float(np.mean(col))
        norm = float(np.sqrt(np.dot(c, c)))
        if not np.isfinite(norm) or norm <= 1e-12:
            centered.append(None)
            norms.append(0.0)
        else:
            centered.append(c)
            norms.append(norm)

    pairs: list[dict[str, Any]] = []
    for i in range(n_cols):
        ci = centered[i]
        if ci is None:
            continue
        for j in range(i + 1, n_cols):
            cj = centered[j]
            if cj is None:
                continue
            corr = float(np.dot(ci, cj) / (norms[i] * norms[j]))
            corr = max(-1.0, min(1.0, corr))
            if corr >= threshold:
                sym_a, sym_b = cols[i], cols[j]
                pairs.append(
                    {
                        "symbol_a": sym_a,
                        "name_a": names.get(sym_a, sym_a),
                        "symbol_b": sym_b,
                        "name_b": names.get(sym_b, sym_b),
                        "correlation": corr,
                    }
                )
    pairs.sort(key=lambda item: item["correlation"], reverse=True)
    return pairs


def _resolve_sector(
    symbol: str,
    asset_class: AssetClass,
    sector_map: Optional[Mapping[str, str]],
) -> Optional[str]:
    if asset_class == AssetClass.JPY_CASH:
        return None
    if sector_map is not None:
        if symbol in sector_map and str(sector_map[symbol]).strip():
            return str(sector_map[symbol]).strip()
        upper = symbol.upper()
        for k, v in sector_map.items():
            if k.upper() == upper and str(v).strip():
                return str(v).strip()
    return KNOWN_TICKER_SECTORS.get(symbol.upper())


def _evaluate_simulated_weights(
    panel: AlignedJpyReturnPanel,
    new_weights: Mapping[str, float],
    *,
    simulation_id: str,
    rule_id: str,
    label: str,
    alpha: float = 0.95,
    assumptions: Sequence[str] = (),
) -> ImprovementSimulationResult:
    """Re-evaluate 1-day historical VaR/ES under shifted weights (freed weight -> 0% JPY cash)."""
    total_jpy = float(panel.total_base_value_jpy)
    baseline = compute_historical_var_es(
        panel.portfolio_loss_jpy,
        base_value_jpy=total_jpy,
        confidence_level=alpha,
    )

    cols = list(panel.returns_df.columns)
    w_vec = np.array([float(new_weights.get(sym, 0.0)) for sym in cols], dtype="float64")
    if np.any(w_vec < -1e-12):
        raise ValueError("シミュレーション後のウェイトに負値が含まれています。")
    w_vec = np.clip(w_vec, 0.0, 1.0)
    sum_w = float(np.sum(w_vec))
    if sum_w > 1.0 + 1e-9:
        raise ValueError(f"シミュレーション後のウェイト合計が100%を超えています: {sum_w:.6f}")

    # Any remaining weight (1 - sum_w) represents hypothetical JPY cash with 0.0 daily return.
    ret_mat = panel.returns_df.to_numpy(dtype="float64")
    sim_port_ret = np.einsum("ij,j->i", ret_mat, w_vec)
    sim_losses_jpy = -sim_port_ret * total_jpy
    sim_weights = {sym: float(w_vec[idx]) for idx, sym in enumerate(cols)}
    simulated = compute_historical_var_es(
        sim_losses_jpy,
        base_value_jpy=total_jpy,
        confidence_level=alpha,
    )

    delta_var = float(simulated.var_jpy - baseline.var_jpy)
    delta_var_rate = (
        delta_var / float(baseline.var_jpy) if float(baseline.var_jpy) > 1e-12 else 0.0
    )
    delta_es = float(simulated.es_jpy - baseline.es_jpy)

    weight_changes: dict[str, tuple[float, float]] = {}
    for sym in cols:
        before = float(panel.weights[sym])
        after = float(sim_weights[sym])
        if abs(after - before) > 1e-9:
            weight_changes[sym] = (before, after)
    cash_added = max(0.0, 1.0 - sum_w)
    if cash_added > 1e-9:
        weight_changes["HYPOTHETICAL_JPY_CASH"] = (0.0, cash_added)

    conf_pct = round(alpha * 100)
    summary_text = (
        f"もし{label}と仮定した場合、過去 {baseline.n_observations} 営業日ベースの "
        f"1日{conf_pct}% VaRは {_fmt_jpy(baseline.var_jpy)} から {_fmt_jpy(simulated.var_jpy)}"
        f"（差額 {_fmt_jpy(delta_var, signed=True)}、{_fmt_pct(delta_var_rate, digits=1)}）へ変化します。"
    )
    base_assumptions = (
        "過去と同一の観測日・円建て日次リターン系列を用いた定数ウェイト仮想試算（売買コスト・税金は含まない）。",
        "削減した評価額分は日次変動ゼロの円現金へ移したと仮定。",
    )
    all_assumptions = tuple(base_assumptions) + tuple(assumptions)

    return ImprovementSimulationResult(
        simulation_id=simulation_id,
        rule_id=rule_id,
        label=label,
        alpha=alpha,
        baseline_var_jpy=float(baseline.var_jpy),
        simulated_var_jpy=float(simulated.var_jpy),
        delta_var_jpy=delta_var,
        delta_var_rate=delta_var_rate,
        baseline_es_jpy=float(baseline.es_jpy),
        simulated_es_jpy=float(simulated.es_jpy),
        delta_es_jpy=delta_es,
        n_observations=baseline.n_observations,
        start_date=panel.start_date,
        end_date=panel.end_date,
        weight_changes=weight_changes,
        assumptions=all_assumptions,
        summary_text=summary_text,
        disclaimer=PAST_DATA_DISCLAIMER,
    )


def simulate_halve_top_holding(
    panel: AlignedJpyReturnPanel,
    holdings: Optional[Sequence[HoldingInput]] = None,
    *,
    target_symbol: Optional[str] = None,
    alpha: float = 0.95,
) -> ImprovementSimulationResult:
    """What-if simulation: halve the largest non-cash holding and move freed weight to JPY cash."""
    raw_classes = {h.symbol: h.asset_class for h in holdings} if holdings else {}
    classes = {
        s: _infer_panel_asset_class(s, raw_classes.get(s), panel)
        for s in panel.weights
    }
    if target_symbol is not None:
        if target_symbol not in panel.weights:
            raise ValueError(f"指定銘柄 {target_symbol!r} がパネルに存在しません。")
        sym = target_symbol
    else:
        candidates = [
            (s, float(w))
            for s, w in panel.weights.items()
            if classes.get(s) != AssetClass.JPY_CASH and float(w) > 0.0
        ]
        if not candidates:
            candidates = [(s, float(w)) for s, w in panel.weights.items()]
        sym = max(candidates, key=lambda kv: kv[1])[0]

    new_weights = dict(panel.weights)
    old_w = float(new_weights[sym])
    new_weights[sym] = old_w * 0.5
    return _evaluate_simulated_weights(
        panel,
        new_weights,
        simulation_id=f"halve_top_{sym}",
        rule_id="concentration",
        label=f"上位銘柄（{sym}）の比率を半分（{_fmt_pct(old_w)}→{_fmt_pct(old_w * 0.5)}）にし差額を円現金へ移した",
        alpha=alpha,
    )


def simulate_add_jpy_asset(
    panel: AlignedJpyReturnPanel,
    holdings: Sequence[HoldingInput],
    *,
    delta_jpy_weight: float = 0.10,
    reduce_usd_only: bool = False,
    rule_id: str = "currency_bias",
    alpha: float = 0.95,
) -> ImprovementSimulationResult:
    """What-if simulation: increase JPY-denominated cash cushion by +delta_jpy_weight (e.g. +10%pt)."""
    if delta_jpy_weight <= 0.0 or delta_jpy_weight >= 1.0:
        raise ValueError("delta_jpy_weight は (0, 1) の範囲で指定してください。")

    raw_classes = {h.symbol: h.asset_class for h in holdings}
    classes = {
        s: _infer_panel_asset_class(s, raw_classes.get(s), panel)
        for s in panel.weights
    }
    if reduce_usd_only:
        reducible = [
            s for s in panel.weights if classes.get(s) == AssetClass.US_EQUITY and panel.weights[s] > 0.0
        ]
        scope_label = "米ドル建て資産"
    else:
        reducible = [
            s for s in panel.weights if classes.get(s) != AssetClass.JPY_CASH and panel.weights[s] > 0.0
        ]
        scope_label = "リスク資産全体"

    reducible_total = float(sum(panel.weights[s] for s in reducible))
    actual_shift = min(float(delta_jpy_weight), reducible_total)
    new_weights = dict(panel.weights)
    if reducible_total > 1e-12 and actual_shift > 0.0:
        scale = (reducible_total - actual_shift) / reducible_total
        for s in reducible:
            new_weights[s] = float(panel.weights[s]) * scale

    return _evaluate_simulated_weights(
        panel,
        new_weights,
        simulation_id=f"add_jpy_cash_{round(actual_shift * 100)}pct",
        rule_id=rule_id,
        label=f"{scope_label}から円建て資産（円現金）を+{_fmt_pct(actual_shift)}増やした",
        alpha=alpha,
    )


def simulate_cap_sector(
    panel: AlignedJpyReturnPanel,
    *,
    sector_name: str,
    sector_symbols: Sequence[str],
    cap_weight: float = 0.30,
    alpha: float = 0.95,
) -> ImprovementSimulationResult:
    """What-if simulation: cap a single sector's weight at `cap_weight`, moving excess to JPY cash."""
    present = [s for s in sector_symbols if s in panel.weights and panel.weights[s] > 0.0]
    current_total = float(sum(panel.weights[s] for s in present))
    target_total = min(current_total, float(cap_weight))
    new_weights = dict(panel.weights)
    if current_total > 1e-12 and target_total < current_total:
        scale = target_total / current_total
        for s in present:
            new_weights[s] = float(panel.weights[s]) * scale

    return _evaluate_simulated_weights(
        panel,
        new_weights,
        simulation_id=f"cap_sector_{sector_name}",
        rule_id="sector_bias",
        label=f"「{sector_name}」セクターの比率を{_fmt_pct(current_total)}から{_fmt_pct(target_total)}へ抑え差額を円現金へ移した",
        alpha=alpha,
    )


def simulate_reduce_symbol(
    panel: AlignedJpyReturnPanel,
    *,
    symbol: str,
    reduction_fraction: float = 0.50,
    rule_id: str = "risk_contribution_gap",
    label_prefix: str = "リスク寄与乖離が最大の銘柄",
    alpha: float = 0.95,
) -> ImprovementSimulationResult:
    """What-if simulation: reduce a specific holding by `reduction_fraction`, moving freed weight to JPY cash."""
    if symbol not in panel.weights:
        raise ValueError(f"指定銘柄 {symbol!r} がパネルに存在しません。")
    old_w = float(panel.weights[symbol])
    new_w = old_w * (1.0 - float(reduction_fraction))
    new_weights = dict(panel.weights)
    new_weights[symbol] = new_w
    return _evaluate_simulated_weights(
        panel,
        new_weights,
        simulation_id=f"reduce_{rule_id}_{symbol}",
        rule_id=rule_id,
        label=f"{label_prefix}（{symbol}）を半分（{_fmt_pct(old_w)}→{_fmt_pct(new_w)}）にし差額を円現金へ移した",
        alpha=alpha,
    )


def simulate_for_finding(
    finding: DiagnosisFinding,
    panel: AlignedJpyReturnPanel,
    holdings: Sequence[HoldingInput],
    *,
    alpha: float = 0.95,
) -> ImprovementSimulationResult:
    """Dispatch a weakness finding to its corresponding what-if VaR simulation."""
    rid = finding.rule_id
    if rid == "concentration":
        return simulate_halve_top_holding(
            panel,
            holdings,
            target_symbol=finding.metrics.get("top1_symbol"),
            alpha=alpha,
        )
    if rid == "currency_bias":
        return simulate_add_jpy_asset(
            panel,
            holdings,
            delta_jpy_weight=0.10,
            reduce_usd_only=True,
            rule_id="currency_bias",
            alpha=alpha,
        )
    if rid == "sector_bias":
        return simulate_cap_sector(
            panel,
            sector_name=str(finding.metrics.get("top_sector", "対象セクター")),
            sector_symbols=list(finding.metrics.get("top_sector_symbols", [])),
            cap_weight=0.30,
            alpha=alpha,
        )
    if rid == "high_beta":
        return simulate_add_jpy_asset(
            panel,
            holdings,
            delta_jpy_weight=0.10,
            reduce_usd_only=False,
            rule_id="high_beta",
            alpha=alpha,
        )
    if rid == "risk_contribution_gap":
        sym = str(finding.metrics["max_gap_symbol"])
        return simulate_reduce_symbol(
            panel,
            symbol=sym,
            reduction_fraction=0.50,
            rule_id="risk_contribution_gap",
            label_prefix="リスク寄与乖離が最大の銘柄",
            alpha=alpha,
        )
    if rid == "high_correlation_pair":
        sym_a = str(finding.metrics["top_pair_symbol_a"])
        sym_b = str(finding.metrics["top_pair_symbol_b"])
        target = sym_a if panel.weights.get(sym_a, 0.0) >= panel.weights.get(sym_b, 0.0) else sym_b
        return simulate_reduce_symbol(
            panel,
            symbol=target,
            reduction_fraction=0.50,
            rule_id="high_correlation_pair",
            label_prefix="高相関ペアの片側銘柄",
            alpha=alpha,
        )
    raise ValueError(f"未対応の診断ルールIDです: {rid!r}")


def diagnose_portfolio_weaknesses(
    holdings: Sequence[HoldingInput],
    *,
    panel: Optional[AlignedJpyReturnPanel] = None,
    usdjpy: Optional[float] = None,
    sector_map: Optional[Mapping[str, str]] = None,
    nasdaq_jpy_returns: Optional[pd.Series] = None,
    nikkei_jpy_returns: Optional[pd.Series] = None,
    thresholds: DiagnosisThresholds = DiagnosisThresholds(),
    alpha: float = 0.95,
    include_simulations: bool = True,
) -> WeaknessDiagnosisReport:
    """Evaluate 6 deterministic weakness rules and optional what-if VaR simulations."""
    weights, names, classes, total_jpy = _compute_weights_and_classes(
        holdings, panel=panel, usdjpy=usdjpy
    )
    findings: list[DiagnosisFinding] = []

    # ------------------------------------------------------------------
    # Rule 1: Concentration (Top-1, Top-3, HHI)
    # ------------------------------------------------------------------
    sorted_weights = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)
    top1_sym, top1_w = sorted_weights[0]
    top3_w = float(sum(w for _, w in sorted_weights[:3]))
    hhi = float(sum(w * w for _, w in sorted_weights))
    n_holdings = len(sorted_weights)

    top3_triggered = n_holdings >= 4 and top3_w >= thresholds.top3_warn - 1e-12
    conc_triggered = (
        top1_w >= thresholds.top1_warn - 1e-12
        or top3_triggered
        or hhi >= thresholds.hhi_warn - 1e-12
    )
    if conc_triggered:
        # 100% single-holding concentration receives top severity (> 100) so it always ranks #1.
        severity = 100.0 * max(top1_w, hhi) + (20.0 if top1_w >= 0.999 else 0.0)
        findings.append(
            DiagnosisFinding(
                rule_id="concentration",
                category="集中度",
                title="特定銘柄への保有集中",
                severity_score=round(severity, 2),
                fact=(
                    f"上位1銘柄「{names[top1_sym]}（{top1_sym}）」が {_fmt_pct(top1_w)}、"
                    f"上位3銘柄合計が {_fmt_pct(top3_w)}、HHI（ハーフィンダール指数）は {hhi:.3f}"
                    f"（全 {n_holdings} 銘柄）です。"
                ),
                interpretation=(
                    "過去データの範囲では、少数の上位銘柄の個別要因がポートフォリオ全体の損益を大きく左右しやすい構成です。"
                ),
                metrics={
                    "top1_symbol": top1_sym,
                    "top1_name": names[top1_sym],
                    "top1_weight": top1_w,
                    "top3_weight": top3_w,
                    "hhi": hhi,
                    "n_holdings": n_holdings,
                },
                simulation_key="halve_top_holding",
            )
        )

    # ------------------------------------------------------------------
    # Rule 2: Currency Bias (USD-denominated share)
    # ------------------------------------------------------------------
    usd_share = float(
        sum(w for sym, w in weights.items() if classes[sym] == AssetClass.US_EQUITY)
    )
    jpy_share = max(0.0, 1.0 - usd_share)
    if usd_share >= thresholds.usd_share_warn - 1e-12:
        denom = max(1.0 - thresholds.usd_share_warn, 1e-9)
        severity = min(90.0, 50.0 + 40.0 * (usd_share - thresholds.usd_share_warn) / denom)
        findings.append(
            DiagnosisFinding(
                rule_id="currency_bias",
                category="通貨偏り",
                title="米ドル建て資産比率の偏り",
                severity_score=round(severity, 2),
                fact=(
                    f"評価額ベースで米ドル建て資産が {_fmt_pct(usd_share)}"
                    f"（円建て資産は {_fmt_pct(jpy_share)}）を占めています。"
                ),
                interpretation=(
                    "過去データの範囲では、現地株価が横ばいでもドル円レートの変動が円建て評価額に直接影響しやすい構造です。"
                ),
                metrics={
                    "usd_share": usd_share,
                    "jpy_share": jpy_share,
                },
                simulation_key="add_jpy_asset",
            )
        )

    # ------------------------------------------------------------------
    # Rule 3: Sector Bias (within determinable scope)
    # ------------------------------------------------------------------
    sector_weights: dict[str, float] = {}
    sector_symbols: dict[str, list[str]] = {}
    classified_weight = 0.0
    unclassified_equity_weight = 0.0
    for sym, w in weights.items():
        if classes[sym] == AssetClass.JPY_CASH:
            continue
        sec = _resolve_sector(sym, classes[sym], sector_map)
        if sec is None:
            unclassified_equity_weight += w
        else:
            classified_weight += w
            sector_weights[sec] = sector_weights.get(sec, 0.0) + w
            sector_symbols.setdefault(sec, []).append(sym)

    top_sector: Optional[str] = None
    top_sector_weight = 0.0
    if sector_weights:
        top_sector, top_sector_weight = max(sector_weights.items(), key=lambda kv: kv[1])
        if top_sector_weight >= thresholds.sector_share_warn - 1e-12:
            denom = max(1.0 - thresholds.sector_share_warn, 1e-9)
            severity = min(
                85.0, 45.0 + 40.0 * (top_sector_weight - thresholds.sector_share_warn) / denom
            )
            findings.append(
                DiagnosisFinding(
                    rule_id="sector_bias",
                    category="セクター偏り",
                    title=f"「{top_sector}」セクターへの偏り",
                    severity_score=round(severity, 2),
                    fact=(
                        f"セクター判定可能な銘柄のうち「{top_sector}」が全体評価額の "
                        f"{_fmt_pct(top_sector_weight)}（判定可能合計 {_fmt_pct(classified_weight)}、"
                        f"未判定 {_fmt_pct(unclassified_equity_weight)}）を占めています。"
                    ),
                    interpretation=(
                        "過去データの範囲では、特定業種に共通する景気・金利・規制要因の影響がポートフォリオ全体へ重なりやすい状態です。"
                    ),
                    metrics={
                        "top_sector": top_sector,
                        "top_sector_weight": top_sector_weight,
                        "top_sector_symbols": sorted(sector_symbols[top_sector]),
                        "classified_weight": classified_weight,
                        "unclassified_equity_weight": unclassified_equity_weight,
                    },
                    simulation_key="cap_sector",
                )
            )

    # ------------------------------------------------------------------
    # Rule 4: High Beta vs NASDAQ & Nikkei 225
    # ------------------------------------------------------------------
    beta_nasdaq: Optional[float] = None
    beta_nasdaq_n = 0
    beta_nikkei: Optional[float] = None
    beta_nikkei_n = 0
    if panel is not None:
        if nasdaq_jpy_returns is not None:
            beta_nasdaq, beta_nasdaq_n = _compute_benchmark_beta(
                panel.portfolio_returns,
                nasdaq_jpy_returns,
                min_observations=thresholds.min_beta_observations,
            )
        if nikkei_jpy_returns is not None:
            beta_nikkei, beta_nikkei_n = _compute_benchmark_beta(
                panel.portfolio_returns,
                nikkei_jpy_returns,
                min_observations=thresholds.min_beta_observations,
            )

    triggered_betas: list[tuple[str, float, int]] = []
    if beta_nasdaq is not None and beta_nasdaq >= thresholds.beta_warn - 1e-12:
        triggered_betas.append(("NASDAQ（円建て）", beta_nasdaq, beta_nasdaq_n))
    if beta_nikkei is not None and beta_nikkei >= thresholds.beta_warn - 1e-12:
        triggered_betas.append(("日経225", beta_nikkei, beta_nikkei_n))

    if triggered_betas:
        max_beta = max(b for _, b, _ in triggered_betas)
        severity = min(92.0, 50.0 + 25.0 * (max_beta - thresholds.beta_warn))
        parts = [f"対{lbl} β={b:.2f}（{n}営業日）" for lbl, b, n in triggered_betas]
        findings.append(
            DiagnosisFinding(
                rule_id="high_beta",
                category="市場感応度（Beta）",
                title="主要指数に対する高い Beta",
                severity_score=round(severity, 2),
                fact=f"過去の円建て日次リターンにおいて、{'・'.join(parts)} となっています。",
                interpretation=(
                    "過去データの範囲では、主要株価指数の変動幅を上回る振れ幅でポートフォリオが連動した傾向があります。"
                ),
                metrics={
                    "beta_nasdaq": beta_nasdaq,
                    "beta_nasdaq_n": beta_nasdaq_n,
                    "beta_nikkei": beta_nikkei,
                    "beta_nikkei_n": beta_nikkei_n,
                },
                simulation_key="add_jpy_asset",
            )
        )

    # ------------------------------------------------------------------
    # Rule 5: Risk Contribution Divergence (RC share - weight)
    # ------------------------------------------------------------------
    rc_defined: Optional[bool] = None
    max_rc_gap: Optional[float] = None
    max_rc_gap_symbol: Optional[str] = None
    if panel is not None:
        aligned_holdings = _align_holdings_to_panel(holdings, panel)
        rc = compute_risk_contribution(panel, aligned_holdings)
        rc_defined = rc.is_defined
        if rc.is_defined:
            gap_rows = [
                (
                    h.symbol,
                    h.name,
                    float(h.weight),
                    float(h.risk_contribution_share),
                    float(h.risk_contribution_share - h.weight),
                )
                for h in rc.holdings
                if h.risk_contribution_share is not None
            ]
            if gap_rows:
                sym, name, w_i, rc_i, gap_i = max(gap_rows, key=lambda r: r[4])
                max_rc_gap = gap_i
                max_rc_gap_symbol = sym
                if gap_i >= thresholds.rc_gap_warn - 1e-12:
                    severity = min(94.0, 55.0 + 80.0 * (gap_i - thresholds.rc_gap_warn))
                    findings.append(
                        DiagnosisFinding(
                            rule_id="risk_contribution_gap",
                            category="リスク寄与度の偏り",
                            title="評価額比率とリスク寄与率の乖離",
                            severity_score=round(severity, 2),
                            fact=(
                                f"「{name}（{sym}）」は評価額比率 {_fmt_pct(w_i)} に対し、"
                                f"過去共分散ベースのリスク寄与率が {_fmt_pct(rc_i)}"
                                f"（乖離 +{gap_i * 100.0:.1f}%pt）です。"
                            ),
                            interpretation=(
                                "過去データの範囲では、評価額の割合から受ける印象以上に、当該銘柄の価格変動が全体のブレの主因となっています。"
                            ),
                            metrics={
                                "max_gap_symbol": sym,
                                "max_gap_name": name,
                                "weight": w_i,
                                "risk_contribution_share": rc_i,
                                "gap": gap_i,
                            },
                            simulation_key="reduce_risk_contributor",
                        )
                    )

    # ------------------------------------------------------------------
    # Rule 6: High Correlation Pairs
    # ------------------------------------------------------------------
    high_corr_pairs: list[dict[str, Any]] = []
    if panel is not None:
        high_corr_pairs = _compute_high_correlation_pairs(
            panel,
            names,
            threshold=thresholds.corr_pair_warn,
            min_observations=thresholds.min_corr_observations,
        )
        if high_corr_pairs:
            top_pair = high_corr_pairs[0]
            max_corr = float(top_pair["correlation"])
            severity = min(88.0, 48.0 + 160.0 * (max_corr - thresholds.corr_pair_warn))
            findings.append(
                DiagnosisFinding(
                    rule_id="high_correlation_pair",
                    category="相関の重なり",
                    title="値動きの相関が高い銘柄ペアの重複",
                    severity_score=round(severity, 2),
                    fact=(
                        f"過去 {panel.n_observations} 営業日の円建て日次リターンで、"
                        f"相関係数 {thresholds.corr_pair_warn:.2f} 以上のペアが {len(high_corr_pairs)} 組あります"
                        f"（最大：「{top_pair['name_a']}（{top_pair['symbol_a']}）」×"
                        f"「{top_pair['name_b']}（{top_pair['symbol_b']}）」、r={max_corr:.2f}）。"
                    ),
                    interpretation=(
                        "過去データの範囲では、銘柄を分けて保有していても同方向に連動しやすく、分散による値動き緩和が働きにくかった組合せです。"
                    ),
                    metrics={
                        "pair_count": len(high_corr_pairs),
                        "top_pair_symbol_a": top_pair["symbol_a"],
                        "top_pair_symbol_b": top_pair["symbol_b"],
                        "max_correlation": max_corr,
                        "pairs": high_corr_pairs,
                    },
                    simulation_key="reduce_correlated_pair",
                )
            )

    findings.sort(key=lambda f: (-f.severity_score, f.rule_id))

    simulations: list[ImprovementSimulationResult] = []
    if include_simulations and panel is not None and findings:
        for finding in findings:
            simulations.append(simulate_for_finding(finding, panel, holdings, alpha=alpha))

    summary_metrics: dict[str, Any] = {
        "total_base_value_jpy": total_jpy,
        "n_holdings": n_holdings,
        "top1_symbol": top1_sym,
        "top1_weight": top1_w,
        "top3_weight": top3_w,
        "hhi": hhi,
        "usd_share": usd_share,
        "jpy_share": jpy_share,
        "sector_weights": dict(sector_weights),
        "top_sector": top_sector,
        "top_sector_weight": top_sector_weight,
        "classified_sector_weight": classified_weight,
        "unclassified_equity_weight": unclassified_equity_weight,
        "beta_nasdaq": beta_nasdaq,
        "beta_nikkei": beta_nikkei,
        "risk_contribution_defined": rc_defined,
        "max_rc_gap": max_rc_gap,
        "max_rc_gap_symbol": max_rc_gap_symbol,
        "high_correlation_pairs": high_corr_pairs,
    }

    return WeaknessDiagnosisReport(
        findings=tuple(findings),
        summary_metrics=summary_metrics,
        simulations=tuple(simulations),
        disclaimer=PAST_DATA_DISCLAIMER,
    )


def diagnosis_report_to_dict(report: WeaknessDiagnosisReport) -> dict[str, Any]:
    """Serialize `WeaknessDiagnosisReport` into a JSON-friendly dictionary."""
    return {
        "disclaimer": report.disclaimer,
        "summary_metrics": report.summary_metrics,
        "findings": [
            {
                "rule_id": f.rule_id,
                "category": f.category,
                "title": f.title,
                "severity_score": f.severity_score,
                "fact": f.fact,
                "interpretation": f.interpretation,
                "metrics": f.metrics,
                "simulation_key": f.simulation_key,
            }
            for f in report.findings
        ],
        "simulations": [
            {
                "simulation_id": s.simulation_id,
                "rule_id": s.rule_id,
                "label": s.label,
                "alpha": s.alpha,
                "baseline_var_jpy": s.baseline_var_jpy,
                "simulated_var_jpy": s.simulated_var_jpy,
                "delta_var_jpy": s.delta_var_jpy,
                "delta_var_rate": s.delta_var_rate,
                "baseline_es_jpy": s.baseline_es_jpy,
                "simulated_es_jpy": s.simulated_es_jpy,
                "delta_es_jpy": s.delta_es_jpy,
                "n_observations": s.n_observations,
                "start_date": s.start_date,
                "end_date": s.end_date,
                "weight_changes": {k: list(v) for k, v in s.weight_changes.items()},
                "assumptions": list(s.assumptions),
                "summary_text": s.summary_text,
                "disclaimer": s.disclaimer,
            }
            for s in report.simulations
        ],
    }


def render_weakness_diagnosis_markdown(
    report: WeaknessDiagnosisReport | Mapping[str, Any],
    *,
    heading_level: int = 2,
) -> str:
    """Render weakness findings (fact + interpretation) and VaR simulations as Markdown."""
    data = (
        diagnosis_report_to_dict(report)
        if isinstance(report, WeaknessDiagnosisReport)
        else dict(report)
    )
    hashes = "#" * max(1, min(4, int(heading_level)))
    sub_hashes = "#" * max(2, min(5, int(heading_level) + 1))

    lines: list[str] = [
        f"{hashes} ポートフォリオ弱点診断（過去データ範囲）",
        "",
        f"> {data.get('disclaimer', PAST_DATA_DISCLAIMER)}",
        "",
    ]
    findings = data.get("findings") or []
    if not findings:
        lines.append("- 設定されたしきい値を超える偏り項目は検出されませんでした。")
        lines.append("")
        return "\n".join(lines)

    for idx, f in enumerate(findings, start=1):
        lines.extend([
            f"{sub_hashes} {idx}. {f['title']}（{f['category']}）",
            "",
            f"- **事実**: {f['fact']}",
            f"- **解釈**: {f['interpretation']}",
            "",
        ])

    simulations = data.get("simulations") or []
    if simulations:
        lines.extend([
            f"{sub_hashes} 改善シミュレーション（もし条件を変えたら過去 1日 VaR はどう変わるか）",
            "",
            "| 対象項目 | 仮定条件 | 変更前 VaR | 変更後 VaR | 差額（変化率） |",
            "| --- | --- | ---: | ---: | ---: |",
        ])
        for s in simulations:
            lines.append(
                f"| `{s['rule_id']}` | {s['label']} | {_fmt_jpy(s['baseline_var_jpy'])} | "
                f"{_fmt_jpy(s['simulated_var_jpy'])} | "
                f"{_fmt_jpy(s['delta_var_jpy'], signed=True)}（{_fmt_pct(s['delta_var_rate'])}） |"
            )
        lines.append("")
    return "\n".join(lines)

