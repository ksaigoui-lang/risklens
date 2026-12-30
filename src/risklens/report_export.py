"""In-memory Markdown report generator for RiskLens risk analysis & allocation comparison.

Design rules:
- Zero `gs_quant` imports, zero network calls, and NEVER writes files into the repository.
- When real local holdings are present (`is_demo == False`), embeds an explicit local-only
  storage warning so users do not commit personal holdings into public git repositories.
- Reports only historical/hypothetical metrics and explicit assumptions (no forecasts or advice).
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np

from risklens.client_profiles import PAST_DATA_DISCLAIMER
from risklens.jpy_returns import AlignedJpyReturnPanel


def compute_holding_portfolio_betas(
    panel: AlignedJpyReturnPanel,
    *,
    variance_zero_tol: float = 1e-24,
) -> dict[str, Optional[float]]:
    """Compute sample portfolio beta `Cov(r_i, r_p) / Var(r_p)` (ddof=1) for each holding.

    Identity:
        - `sum_i w_i * beta_i == 1.0` whenever portfolio variance > 0
        - `risk_contribution_share_i == w_i * beta_i` identically
    Returns `None` for all holdings if sample size < 2 or portfolio variance is effectively zero.
    """
    cols = list(panel.returns_df.columns)
    n_obs = panel.n_observations
    if n_obs < 2:
        return {sym: None for sym in cols}

    ret_mat = panel.returns_df.to_numpy(dtype="float64")
    port_ret = panel.portfolio_returns.to_numpy(dtype="float64")
    port_var = float(np.var(port_ret, ddof=1))
    asset_vars = np.var(ret_mat, axis=0, ddof=1)
    max_asset_var = float(np.max(asset_vars)) if asset_vars.size > 0 else 0.0
    eff_tol = max(variance_zero_tol, 1e-14 * max_asset_var)

    if not np.isfinite(port_var) or port_var <= eff_tol:
        return {sym: None for sym in cols}

    p_centered = port_ret - float(np.mean(port_ret))
    betas: dict[str, Optional[float]] = {}
    for idx, sym in enumerate(cols):
        r_i = ret_mat[:, idx]
        if float(np.max(r_i) - np.min(r_i)) == 0.0:
            betas[sym] = 0.0
            continue
        r_centered = r_i - float(np.mean(r_i))
        cov_ip = float(np.dot(r_centered, p_centered) / float(n_obs - 1))
        betas[sym] = cov_ip / port_var
    return betas


def _fmt_jpy(val: Any, *, signed: bool = False) -> str:
    if val is None or not np.isfinite(float(val)):
        return "—"
    rounded = round(float(val))
    if signed and rounded > 0:
        return f"+{rounded:,}円"
    return f"{rounded:,}円"


def _fmt_pct(val: Any, *, signed: bool = False, digits: int = 2) -> str:
    if val is None or not np.isfinite(float(val)):
        return "—"
    pct = float(val) * 100.0
    if signed and pct > 1e-12:
        return f"+{pct:.{digits}f}%"
    return f"{pct:.{digits}f}%"


def _fmt_num(val: Any, *, digits: int = 2) -> str:
    if val is None or not np.isfinite(float(val)):
        return "未定義"
    return f"{float(val):.{digits}f}"


def render_risk_report_markdown(
    shock_dict: Mapping[str, Any],
    historical_risk_dict: Mapping[str, Any],
    *,
    compound_stress_dict: Optional[Mapping[str, Any]] = None,
    backtest_dict: Optional[Mapping[str, Any]] = None,
    holding_betas: Optional[Mapping[str, Optional[float]]] = None,
    customer_name: Optional[str] = None,
    include_customer_name: bool = False,
    client_memo: Optional[str] = None,
    weakness_diagnosis_dict: Optional[Mapping[str, Any]] = None,
) -> str:
    """Render current shock + historical VaR/ES + risk contribution + beta + assumptions to Markdown."""
    is_demo = bool(shock_dict.get("is_demo", True))
    summary = shock_dict["summary"]
    scenario = shock_dict["scenario"]
    meta = historical_risk_dict["series_meta"]
    v95 = historical_risk_dict["var_es_95"]
    v99 = historical_risk_dict["var_es_99"]
    mdd = historical_risk_dict["max_drawdown"]
    rc = historical_risk_dict["risk_contribution"]

    clean_customer_name = (
        customer_name.strip()
        if include_customer_name and isinstance(customer_name, str) and customer_name.strip()
        else None
    )
    clean_memo = (
        " ".join(client_memo.strip().splitlines())
        if isinstance(client_memo, str) and client_memo.strip()
        else None
    )

    title = (
        f"# RiskLens リスク分析レポート（{clean_customer_name}）"
        if clean_customer_name is not None
        else "# RiskLens リスク分析レポート"
    )
    lines: list[str] = [
        title,
        "",
    ]
    if is_demo:
        lines.append(
            "> **データ区分: 合成デモデータ（架空）** — 実保有・口座実績ではありません。"
            "過去データおよび仮定シナリオの可視化であり、将来の予測や投資推奨ではありません。"
            f"{PAST_DATA_DISCLAIMER}"
        )
    else:
        lines.append(
            "> **取り扱い注意（ローカル保存専用・実保有データ）** — 本ファイルにはローカル入力の保有情報が含まれます。"
            "手元のローカル環境でのみ保管し、公開リポジトリ（git）には絶対に含めないでください。"
            "過去データおよび仮定シナリオの可視化であり、将来の予測や投資推奨ではありません。"
            f"{PAST_DATA_DISCLAIMER}"
        )
    lines.append("")

    # 1. Assumptions & Metadata
    usdjpy_str = f"{float(shock_dict['usdjpy']):.2f} 円/USD" if shock_dict.get("usdjpy") is not None else "不要（米国株なし）"
    section1_lines = [
        "## 1. 前提条件・評価基準",
        "",
        f"- **データ区分**: {'合成デモデータ' if is_demo else 'ローカル入力（実保有）'}",
    ]
    if clean_customer_name is not None:
        section1_lines.append(f"- **対象顧客**: {clean_customer_name}")
    if clean_memo is not None:
        section1_lines.append(f"- **顧客メモ**: {clean_memo}")
    section1_lines.extend([
        f"- **評価日時**: {shock_dict.get('valuation_as_of', '—')}",
        f"- **基準評価総額**: {_fmt_jpy(summary.get('total_base_value_jpy'))}",
        f"- **基準 USD/JPY レート**: {usdjpy_str}",
        f"- **過去履歴期間**: {meta.get('start_date')} 〜 {meta.get('end_date')}（共通 {meta.get('n_observations')} 営業日・非対称欠損 {meta.get('dropped_missing_days')} 日除外・0埋めなし）",
        f"- **過去履歴ソース**: {meta.get('history_source_label', '—')}",
        "- **無リスク金利・制約**: 過去 VaR/ES は定数ウェイト・為替ヘッジなし・年率換算 252 日・無リスク金利 0% 基準",
        "",
    ])
    lines.extend(section1_lines)

    # 2. Shock Scenario (Stage 1)
    lines.extend([
        "## 2. ショック試算結果（仮定シナリオ）",
        "",
        f"- **シナリオ**: {scenario.get('label', 'カスタム')}（米株 {_fmt_pct(scenario.get('us_equity_shock'), signed=True)} / 国内株 {_fmt_pct(scenario.get('jp_equity_shock'), signed=True)} / USD/JPY {_fmt_pct(scenario.get('fx_shock'), signed=True)}）",
        f"- **試算損益合計**: **{_fmt_jpy(summary.get('total_pnl_jpy'), signed=True)}**（{_fmt_pct(summary.get('total_return_jpy'), signed=True)}、ショック後総額 {_fmt_jpy(summary.get('total_post_shock_value_jpy'))}）",
        f"- **3要因分解**: 現地株 {_fmt_jpy(summary.get('total_local_equity_pnl_jpy'), signed=True)} ／ 為替 {_fmt_jpy(summary.get('total_fx_pnl_jpy'), signed=True)} ／ 交差項 {_fmt_jpy(summary.get('total_cross_term_pnl_jpy'), signed=True)}",
        "",
        "| 銘柄 | 区分 | 基準評価額 | 現地株要因 | 為替要因 | 交差項 | 合計損益 | 変化率 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for h in shock_dict.get("holdings", []):
        lines.append(
            f"| {h['name']} (`{h['symbol']}`) | {h['asset_class']} | {_fmt_jpy(h['base_value_jpy'])} | "
            f"{_fmt_jpy(h['local_equity_pnl_jpy'], signed=True)} | {_fmt_jpy(h['fx_pnl_jpy'], signed=True)} | "
            f"{_fmt_jpy(h['cross_term_pnl_jpy'], signed=True)} | {_fmt_jpy(h['total_pnl_jpy'], signed=True)} | "
            f"{_fmt_pct(h['total_return_jpy'], signed=True)} |"
        )
    lines.append("")

    # 3. Compound Stress (if present)
    if compound_stress_dict:
        cs_sc = compound_stress_dict["scenario"]
        cs_sum = compound_stress_dict["summary"]
        lines.extend([
            "## 3. 拡張複合ストレステスト（金利・為替・株）",
            "",
            f"- **シナリオ**: {cs_sc.get('label')}（金利 {_fmt_pct(cs_sc.get('interest_rate_shock'), signed=True)}pt / USD/JPY {_fmt_pct(cs_sc.get('fx_shock'), signed=True)} / 米株 {_fmt_pct(cs_sc.get('us_equity_shock'), signed=True)} / 国内株 {_fmt_pct(cs_sc.get('jp_equity_shock'), signed=True)}）",
            f"- **複合試算損益合計**: **{_fmt_jpy(cs_sum.get('total_pnl_jpy'), signed=True)}**（{_fmt_pct(cs_sum.get('total_return_jpy'), signed=True)}）",
            f"- **4要因分解**: 株式 {_fmt_jpy(cs_sum.get('total_equity_pnl_jpy'), signed=True)} ／ 金利 {_fmt_jpy(cs_sum.get('total_rate_pnl_jpy'), signed=True)} ／ 為替 {_fmt_jpy(cs_sum.get('total_fx_pnl_jpy'), signed=True)} ／ 交差項 {_fmt_jpy(cs_sum.get('total_cross_term_pnl_jpy'), signed=True)}",
            "",
        ])

    # 4. Historical VaR / ES / Max Drawdown
    lines.extend([
        "## 4. 1日ヒストリカル VaR・ES・最大ドローダウン",
        "",
        "| 指標 | 金額（円・損失を正） | 基準総額比 | 備考 |",
        "| --- | ---: | ---: | --- |",
        f"| 1日 95% VaR | {_fmt_jpy(v95.get('var_jpy'))} | {_fmt_pct(v95.get('var_rate'))} | 観測 {v95.get('n_observations')} 日 |",
        f"| 1日 95% ES | {_fmt_jpy(v95.get('es_jpy'))} | {_fmt_pct(v95.get('es_rate'))} | 最悪 {v95.get('tail_obs_count'):.1f} 件相当平均 |",
        f"| 1日 99% VaR（参考） | {_fmt_jpy(v99.get('var_jpy'))} | {_fmt_pct(v99.get('var_rate'))} | {'サンプル薄注意' if v99.get('is_thin_sample') else '参考値'} |",
        f"| 1日 99% ES（参考） | {_fmt_jpy(v99.get('es_jpy'))} | {_fmt_pct(v99.get('es_rate'))} | 最悪 {v99.get('tail_obs_count'):.1f} 件相当平均 |",
        f"| 期間最大ドローダウン | {_fmt_jpy(-(mdd.get('full_period_mdd_jpy_approx') or 0.0))} | {_fmt_pct(mdd.get('full_period_mdd_rate'))} | {mdd.get('full_peak_date')} → {mdd.get('full_trough_date')} |",
        "",
    ])

    # 5. Risk Contribution & Portfolio Beta
    port_vol_str = (
        f"全体1日ボラ {_fmt_jpy(rc.get('portfolio_vol_daily_jpy'))}（年率 {_fmt_pct(rc.get('portfolio_vol_annualized'))}）"
        if rc.get("is_defined")
        else f"未定義（{rc.get('undefined_reason', '全体分散ゼロ')}）"
    )
    lines.extend([
        "## 5. 銘柄別 リスク寄与度・対ポートフォリオ Beta（β）",
        "",
        f"- **ポートフォリオ全体ボラティリティ**: {port_vol_str}",
        "- **Beta 定義**: 各銘柄の円建て日次リターンとポートフォリオ全体リターンとの標本回帰傾き `Cov(r_i, r_p) / Var(r_p)`（`ddof=1`、加重平均 `Σ w_i β_i = 1.00`、リスク寄与率 `= w_i β_i`）",
        "",
        "| 銘柄 | 保有比率 | リスク寄与率 | 1日寄与ボラ | 対PF Beta (β) | リスク順位 | ショック損失順位 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for h in rc.get("holdings", []):
        sym = h["symbol"]
        beta_val = holding_betas.get(sym) if holding_betas is not None else h.get("portfolio_beta")
        share_str = "未定義" if h.get("risk_contribution_share") is None else _fmt_pct(h["risk_contribution_share"])
        comp_str = "未定義" if h.get("component_vol_daily_jpy") is None else _fmt_jpy(h["component_vol_daily_jpy"])
        r_rank = "未定義" if h.get("risk_rank") is None else f"{h['risk_rank']}位"
        s_rank = "—" if h.get("shock_loss_rank") is None else f"{h['shock_loss_rank']}位"
        lines.append(
            f"| {h['name']} (`{sym}`) | {_fmt_pct(h['weight'])} | {share_str} | "
            f"{comp_str} | {_fmt_num(beta_val, digits=3)} | {r_rank} | {s_rank} |"
        )
    lines.append("")

    # 6. Backtest summary (optional)
    if backtest_dict and backtest_dict.get("is_available"):
        eq = backtest_dict["equal_stats"]
        lines.extend([
            "## 6. VaR バックテスト概要（アウトオブサンプル）",
            "",
            f"- **検証期間**: {backtest_dict['eval_start_date']} 〜 {backtest_dict['eval_end_date']}（{backtest_dict['evaluation_days']} 営業日・事前推定窓 {backtest_dict['estimation_window']} 日）",
            f"- **等重み 95% VaR 実績カバー率**: {_fmt_pct(eq['empirical_coverage_rate'])}（超過 {eq['exceedance_count']} 回 / 期待 {eq['expected_exceedances']:.1f} 回、Kupiec p値 = {eq['kupiec_p_value']:.3f}）",
            "",
        ])

    # 7. Assumptions & Exclusions
    lines.extend([
        "## 7. 計算仮定・除外要因・限界",
        "",
    ])
    for item in shock_dict.get("assumptions", []):
        lines.append(f"- [仮定] {item}")
    for item in shock_dict.get("excluded_factors", []):
        lines.append(f"- [除外] {item}")
    lines.append("")

    # 8. Weakness diagnosis & what-if simulations (optional)
    if weakness_diagnosis_dict:
        lines.extend([
            "## 8. ポートフォリオ弱点診断と改善シミュレーション（過去データ範囲）",
            "",
        ])
        diag_findings = weakness_diagnosis_dict.get("findings") or []
        if not diag_findings:
            lines.append("- 設定しきい値を超える偏り項目は検出されませんでした。")
            lines.append("")
        else:
            for idx, f in enumerate(diag_findings, start=1):
                lines.append(
                    f"- **{idx}. {f['title']}（{f['category']}）** — 事実: {f['fact']} ／ 解釈: {f['interpretation']}"
                )
            lines.append("")
            diag_sims = weakness_diagnosis_dict.get("simulations") or []
            if diag_sims:
                lines.extend([
                    "| 対象ルール | 仮想変更条件 | 変更前 95% VaR | 変更後 95% VaR | VaR 変化 |",
                    "| --- | --- | ---: | ---: | ---: |",
                ])
                for s in diag_sims:
                    lines.append(
                        f"| `{s['rule_id']}` | {s['label']} | {_fmt_jpy(s['baseline_var_jpy'])} | "
                        f"{_fmt_jpy(s['simulated_var_jpy'])} | "
                        f"{_fmt_jpy(s['delta_var_jpy'], signed=True)}（{_fmt_pct(s['delta_var_rate'], signed=True, digits=1)}） |"
                    )
                lines.append("")

    return "\n".join(lines)


def render_optimization_report_markdown(
    opt_dict: Mapping[str, Any],
    *,
    customer_name: Optional[str] = None,
    include_customer_name: bool = False,
) -> str:
    """Render allocation comparison screen metrics and assumptions into Markdown."""
    a = opt_dict.get("assumptions", {})
    rf = opt_dict.get("risk_free", {})
    labels = opt_dict.get("asset_labels") or opt_dict.get("assets") or []
    plan_defs = [
        ("minimum", "最小分散"),
        ("sharpe", "最大シャープ"),
        ("parity", opt_dict.get("parity_label", "リスクパリティ")),
        ("equal", "等ウェイト"),
    ]
    if opt_dict.get("include_current"):
        plan_defs.append(("current", "現在（仮）"))

    clean_customer_name = (
        customer_name.strip()
        if include_customer_name and isinstance(customer_name, str) and customer_name.strip()
        else None
    )
    title = (
        f"# RiskLens 仮想ポートフォリオ配分比較レポート（{clean_customer_name}）"
        if clean_customer_name is not None
        else "# RiskLens 仮想ポートフォリオ配分比較レポート"
    )

    lines = [
        title,
        "",
        f"> **仮想試算（実保有なし）** — 過去データに基づく可視化であり、将来のリターン予測や投資推奨ではありません。{PAST_DATA_DISCLAIMER}",
        "",
        "## 1. 前提条件",
        "",
    ]
    if clean_customer_name is not None:
        lines.append(f"- **対象顧客**: {clean_customer_name}")
    lines.extend([
        f"- **データ区分**: {opt_dict.get('mode_label')}（{opt_dict.get('source_label')}）",
        f"- **推定期間**: {opt_dict.get('start')} 〜 {opt_dict.get('end')}（共通 {opt_dict.get('n_observations')} 営業日・欠損除外 {opt_dict.get('dropped_missing_days')} 日）",
        f"- **年率換算・元本**: {a.get('annualization_factor', 252)} 日・仮想元本 {_fmt_jpy(a.get('base_jpy', 1_000_000))}（為替ヘッジなし）",
        f"- **無リスク金利**: 0.00%（最適化基準）および {rf.get('source_label', '0.00%')}",
        f"- **制約**: {a.get('constraints', '空売りなし・合計100%')}",
        "",
        "## 2. 配分比率（%）",
        "",
        "| 配分案 | " + " | ".join(str(lbl) for lbl in labels) + " | 上限到達銘柄 |",
        "| --- | " + " | ".join(["---:"] * len(labels)) + " | --- |",
    ])
    for key, label in plan_defs:
        p = opt_dict[key]
        w_cells = [
            f"{w * 100:.1f}%{'(上限)' if (p.get('cap_binding') and p['cap_binding'][i]) else ''}"
            for i, w in enumerate(p["weights"])
        ]
        hits = "・".join(p.get("binding_assets") or []) or "なし"
        lines.append(f"| {label} | " + " | ".join(w_cells) + f" | {hits} |")

    rf_col = (
        "シャープ (0%代替)"
        if rf.get("is_fallback")
        else f"シャープ ({rf.get('code', 'RF')} {float(rf.get('rate_percent', 0.0)):.2f}%)"
    )
    lines.extend([
        "",
        "## 3. 日次損失額と年率指標",
        "",
        f"| 配分案 | 年率平均 | 年率ボラ | シャープ (0%) | {rf_col} | 95% VaR | 95% ES |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for key, label in plan_defs:
        p = opt_dict[key]
        lines.append(
            f"| {label} | {_fmt_pct(p['return'], digits=1)} | {_fmt_pct(p['volatility'], digits=1)} | "
            f"{_fmt_num(p.get('sharpe_rf0'))} | {_fmt_num(p.get('sharpe_rf_market'))} | "
            f"{_fmt_jpy(p['var'])} | {_fmt_jpy(p['es'])} |"
        )
    lines.append("")
    return "\n".join(lines)
