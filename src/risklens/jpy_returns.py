"""Stage 2 JPY-denominated daily return series construction (pure pandas/numpy).

Design rules:
- Zero `gs_quant` imports, zero network requests, no real holdings stored.
- Strictly aligns all required price series (including USD/JPY when US equity is held)
  on common non-NaN trading dates BEFORE computing returns (Stage 0 finding).
- Missing dates (e.g., JP vs US holiday mismatches) are NEVER filled with zero.
- Distinguishes hypothetical constant-weight backcast series (applying today's portfolio
  weights to past returns) from actual realized portfolio performance.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from risklens.shock import (
    AssetClass,
    DataMode,
    HoldingInput,
    InvalidHoldingError,
    MissingFxRateError,
)


class SeriesNature(str, Enum):
    """Explicitly distinguishes hypothetical constant-weight backcast from actual history."""

    HYPOTHETICAL_CONSTANT_WEIGHT = "hypothetical_constant_weight"


class ReturnDefinition(str, Enum):
    """Return compounding definition."""

    SIMPLE = "simple"
    LOG = "log"


@dataclass(frozen=True)
class AlignedJpyReturnPanel:
    """Aligned daily JPY return matrix and hypothetical portfolio loss series."""

    returns_df: pd.DataFrame          # per-holding daily JPY returns (decimals)
    local_returns_df: pd.DataFrame    # per-holding local-currency returns (decimals)
    fx_returns: Optional[pd.Series]   # daily USD/JPY returns (decimals)
    cross_term_df: pd.DataFrame       # per-holding r_local * r_FX (0 for JP/cash/log/hedged)
    portfolio_returns: pd.Series      # weighted sum of holding JPY returns (decimals)
    portfolio_pnl_jpy: pd.Series      # hypothetical daily PnL in JPY (+ = gain)
    portfolio_loss_jpy: pd.Series     # hypothetical daily loss in JPY (+ = loss)
    weights: dict[str, float]         # current portfolio weights (decimals, sum=1 when V0>0)
    base_values_jpy: dict[str, float] # current base JPY valuation per symbol
    total_base_value_jpy: float
    n_observations: int
    start_date: str
    end_date: str
    raw_calendar_days: int
    dropped_missing_days: int
    return_definition: ReturnDefinition
    fx_hedged: bool
    series_nature: SeriesNature
    series_nature_label: str
    history_source_label: str
    is_synthetic_history: bool
    warnings: tuple[str, ...]


def compute_single_returns(
    prices: pd.Series,
    return_definition: ReturnDefinition = ReturnDefinition.SIMPLE,
) -> pd.Series:
    """Compute 1-period returns from an already-aligned, positive price series."""
    if not isinstance(prices, pd.Series) or prices.empty:
        raise ValueError("price series must be a non-empty pandas Series")
    if not prices.index.is_monotonic_increasing:
        raise ValueError("price series index must be monotonic increasing")
    if prices.index.has_duplicates:
        raise ValueError("price series index must not contain duplicates")
    px = prices.astype("float64")
    if px.isna().any():
        raise ValueError("aligned price series must not contain NaN")
    if (px <= 0.0).any():
        raise ValueError("price series must contain strictly positive values")

    if return_definition == ReturnDefinition.SIMPLE:
        return (px / px.shift(1) - 1.0).iloc[1:]
    if return_definition == ReturnDefinition.LOG:
        return np.log(px / px.shift(1)).iloc[1:]
    raise ValueError(f"Unsupported return_definition: {return_definition!r}")


def compose_jpy_return_series(
    local_returns: pd.Series,
    fx_returns: Optional[pd.Series],
    asset_class: AssetClass,
    *,
    return_definition: ReturnDefinition = ReturnDefinition.SIMPLE,
    fx_hedged: bool = False,
) -> tuple[pd.Series, pd.Series]:
    """Compose JPY daily returns and cross-term series from aligned local and FX returns.

    Returns:
        (jpy_returns, cross_term) both as decimal Series on the same index.
    """
    if asset_class == AssetClass.JPY_CASH:
        zeros = pd.Series(0.0, index=local_returns.index, dtype="float64")
        return zeros, zeros.copy()

    if asset_class == AssetClass.JP_EQUITY or fx_hedged:
        zeros = pd.Series(0.0, index=local_returns.index, dtype="float64")
        return local_returns.astype("float64").copy(), zeros

    if asset_class == AssetClass.US_EQUITY:
        if fx_returns is None:
            raise MissingFxRateError(
                "米国株の円建てリターン計算には USD/JPY リターン系列が必要です（0で補完しません）。"
            )
        if not local_returns.index.equals(fx_returns.index):
            raise ValueError(
                "local_returns and fx_returns must be pre-aligned on identical dates"
            )
        if local_returns.isna().any() or fx_returns.isna().any():
            raise ValueError("returns must not contain NaN (missing values are never zero-filled)")

        loc = local_returns.astype("float64")
        fx = fx_returns.astype("float64")
        if return_definition == ReturnDefinition.SIMPLE:
            cross = loc * fx
            jpy = loc + fx + cross
            return jpy, cross
        if return_definition == ReturnDefinition.LOG:
            zeros = pd.Series(0.0, index=loc.index, dtype="float64")
            return loc + fx, zeros
        raise ValueError(f"Unsupported return_definition: {return_definition!r}")

    raise InvalidHoldingError(f"未対応の資産区分です: {asset_class!r}")


def build_jpy_return_panel(
    holdings: Sequence[HoldingInput],
    price_series_by_symbol: Mapping[str, pd.Series],
    *,
    usdjpy_spot: Optional[float],
    usdjpy_history: Optional[pd.Series],
    return_definition: ReturnDefinition = ReturnDefinition.SIMPLE,
    fx_hedged: bool = False,
    window_days: Optional[int] = None,
    history_source_label: str = "指定された日次価格系列",
    is_synthetic_history: bool = False,
    extra_warnings: Sequence[str] = (),
) -> AlignedJpyReturnPanel:
    """Build an aligned JPY return panel and hypothetical constant-weight portfolio series.

    Steps:
    1. Validate holdings and compute current base JPY valuations & weights.
    2. Collect all required non-cash price series (+ USD/JPY history when any US equity exists).
    3. Pre-align on the exact intersection of non-NaN dates (no zero-fill, no forward-fill).
    4. Compute 1-period returns on the aligned dates and compose JPY returns via
       r_JPY = r_local + r_FX + r_local * r_FX (simple) or r_local + r_FX (log).
    5. Optionally slice the trailing `window_days` return observations.
    6. Apply current constant weights w_i = V_i / V_0 to construct hypothetical daily returns/losses.
    """
    if not holdings:
        raise InvalidHoldingError("保有銘柄が1件も入力されていません。")

    has_us_equity = any(h.asset_class == AssetClass.US_EQUITY for h in holdings)
    if has_us_equity:
        if usdjpy_spot is None or not np.isfinite(usdjpy_spot) or usdjpy_spot <= 0.0:
            raise MissingFxRateError(
                "USD/JPY 基準レートが未入力（または0以下）のため円建てリターン・リスクを算出できません（0で補完しません）。"
            )
        if usdjpy_history is None or usdjpy_history.empty:
            raise MissingFxRateError(
                "USD/JPY 過去価格系列が欠損しているため米国株の円建てリターンを構築できません（0で補完しません）。"
            )

    # Compute base JPY values per holding
    symbols: list[str] = []
    base_values_jpy: dict[str, float] = {}
    for idx, h in enumerate(holdings, start=1):
        sym = h.symbol.strip() if h.symbol and h.symbol.strip() else f"ITEM-{idx}"
        if sym in base_values_jpy:
            sym = f"{sym}#{idx}"
        if not np.isfinite(h.market_value_native) or h.market_value_native < 0.0:
            raise InvalidHoldingError(f"{h.name or sym} の評価額が不正です。")
        if h.asset_class == AssetClass.US_EQUITY:
            assert usdjpy_spot is not None
            base_jpy = float(h.market_value_native) * float(usdjpy_spot)
        else:
            base_jpy = float(h.market_value_native)
        symbols.append(sym)
        base_values_jpy[sym] = base_jpy

    total_base_jpy = float(sum(base_values_jpy.values()))
    weights: dict[str, float] = {
        sym: (base_values_jpy[sym] / total_base_jpy if total_base_jpy > 0.0 else 0.0)
        for sym in symbols
    }

    # Gather price series that need calendar alignment
    series_map: dict[str, pd.Series] = {}
    for sym, h in zip(symbols, holdings):
        if h.asset_class == AssetClass.JPY_CASH:
            continue
        raw_px = price_series_by_symbol.get(sym)
        if raw_px is None:
            raw_px = price_series_by_symbol.get(h.symbol)
        if raw_px is None or raw_px.empty:
            raise ValueError(f"{h.name or sym} の価格系列が見つかりません。")
        s = raw_px.astype("float64")
        if s.index.has_duplicates:
            raise ValueError(f"{h.name or sym} の価格系列に重複日付があります。")
        series_map[sym] = s.sort_index()

    fx_key = "__USDJPY__"
    if has_us_equity and usdjpy_history is not None:
        fx_s = usdjpy_history.astype("float64")
        if fx_s.index.has_duplicates:
            raise ValueError("USD/JPY 価格系列に重複日付があります。")
        series_map[fx_key] = fx_s.sort_index()

    # Handle cash-only portfolio: borrow calendar from usdjpy_history or fallback reference series
    if not series_map:
        ref_series: Optional[pd.Series] = None
        if usdjpy_history is not None and not usdjpy_history.empty:
            ref_series = usdjpy_history.dropna().sort_index()
        elif price_series_by_symbol:
            first_s = next(iter(price_series_by_symbol.values()))
            ref_series = first_s.dropna().sort_index()
        if ref_series is None or len(ref_series) < 2:
            raise ValueError("円現金のみの場合も対象期間を示す基準日付系列（2日以上）が必要です。")
        raw_days = len(ref_series)
        aligned_dates = ref_series.index
        dropped_days = 0
        return_dates = aligned_dates[1:]
        fx_ret: Optional[pd.Series] = None
        local_cols = {sym: pd.Series(0.0, index=return_dates, dtype="float64") for sym in symbols}
        jpy_cols = {sym: pd.Series(0.0, index=return_dates, dtype="float64") for sym in symbols}
        cross_cols = {sym: pd.Series(0.0, index=return_dates, dtype="float64") for sym in symbols}
    else:
        # Strict common-date pre-alignment (union calendar count recorded to show dropped asymmetric holidays)
        union_df = pd.concat(series_map, axis=1, join="outer").sort_index()
        raw_days = len(union_df)
        aligned_df = union_df.dropna(how="any")
        dropped_days = raw_days - len(aligned_df)

        if len(aligned_df) < 2:
            raise ValueError(
                f"共通非欠損日が {len(aligned_df)} 日しかなく、日次リターンを計算できません（欠損は0で補完しません）。"
            )

        fx_ret = (
            compute_single_returns(aligned_df[fx_key], return_definition)
            if fx_key in aligned_df.columns
            else None
        )
        return_dates = aligned_df.index[1:]
        local_cols = {}
        jpy_cols = {}
        cross_cols = {}

        for sym, h in zip(symbols, holdings):
            if h.asset_class == AssetClass.JPY_CASH:
                zeros = pd.Series(0.0, index=return_dates, dtype="float64")
                local_cols[sym] = zeros
                jpy_cols[sym] = zeros.copy()
                cross_cols[sym] = zeros.copy()
            else:
                loc_r = compute_single_returns(aligned_df[sym], return_definition)
                jpy_r, cross_r = compose_jpy_return_series(
                    loc_r,
                    fx_ret,
                    h.asset_class,
                    return_definition=return_definition,
                    fx_hedged=fx_hedged,
                )
                local_cols[sym] = loc_r
                jpy_cols[sym] = jpy_r
                cross_cols[sym] = cross_r

    local_df = pd.DataFrame(local_cols, index=return_dates)[symbols]
    returns_df = pd.DataFrame(jpy_cols, index=return_dates)[symbols]
    cross_df = pd.DataFrame(cross_cols, index=return_dates)[symbols]

    warnings_list: list[str] = list(extra_warnings)
    if window_days is not None:
        if window_days <= 0:
            raise ValueError(f"window_days must be positive, got {window_days}")
        if len(returns_df) > window_days:
            returns_df = returns_df.iloc[-window_days:]
            local_df = local_df.iloc[-window_days:]
            cross_df = cross_df.iloc[-window_days:]
            if fx_ret is not None:
                fx_ret = fx_ret.iloc[-window_days:]
        elif len(returns_df) < window_days:
            warnings_list.append(
                f"指定窓 {window_days} 日に対し利用可能な共通観測数は {len(returns_df)} 日のため、利用可能な全 {len(returns_df)} 日で算出しています。"
            )

    w_vec = np.array([weights[sym] for sym in symbols], dtype="float64")
    port_ret_vals = np.sum(returns_df.to_numpy(dtype="float64") * w_vec[None, :], axis=1)
    portfolio_returns = pd.Series(port_ret_vals, index=returns_df.index, name="portfolio_return_jpy")
    portfolio_pnl_jpy = (portfolio_returns * total_base_jpy).rename("portfolio_pnl_jpy")
    portfolio_loss_jpy = (-portfolio_pnl_jpy).rename("portfolio_loss_jpy")

    start_date_str = pd.Timestamp(returns_df.index[0]).strftime("%Y-%m-%d")
    end_date_str = pd.Timestamp(returns_df.index[-1]).strftime("%Y-%m-%d")

    return AlignedJpyReturnPanel(
        returns_df=returns_df,
        local_returns_df=local_df,
        fx_returns=fx_ret,
        cross_term_df=cross_df,
        portfolio_returns=portfolio_returns,
        portfolio_pnl_jpy=portfolio_pnl_jpy,
        portfolio_loss_jpy=portfolio_loss_jpy,
        weights=weights,
        base_values_jpy=base_values_jpy,
        total_base_value_jpy=total_base_jpy,
        n_observations=len(returns_df),
        start_date=start_date_str,
        end_date=end_date_str,
        raw_calendar_days=raw_days,
        dropped_missing_days=dropped_days,
        return_definition=return_definition,
        fx_hedged=fx_hedged,
        series_nature=SeriesNature.HYPOTHETICAL_CONSTANT_WEIGHT,
        series_nature_label="現在の保有比率を過去に当てた仮想損益系列（過去の実績口座損益ではありません）",
        history_source_label=history_source_label,
        is_synthetic_history=is_synthetic_history,
        warnings=tuple(warnings_list),
    )


def _cholesky_factor(cov: np.ndarray, *, jitter: float = 1e-12) -> np.ndarray:
    """Compute a unique lower-triangular Cholesky factor L such that L @ L.T ≈ cov.

    Using Cholesky decomposition instead of `rng.multivariate_normal(..., method='svd')`
    avoids SVD sign-ambiguity differences across BLAS/LAPACK backends (e.g., macOS
    Accelerate vs Linux OpenBLAS). If a positive semi-definite covariance matrix fails
    exact Cholesky factorization, a tiny diagonal jitter is added as a fallback.
    """
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        # Fallback for positive semi-definite matrices: add tiny diagonal jitter so
        # Cholesky factorization succeeds deterministically without falling back to SVD.
        eye = np.eye(cov.shape[0], dtype="float64")
        for scale in (1.0, 10.0, 100.0, 1000.0):
            try:
                return np.linalg.cholesky(cov + (jitter * scale) * eye)
            except np.linalg.LinAlgError:
                continue
        raise


def generate_demo_price_history(
    *,
    end_date: str = "2026-12-25",
    raw_business_days: int = 261,
    seed: int = 20261227,
) -> tuple[dict[str, pd.Series], pd.Series]:
    """Generate deterministic synthetic daily price history for the Stage 1 demo holdings.

    Includes realistic asymmetric JP-only (5 days) and US-only (5 days) holidays so that
    strict common-date pre-alignment drops 10 asymmetric missing days (never zero-filled)
    and yields exactly 251 aligned price dates = 250 daily return observations.
    Also injects a realistic moderate volatility increase near the end of the sample so
    EWMA vs equal-weight sensitivity differences are clearly observable.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=end_date, periods=raw_business_days)

    # Correlated daily log-return drivers: [global_eq, us_growth, jp_factor, fx]
    # Covariance induces realistic positive equity correlation and moderate USD/JPY correlation.
    cov = np.array(
        [
            [0.0095**2, 0.35 * 0.0095 * 0.0080, 0.25 * 0.0095 * 0.0075, 0.30 * 0.0095 * 0.0065],
            [0.35 * 0.0095 * 0.0080, 0.0080**2, 0.0, 0.10 * 0.0080 * 0.0065],
            [0.25 * 0.0095 * 0.0075, 0.0, 0.0075**2, 0.20 * 0.0075 * 0.0065],
            [0.30 * 0.0095 * 0.0065, 0.10 * 0.0080 * 0.0065, 0.20 * 0.0075 * 0.0065, 0.0065**2],
        ]
    )
    mean = np.array([0.00025, 0.00010, 0.00010, 0.00002])
    chol = _cholesky_factor(cov)
    z = rng.standard_normal(size=(raw_business_days, len(mean)))
    # Equivalent to `mean + z @ chol.T`, using einsum to avoid spurious Accelerate BLAS matmul warnings.
    shocks = mean + np.einsum("ij,kj->ik", z, chol)

    # Mild late-sample volatility regime pickup (last 35 business days) for EWMA sensitivity clarity
    regime_scale = np.ones(raw_business_days)
    regime_scale[-35:] = 1.30
    shocks = shocks * regime_scale[:, None]

    g_eq = shocks[:, 0]
    us_b_idio = shocks[:, 1]
    jp_a_idio = shocks[:, 2]
    fx_r = shocks[:, 3]
    us_a_idio = rng.normal(0.0, 0.0055, size=raw_business_days) * regime_scale
    jp_b_idio = rng.normal(0.0, 0.0060, size=raw_business_days) * regime_scale

    us_a_ret = 1.05 * g_eq + us_a_idio
    us_b_ret = 1.25 * g_eq + us_b_idio
    jp_a_ret = 0.70 * g_eq + jp_a_idio
    jp_b_ret = 0.45 * g_eq + jp_b_idio

    def _to_price(log_r: np.ndarray, init: float, name: str) -> pd.Series:
        cum = np.concatenate([[0.0], np.cumsum(log_r[1:])])
        return pd.Series(init * np.exp(cum), index=dates, name=name, dtype="float64")

    us_a = _to_price(us_a_ret, 250.0, "DEMO-US-A")
    us_b = _to_price(us_b_ret, 150.0, "DEMO-US-B")
    jp_a = _to_price(jp_a_ret, 2500.0, "DEMO-JP-A")
    jp_b = _to_price(jp_b_ret, 1500.0, "DEMO-JP-B")
    usdjpy = _to_price(fx_r, 150.0, "USDJPY")

    # Inject 5 JP-only holidays and 5 US-only holidays (disjoint, interior dates)
    jp_holidays = [18, 62, 115, 168, 220]
    us_holidays = [25, 74, 130, 185, 232]
    jp_a.iloc[jp_holidays] = np.nan
    jp_b.iloc[jp_holidays] = np.nan
    us_a.iloc[us_holidays] = np.nan
    us_b.iloc[us_holidays] = np.nan

    price_dict = {
        "DEMO-US-A": us_a,
        "DEMO-US-B": us_b,
        "DEMO-JP-A": jp_a,
        "DEMO-JP-B": jp_b,
    }
    return price_dict, usdjpy


def resolve_synthetic_history_for_holdings(
    holdings: Sequence[HoldingInput],
    data_mode: DataMode,
) -> tuple[dict[str, pd.Series], pd.Series, str, tuple[str, ...]]:
    """Map holdings to synthetic demo price histories (or asset-class proxies in local mode).

    In local mode without user-supplied historical market data, explicitly emits a warning
    so synthetic proxy series are never mistaken for real ticker-specific market history.
    """
    demo_prices, demo_usdjpy = generate_demo_price_history()
    us_proxies = [demo_prices["DEMO-US-A"], demo_prices["DEMO-US-B"]]
    jp_proxies = [demo_prices["DEMO-JP-A"], demo_prices["DEMO-JP-B"]]

    mapped: dict[str, pd.Series] = {}
    us_proxy_idx = 0
    jp_proxy_idx = 0
    used_proxy = False
    warnings_list: list[str] = []

    for idx, h in enumerate(holdings, start=1):
        sym = h.symbol.strip() if h.symbol and h.symbol.strip() else f"ITEM-{idx}"
        if sym in mapped:
            sym = f"{sym}#{idx}"
        if h.asset_class == AssetClass.JPY_CASH:
            continue
        if sym in demo_prices:
            mapped[sym] = demo_prices[sym]
        elif h.asset_class == AssetClass.US_EQUITY:
            mapped[sym] = us_proxies[us_proxy_idx % len(us_proxies)].rename(sym)
            us_proxy_idx += 1
            used_proxy = True
        elif h.asset_class == AssetClass.JP_EQUITY:
            mapped[sym] = jp_proxies[jp_proxy_idx % len(jp_proxies)].rename(sym)
            jp_proxy_idx += 1
            used_proxy = True

    if data_mode == DataMode.DEMO and not used_proxy:
        source_label = "合成デモ日次価格系列（架空の250営業日・日米祝日10日を事前除外・0埋めなし）"
    else:
        source_label = "合成プロキシ日次価格系列（ローカル入力銘柄の資産区分に割り当て・実市場データではありません）"
        warnings_list.append(
            "ローカル入力モードでは個別銘柄の実市場価格履歴を未取得のため、資産区分別の合成プロキシ系列で参考試算しています（実市場データ・実績ではありません）。"
        )

    return mapped, demo_usdjpy, source_label, tuple(warnings_list)
