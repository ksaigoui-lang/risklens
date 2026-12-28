"""Christoffersen coverage. Run as a module and redirect stdout to a local HTML file."""
import math
from operator import index

from risklens.backtest import compute_kupiec_pof_test, run_historical_var_backtest


def _ll(a, b):
    # Maximized binomial log likelihood, including empty rows (0 log 0 = 0).
    return sum(n * math.log(n / (a+b)) for n in (a, b) if n)


def coverage(hits, confidence=.95):
    """Kupiec uses all T days. Independence conditions on day one (T-1 transitions)."""
    try:
        values = [index(x) for x in hits]
    except TypeError as exc:
        raise ValueError("binary indicators required") from exc
    if len(values) < 2 or not set(values) <= {0, 1}:
        raise ValueError("need at least two binary indicators")
    counts = [0]*4
    for x, y in zip(values, values[1:]):
        counts[2*x + y] += 1
    a, b, c, d = counts
    uc, p_uc = compute_kupiec_pof_test(len(values), sum(values), confidence)
    ind = max(0., 2 * (_ll(a, b) + _ll(c, d) - _ll(a+c, b+d)))
    cc = uc + ind
    return dict(transitions=counts, lr_uc=uc, p_uc=p_uc, lr_ind=ind,
                p_ind=math.erfc(math.sqrt(ind/2)), lr_cc=cc, p_cc=math.exp(-cc/2),
                sparse=min(counts) < 5)


def backtest_coverage(panel, holdings, window=60, confidence=.95):
    report = run_historical_var_backtest(panel, holdings, estimation_window=window,
                                         confidence_level=confidence, top_shock_count=panel.n_observations)
    if not report.is_available:
        raise ValueError(report.unavailable_reason)
    rows = sorted(report.worst_shock_days, key=lambda r: r.date)
    return {"equal": coverage([r.is_exceedance for r in rows], confidence),
            "ewma": coverage([r.is_ewma_exceedance for r in rows], confidence)}


def demo_html():
    from risklens import AssetClass, HoldingInput, build_jpy_return_panel, generate_demo_price_history

    prices, fx = generate_demo_price_history(raw_business_days=511)
    holdings = [HoldingInput(s, s, AssetClass.US_EQUITY, 1000) if "US" in s
                else HoldingInput(s, s, AssetClass.JP_EQUITY, 150000) for s in prices]
    panel = build_jpy_return_panel(holdings, prices, usdjpy_history=fx, usdjpy_spot=150,
                                   is_synthetic_history=True)
    parts = ['<!doctype html><html lang="ja"><meta charset="utf-8"><title>RiskLens | 条件付きカバレッジ</title>',
             '<style>body{font:16px system-ui;max-width:680px;margin:3em auto;color:#12394a}'
             'td,th{padding:8px;text-align:right;border-bottom:1px solid #ccc}</style>',
             '<h1>95% VaR の条件付きカバレッジ</h1><p>合成等ウェイト4銘柄・直前250日で推定・250日評価</p>',
             '<table><tr><th>方式</th><th>検定</th><th>LR</th><th>p値</th></tr>']
    for model, stats in backtest_coverage(panel, holdings, 250).items():
        for key, label in [('uc', '超過頻度'), ('ind', '独立性'), ('cc', '条件付き')]:
            parts.append(f"<tr><td>{model}</td><td>{label}</td><td>{stats['lr_'+key]:.4f}</td>"
                         f"<td>{stats['p_'+key]:.4f}</td></tr>")
    return ''.join(parts) + '</table><p>p値は漸近近似。超過や連続超過が少ない場合は信頼性が低下します。</p></html>'


if __name__ == "__main__":
    print(demo_html())
