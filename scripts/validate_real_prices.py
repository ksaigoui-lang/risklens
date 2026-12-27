"""Print aggregate risk only for a fixed fictional research portfolio."""
import hashlib

import pandas as pd

from risklens import (
    AssetClass, HoldingInput, build_jpy_return_panel, compute_historical_var_es,
    compute_risk_contribution, generate_demo_price_history,
)
from risklens.prices import YahooSource, load_prices

SYMBOLS = ("AAPL", "MSFT", "7203.T", "6758.T")


def report(prices, fx, synthetic):
    common = pd.concat([*prices.values(), fx], axis=1, sort=True).dropna().tail(251)
    if len(common) != 251:
        raise ValueError("need 251 common closes")
    spot = float(common.iloc[-1, -1])
    holdings = []
    for symbol in prices:
        us = symbol in ("AAPL", "MSFT") or symbol.startswith("DEMO-US-")
        kind = AssetClass.US_EQUITY if us else AssetClass.JP_EQUITY
        holdings.append(HoldingInput(symbol, symbol, kind, 250000 / spot if us else 250000))
    panel = build_jpy_return_panel(
        holdings, prices, usdjpy_spot=spot, usdjpy_history=fx, window_days=250,
        is_synthetic_history=synthetic, history_source_label="demo" if synthetic else "Yahoo",
    )
    print(common.index[0].date(), panel.start_date, panel.end_date, panel.n_observations)
    print(hashlib.sha256(common.to_csv(float_format="%.6f", lineterminator="\n").encode()).hexdigest())
    for level in (.95, .99):
        risk = compute_historical_var_es(
            panel.portfolio_loss_jpy, base_value_jpy=panel.total_base_value_jpy,
            confidence_level=level,
        )
        print(level, round(risk.var_jpy), round(risk.es_jpy))
    for item in compute_risk_contribution(panel, holdings).holdings:
        print(item.symbol, f"{item.risk_contribution_share:.2%}")


if __name__ == "__main__":
    report(*generate_demo_price_history(), synthetic=True)
    report(*load_prices(YahooSource(), SYMBOLS, "2025-09-01", "2026-12-26"), synthetic=False)
