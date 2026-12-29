from pathlib import Path

import pandas as pd
import pytest

from risklens.broker_csv import read_broker_csv, save_local_json
from risklens.fund_proxy import Benchmark, fund_risk
from risklens.local_loader import load_local_holdings
from risklens.prices import FX, PriceError
from risklens.shock import AssetClass, HoldingInput, MissingFxRateError

FUND = HoldingInput("FUND-CASH-1", "合成投信（米）", AssetClass.JPY_CASH, 100000)
SECOND = HoldingInput("FUND-CASH-2", "合成投信乙", AssetClass.JPY_CASH, 50000)
STOCK = HoldingInput("1234.T", "合成株", AssetClass.JP_EQUITY, 100000)
USD = HoldingInput("ZZQA", "合成米株", AssetClass.US_EQUITY, 1000)
DATES = ("2025-01-06", "2025-01-10")


class Synthetic:
    def __init__(self, series):
        self.series = series
        self.calls = []

    def close(self, ticker, start, end):
        self.calls.append(ticker)
        assert (start, end) == DATES
        v = self.series[ticker]
        return pd.Series(v, index=pd.date_range(start, periods=len(v)))


def run(items, rules, source, **kwargs):
    return fund_risk(items, rules, *DATES, source=source, is_synthetic_history=True, **kwargs)


def test_hand_calculated_loss_and_var_with_stock():
    source = Synthetic({"^GSPC": [100, 98, 98, 98], FX: [150]*4, STOCK.symbol: [10]*4})
    result = run([STOCK, FUND], {"合成投信(米)": "^GSPC"}, source)
    assert result.panel.base_values_jpy[FUND.symbol] == pytest.approx(100000)
    assert result.panel.portfolio_pnl_jpy.tolist() == pytest.approx([-2000, 0, 0])
    assert result.panel.returns_df[FUND.symbol].iloc[0] == pytest.approx(-.02)
    assert result.var_es_95.var_jpy == pytest.approx(2000)
    assert result.var_es_95.es_jpy == pytest.approx(2000)
    row = result.risk_contribution.holdings[1]
    assert row.risk_contribution_share == pytest.approx(1)
    assert row.asset_class == "fund_proxy"
    assert result.approximations[0].is_approximation
    assert result.approximations[0].benchmark == "^GSPC"
    assert run([STOCK], {}, source).var_es_95.var_jpy == 0


def test_mixed_hedges_fx_cross_and_shared_calendar():
    source = Synthetic({"^GSPC": [100, 125, 110], FX: [100, 111, 105],
                        USD.symbol: [100, None, 100]})
    result = run([FUND, SECOND, USD], {FUND.name: "^GSPC",
                 SECOND.name: Benchmark("^GSPC", fx_hedged=True)}, source, usdjpy_spot=100)
    assert source.calls == ["^GSPC", USD.symbol, FX]
    assert result.panel.dropped_missing_days == 1
    assert result.panel.returns_df.iloc[0].tolist() == pytest.approx([.155, .10, .05])
    assert result.panel.cross_term_df.iloc[0].tolist() == pytest.approx([.005, 0, 0])
    assert result.panel.portfolio_pnl_jpy.iloc[0] == pytest.approx(25500)


@pytest.mark.parametrize("rule", [Benchmark("^GSPC", fx_hedged=True), Benchmark("^N225", "JPY")])
def test_local_return_only(rule):
    source = Synthetic({rule.benchmark: [100, 98]})
    result = run([FUND], {FUND.name: rule}, source)
    assert source.calls == [rule.benchmark]
    assert result.panel.portfolio_pnl_jpy.iloc[0] == pytest.approx(-2000)


def test_unmapped_not_cash():
    cash = HoldingInput("JPY", "円", AssetClass.JPY_CASH, 50000)
    result = run([STOCK, FUND, cash], {}, Synthetic({STOCK.symbol: [100, 110]}))
    assert result.excluded_funds == (FUND,)
    assert list(result.panel.returns_df) == [STOCK.symbol, "JPY"]
    assert result.panel.total_base_value_jpy == 150000
    assert "未設定" in result.warnings[0]


def test_only_unmapped():
    source = Synthetic({})
    result = run([FUND], {}, source)
    assert result.panel is result.var_es_95 is result.risk_contribution is None
    assert result.warnings and not source.calls


@pytest.mark.parametrize("missing", ["^GSPC", FX])
def test_no_fallback(missing):
    data = {"^GSPC": [10, 11], FX: [100, 120]}
    del data[missing]
    with pytest.raises(PriceError):
        run([FUND], {FUND.name: "^GSPC"}, Synthetic(data))


def test_no_inferred_equity_spot():
    with pytest.raises(MissingFxRateError):
        run([USD, FUND], {FUND.name: "^GSPC"}, Synthetic({}))


@pytest.mark.parametrize("broker", ["sbi", "rakuten"])
def test_broker_round_trip(tmp_path, broker):
    fixture = Path(__file__).parent / "fixtures" / "brokers" / f"{broker}-utf-8.csv"
    result = read_broker_csv(fixture, broker)
    snapshot = load_local_holdings(save_local_json(result, tmp_path / "funds.local.json"))
    data = {h.symbol: [100, 100, 100] for h in snapshot.holdings
            if h.asset_class != AssetClass.JPY_CASH}
    data["^GSPC"] = [100, 98, 98]
    data[FX] = [100]*3
    source = Synthetic(data)
    out = run(snapshot.holdings, {"合成ファンド甲": "^GSPC"}, source, usdjpy_spot=100)
    assert len(out.approximations) == len(out.excluded_funds) == 1
    assert out.excluded_funds[0].name == "合成ファンド乙"
    assert out.panel.portfolio_pnl_jpy.iloc[0] == pytest.approx(-200)
    assert not any("FUND" in t or "合成" in t for t in source.calls)


def test_ambiguous_rule():
    with pytest.raises(ValueError):
        run([FUND], {FUND.name: "^GSPC", "合成投信(米)": "^N225"}, Synthetic({}))
