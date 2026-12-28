"""Verification tests for Task 6 compound multi-factor stress testing and per-holding attribution.

Covers:
1. Exact hand-calculated verification example #1: `金利+1%＋円高10%（株0%）` (`-88,800 JPY`).
2. Exact hand-calculated verification example #2: 4-factor `金利+1%＋円高10%＋米株-10%＋国内株-5%`
   (`-166,000 JPY`).
3. Exact reduction to Stage 1 (`-87,000 JPY`) when `interest_rate_shock == 0` and `equity_beta == 1.0`.
4. Independent vectorized `pandas.DataFrame` cross-check across all built-in compound presets.
5. Boundary/error checks (zero-PnL undefined contribution share, missing inputs never zero-filled,
   limited-liability `< -100%` rejection, strict DEMO vs LOCAL sensitivity isolation).
6. Loopback HTTP server (`/`, `/api/initial`, `POST /api/calculate`) integration check.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from typing import Any

import numpy as np
import pandas as pd
import pytest

from risklens.compound_stress import (
    COMPOUND_STRESS_PRESETS,
    DEMO_COMPOUND_SENSITIVITIES,
    CompoundStressScenario,
    HoldingSensitivityProfile,
    calculate_compound_stress,
)
from risklens.shock import (
    AssetClass,
    DataMode,
    HoldingInput,
    InvalidHoldingError,
    InvalidShockInputError,
    MissingFxRateError,
    ShockScenario,
    calculate_shock,
    get_demo_portfolio,
)
from risklens.shock_server import create_server


def test_hand_calculated_rate_up1_jpy_up10_compound_example() -> None:
    """Exact integer-yen検算例 for `金利+1%（+0.01）＋円高10%（-0.10）` on 1.2M JPY demo portfolio."""
    demo = get_demo_portfolio()
    scenario = CompoundStressScenario(
        us_equity_shock=0.0,
        jp_equity_shock=0.0,
        fx_shock=-0.10,
        interest_rate_shock=0.01,
        label="金利+1%＋円高10%（金利上昇・円高複合）",
    )
    res = calculate_compound_stress(
        demo["holdings"],
        scenario,
        usdjpy=demo["usdjpy"],
        data_mode=DataMode.DEMO,
        valuation_as_of=demo["valuation_as_of"],
    )

    assert res.total_base_value_jpy == pytest.approx(1_200_000.0, abs=1e-9)
    assert res.total_equity_pnl_jpy == pytest.approx(0.0, abs=1e-9)
    assert res.total_rate_pnl_jpy == pytest.approx(-31_500.0, abs=1e-9)
    assert res.total_fx_pnl_jpy == pytest.approx(-60_000.0, abs=1e-9)
    assert res.total_cross_term_pnl_jpy == pytest.approx(2_700.0, abs=1e-9)
    assert res.total_pnl_jpy == pytest.approx(-88_800.0, abs=1e-9)
    assert res.total_post_shock_value_jpy == pytest.approx(1_111_200.0, abs=1e-9)
    assert res.total_return_jpy == pytest.approx(-88_800.0 / 1_200_000.0, rel=1e-12)
    assert res.total_contribution_share == pytest.approx(1.0, abs=1e-12)

    by_sym = {h.symbol: h for h in res.holdings}

    # DEMO-US-A: 375,000 JPY, rate_sens=-6.0 -> rate -22,500, fx -37,500, cross +2,250 => -57,750 JPY
    us_a = by_sym["DEMO-US-A"]
    assert us_a.rate_pnl_jpy == pytest.approx(-22_500.0, abs=1e-9)
    assert us_a.fx_pnl_jpy == pytest.approx(-37_500.0, abs=1e-9)
    assert us_a.cross_term_pnl_jpy == pytest.approx(2_250.0, abs=1e-9)
    assert us_a.total_pnl_jpy == pytest.approx(-57_750.0, abs=1e-9)
    assert us_a.total_return_jpy == pytest.approx(-0.154, abs=1e-12)
    assert us_a.pnl_contribution_share == pytest.approx(57_750.0 / 88_800.0, rel=1e-12)
    assert us_a.loss_rank == 1

    # DEMO-US-B: 225,000 JPY, rate_sens=-2.0 -> rate -4,500, fx -22,500, cross +450 => -26,550 JPY
    us_b = by_sym["DEMO-US-B"]
    assert us_b.rate_pnl_jpy == pytest.approx(-4_500.0, abs=1e-9)
    assert us_b.fx_pnl_jpy == pytest.approx(-22_500.0, abs=1e-9)
    assert us_b.cross_term_pnl_jpy == pytest.approx(450.0, abs=1e-9)
    assert us_b.total_pnl_jpy == pytest.approx(-26_550.0, abs=1e-9)
    assert us_b.total_return_jpy == pytest.approx(-0.118, abs=1e-12)
    assert us_b.pnl_contribution_share == pytest.approx(26_550.0 / 88_800.0, rel=1e-12)
    assert us_b.loss_rank == 2

    # DEMO-JP-A: 250,000 JPY, rate_sens=-3.0 -> rate -7,500 JPY
    jp_a = by_sym["DEMO-JP-A"]
    assert jp_a.total_pnl_jpy == pytest.approx(-7_500.0, abs=1e-9)
    assert jp_a.pnl_contribution_share == pytest.approx(7_500.0 / 88_800.0, rel=1e-12)
    assert jp_a.loss_rank == 3

    # DEMO-CASH: 200,000 JPY -> 0 JPY
    cash = by_sym["DEMO-CASH"]
    assert cash.total_pnl_jpy == pytest.approx(0.0, abs=1e-12)
    assert cash.pnl_contribution_share == pytest.approx(0.0, abs=1e-12)
    assert cash.loss_rank == 4

    # DEMO-JP-B: 150,000 JPY, rate_sens=+2.0 -> +3,000 JPY (hedge / negative loss contribution!)
    jp_b = by_sym["DEMO-JP-B"]
    assert jp_b.total_pnl_jpy == pytest.approx(3_000.0, abs=1e-9)
    assert jp_b.pnl_contribution_share == pytest.approx(-3_000.0 / 88_800.0, rel=1e-12)
    assert jp_b.loss_rank == 5

    # Sum of holding contribution shares == 1.0 (100%)
    contrib_sum = sum(
        h.pnl_contribution_share for h in res.holdings if h.pnl_contribution_share is not None
    )
    assert contrib_sum == pytest.approx(1.0, abs=1e-12)


def test_hand_calculated_four_factor_simultaneous_stress_example() -> None:
    """Exact integer-yen検算例 for `金利+1%＋円高10%＋米株-10%＋国内株-5%` (`-166,000 JPY`)."""
    demo = get_demo_portfolio()
    scenario = CompoundStressScenario(
        us_equity_shock=-0.10,
        jp_equity_shock=-0.05,
        fx_shock=-0.10,
        interest_rate_shock=0.01,
        label="金利+1%＋円高10%＋日米株安（米-10%・日-5%）",
    )
    res = calculate_compound_stress(
        demo["holdings"],
        scenario,
        usdjpy=demo["usdjpy"],
        data_mode=DataMode.DEMO,
    )

    assert res.total_equity_pnl_jpy == pytest.approx(-83_500.0, abs=1e-9)
    assert res.total_rate_pnl_jpy == pytest.approx(-31_500.0, abs=1e-9)
    assert res.total_fx_pnl_jpy == pytest.approx(-60_000.0, abs=1e-9)
    assert res.total_cross_term_pnl_jpy == pytest.approx(9_000.0, abs=1e-9)
    assert res.total_pnl_jpy == pytest.approx(-166_000.0, abs=1e-9)

    by_sym = {h.symbol: h for h in res.holdings}
    assert by_sym["DEMO-US-A"].total_pnl_jpy == pytest.approx(-98_250.0, abs=1e-9)
    assert by_sym["DEMO-US-B"].total_pnl_jpy == pytest.approx(-42_750.0, abs=1e-9)
    assert by_sym["DEMO-JP-A"].total_pnl_jpy == pytest.approx(-21_250.0, abs=1e-9)
    assert by_sym["DEMO-JP-B"].total_pnl_jpy == pytest.approx(-3_750.0, abs=1e-9)
    assert by_sym["DEMO-CASH"].total_pnl_jpy == pytest.approx(0.0, abs=1e-12)


def test_reduces_identically_to_stage1_minus_87000_when_rate_zero_and_beta_one() -> None:
    """When delta_y == 0 and beta == 1.0, compound stress matches Stage 1 (-87,000 JPY) identically."""
    demo = get_demo_portfolio()
    s1 = calculate_shock(
        demo["holdings"],
        ShockScenario(us_equity_shock=-0.10, jp_equity_shock=0.0, fx_shock=-0.05),
        usdjpy=demo["usdjpy"],
        data_mode=DataMode.LOCAL,
    )
    comp = calculate_compound_stress(
        demo["holdings"],
        CompoundStressScenario(
            us_equity_shock=-0.10,
            jp_equity_shock=0.0,
            fx_shock=-0.05,
            interest_rate_shock=0.0,
        ),
        usdjpy=demo["usdjpy"],
        data_mode=DataMode.LOCAL,  # LOCAL uses neutral beta=1.0, rate_sensitivity=0.0
    )

    assert comp.total_pnl_jpy == pytest.approx(-87_000.0, abs=1e-12)
    assert comp.total_pnl_jpy == pytest.approx(s1.total_pnl_jpy, abs=1e-12)
    assert comp.total_equity_pnl_jpy == pytest.approx(s1.total_local_equity_pnl_jpy, abs=1e-12)
    assert comp.total_rate_pnl_jpy == pytest.approx(0.0, abs=1e-12)
    assert comp.total_fx_pnl_jpy == pytest.approx(s1.total_fx_pnl_jpy, abs=1e-12)
    assert comp.total_cross_term_pnl_jpy == pytest.approx(s1.total_cross_term_pnl_jpy, abs=1e-12)


@pytest.mark.parametrize("preset", COMPOUND_STRESS_PRESETS, ids=lambda p: p.preset_id)
def test_compound_presets_match_independent_vectorized_pandas(preset) -> None:
    """Cross-check every built-in compound preset against an independent vectorized pandas implementation."""
    demo = get_demo_portfolio()
    usdjpy = float(demo["usdjpy"])
    scenario = CompoundStressScenario(
        us_equity_shock=preset.us_equity_shock,
        jp_equity_shock=preset.jp_equity_shock,
        fx_shock=preset.fx_shock,
        interest_rate_shock=preset.interest_rate_shock,
        label=preset.label,
    )
    res = calculate_compound_stress(
        demo["holdings"],
        scenario,
        usdjpy=usdjpy,
        data_mode=DataMode.DEMO,
    )

    # Independent pandas DataFrame calculation
    rows = []
    for h in demo["holdings"]:
        prof = DEMO_COMPOUND_SENSITIVITIES[h.symbol]
        rows.append(
            {
                "symbol": h.symbol,
                "ac": h.asset_class.value,
                "native": h.market_value_native,
                "beta": 0.0 if h.asset_class == AssetClass.JPY_CASH else prof.equity_beta,
                "rate_s": 0.0 if h.asset_class == AssetClass.JPY_CASH else prof.rate_sensitivity,
            }
        )
    df = pd.DataFrame(rows).set_index("symbol")
    is_us = df["ac"] == "us_equity"
    is_jp = df["ac"] == "jp_equity"

    df["base_jpy"] = np.where(is_us, df["native"] * usdjpy, df["native"])
    mkt_eq = np.where(is_us, preset.us_equity_shock, np.where(is_jp, preset.jp_equity_shock, 0.0))
    df["r_eq"] = df["beta"] * mkt_eq
    df["r_rate"] = df["rate_s"] * preset.interest_rate_shock
    df["r_local"] = df["r_eq"] + df["r_rate"]
    df["r_fx"] = np.where(is_us, preset.fx_shock, 0.0)

    df["eq_pnl"] = df["base_jpy"] * df["r_eq"]
    df["rate_pnl"] = df["base_jpy"] * df["r_rate"]
    df["fx_pnl"] = df["base_jpy"] * df["r_fx"]
    df["cross_pnl"] = df["base_jpy"] * df["r_local"] * df["r_fx"]
    df["total_pnl"] = df["eq_pnl"] + df["rate_pnl"] + df["fx_pnl"] + df["cross_pnl"]

    tot_pnl = float(df["total_pnl"].sum())
    assert res.total_pnl_jpy == pytest.approx(tot_pnl, abs=1e-9)
    assert res.total_equity_pnl_jpy == pytest.approx(float(df["eq_pnl"].sum()), abs=1e-9)
    assert res.total_rate_pnl_jpy == pytest.approx(float(df["rate_pnl"].sum()), abs=1e-9)
    assert res.total_fx_pnl_jpy == pytest.approx(float(df["fx_pnl"].sum()), abs=1e-9)
    assert res.total_cross_term_pnl_jpy == pytest.approx(float(df["cross_pnl"].sum()), abs=1e-9)

    for h in res.holdings:
        r = df.loc[h.symbol]
        assert h.equity_pnl_jpy == pytest.approx(float(r["eq_pnl"]), abs=1e-9)
        assert h.rate_pnl_jpy == pytest.approx(float(r["rate_pnl"]), abs=1e-9)
        assert h.fx_pnl_jpy == pytest.approx(float(r["fx_pnl"]), abs=1e-9)
        assert h.cross_term_pnl_jpy == pytest.approx(float(r["cross_pnl"]), abs=1e-9)
        assert h.total_pnl_jpy == pytest.approx(float(r["total_pnl"]), abs=1e-9)
        if abs(tot_pnl) <= 1e-9:
            assert h.pnl_contribution_share is None
        else:
            assert h.pnl_contribution_share == pytest.approx(
                float(r["total_pnl"]) / tot_pnl, rel=1e-11
            )


def test_validation_guards_and_demo_vs_local_sensitivity_isolation() -> None:
    """Verify missing input errors, limited-liability lower bound, and DEMO/LOCAL isolation."""
    holdings = (
        HoldingInput(
            symbol="DEMO-US-A",  # intentionally colliding name in LOCAL mode
            name="ローカル米国株",
            asset_class=AssetClass.US_EQUITY,
            market_value_native=1_000.0,
        ),
    )

    # 1. In LOCAL mode, DEMO_COMPOUND_SENSITIVITIES must NOT leak (rate_sens defaults to 0.0, not -6.0)
    local_res = calculate_compound_stress(
        holdings,
        CompoundStressScenario(interest_rate_shock=0.01),
        usdjpy=150.0,
        data_mode=DataMode.LOCAL,
    )
    assert local_res.total_rate_pnl_jpy == pytest.approx(0.0, abs=1e-12)

    # 2. Missing rate shock or missing FX rate raises explicit error (never zero-filled)
    with pytest.raises(InvalidShockInputError):
        calculate_compound_stress(
            holdings,
            CompoundStressScenario(interest_rate_shock=None),
            usdjpy=150.0,
        )
    with pytest.raises(MissingFxRateError):
        calculate_compound_stress(
            holdings,
            CompoundStressScenario(interest_rate_shock=0.01),
            usdjpy=None,
        )

    # 3. Combined local drop below -100% raises InvalidShockInputError
    with pytest.raises(InvalidShockInputError):
        calculate_compound_stress(
            holdings,
            CompoundStressScenario(us_equity_shock=-0.60, interest_rate_shock=0.10),
            usdjpy=150.0,
            sensitivities={
                "DEMO-US-A": HoldingSensitivityProfile(
                    symbol="DEMO-US-A", equity_beta=1.5, rate_sensitivity=-3.0
                )
            },
        )

    # 4. Out-of-bounds sensitivity raises InvalidHoldingError
    with pytest.raises(InvalidHoldingError):
        calculate_compound_stress(
            holdings,
            CompoundStressScenario(interest_rate_shock=0.01),
            usdjpy=150.0,
            sensitivities={
                "DEMO-US-A": HoldingSensitivityProfile(
                    symbol="DEMO-US-A", equity_beta=25.0, rate_sensitivity=0.0
                )
            },
        )


def test_http_server_and_html_expose_compound_stress_and_holding_contributions() -> None:
    """Verify loopback HTTP endpoints `/`, `/api/initial`, and `POST /api/calculate` expose compound stress."""
    server = create_server(host="127.0.0.1", port=0)
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://{host}:{port}"

    try:
        with urllib.request.urlopen(f"{base_url}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        assert 'id="compoundStressSection"' in html
        assert 'id="compRateShockInput"' in html
        assert 'id="compoundBreakdownTable"' in html

        with urllib.request.urlopen(f"{base_url}/api/initial", timeout=5) as resp:
            initial = json.loads(resp.read().decode("utf-8"))
        assert len(initial["compound_presets"]) == len(COMPOUND_STRESS_PRESETS)
        cs_init = initial["compound_stress"]
        assert cs_init["summary"]["total_pnl_jpy"] == pytest.approx(-88_800.0, abs=1e-9)

        # Custom POST /api/calculate with explicit compound_stress shocks & custom sensitivities
        payload: dict[str, Any] = {
            "data_mode": DataMode.LOCAL.value,
            "valuation_as_of": "2026-12-27 12:00 JST",
            "usdjpy": 150.0,
            "shocks": {
                "us_equity_shock": -0.10,
                "jp_equity_shock": 0.0,
                "fx_shock": -0.05,
                "label": "米株-10%＋ドル円-5%",
            },
            "compound_stress": {
                "shocks": {
                    "us_equity_shock": -0.10,
                    "jp_equity_shock": -0.05,
                    "fx_shock": -0.10,
                    "interest_rate_shock": 0.01,
                    "label": "金利+1%＋円高10%＋株安カスタム",
                },
                "sensitivities": [
                    {"symbol": "L-US", "equity_beta": 1.2, "rate_sensitivity": -5.0},
                    {"symbol": "L-JP", "equity_beta": 0.8, "rate_sensitivity": 2.0},
                ],
            },
            "holdings": [
                {
                    "symbol": "L-US",
                    "name": "ローカル米グロース株",
                    "asset_class": "us_equity",
                    "market_value_native": 2000.0,  # 300,000 JPY
                },
                {
                    "symbol": "L-JP",
                    "name": "ローカル国内銀行株",
                    "asset_class": "jp_equity",
                    "market_value_native": 200000.0,  # 200,000 JPY
                },
            ],
        }
        req_obj = urllib.request.Request(
            f"{base_url}/api/calculate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_obj, timeout=5) as resp:
            out = json.loads(resp.read().decode("utf-8"))

        # Hand-check custom POST compound result:
        # L-US (300,000 JPY): eq = 300k * (1.2*-0.10) = -36,000; rate = 300k * (-5.0*0.01) = -15,000;
        #   local_total = -0.17; fx = 300k * -0.10 = -30,000; cross = 300k * (-0.17*-0.10) = +5,100 => -75,900
        # L-JP (200,000 JPY): eq = 200k * (0.8*-0.05) = -8,000; rate = 200k * (2.0*0.01) = +4,000 => -4,000
        # Total = -79,900 JPY
        cs_out = out["compound_stress"]
        assert cs_out["summary"]["total_pnl_jpy"] == pytest.approx(-79_900.0, abs=1e-9)
        assert cs_out["holdings"][0]["total_pnl_jpy"] == pytest.approx(-75_900.0, abs=1e-9)
        assert cs_out["holdings"][1]["total_pnl_jpy"] == pytest.approx(-4_000.0, abs=1e-9)
        assert cs_out["holdings"][0]["pnl_contribution_share"] == pytest.approx(
            75_900.0 / 79_900.0, rel=1e-12
        )
        assert cs_out["holdings"][1]["pnl_contribution_share"] == pytest.approx(
            4_000.0 / 79_900.0, rel=1e-12
        )

        # Missing interest_rate_shock returns HTTP 400 (never zero-filled)
        payload["compound_stress"]["shocks"]["interest_rate_shock"] = None
        bad_req = urllib.request.Request(
            f"{base_url}/api/calculate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=5)
        assert exc_info.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
