"""Two-tenor effective yield shocks with per-asset convexity.

For short exposure a, dy = a*short + (1-a)*long. Both linear and
quadratic terms use this same yield. No implicit tenor mix for twists.
"""
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Optional

from risklens.compound_stress import (
    CompoundStressScenario, HoldingSensitivityProfile, _validate_rate_shift,
    calculate_compound_stress, default_sensitivity_for_holding,
)
from risklens.shock import AssetClass, DataMode, InvalidShockInputError


@dataclass(frozen=True)
class CurveScenario(CompoundStressScenario):
    short_shift: float = 0.
    long_shift: float = 0.


@dataclass(frozen=True)
class CurveProfile(HoldingSensitivityProfile):
    short_weight: Optional[float] = None
    convexity: float = 0.


def curve_stress(holdings, scenario, *, usdjpy, profiles, short=None, long=None,
                 data_mode=DataMode.LOCAL, valuation_as_of=None):
    """Pass either a parallel scenario or both decimal shifts with a zero parallel input."""
    twist = short is not None or long is not None
    if twist and (short is None or long is None or scenario.interest_rate_shock != 0):
        raise InvalidShockInputError("specify both tenors and no parallel shift")
    s = _validate_rate_shift(short if twist else scenario.interest_rate_shock, "短期")
    l = _validate_rate_shift(long if twist else scenario.interest_rate_shock, "長期")
    kwargs = dict(usdjpy=usdjpy, data_mode=data_mode, valuation_as_of=valuation_as_of)
    original, transformed = {}, {}
    nonlinear = False
    for i, h in enumerate(holdings, 1):
        key = (h.symbol or "").strip() or f"ITEM-{i}"
        if h.asset_class == AssetClass.JPY_CASH:
            continue
        p = profiles.get(key)
        if p is None:
            if s != l:
                raise ValueError(f"{key}: explicit curve profile required for twist")
            base = default_sensitivity_for_holding(h, data_mode=data_mode)
            p = CurveProfile(key, base.equity_beta, base.rate_sensitivity)
        if p.short_weight is None:
            if s != l:
                raise ValueError(f"{key}: short_weight required for twist")
            p = replace(p, short_weight=0.)
        a, c, k = map(lambda v: Decimal(str(v)), (p.short_weight, p.convexity, p.rate_sensitivity))
        if (not all(v.is_finite() for v in (a, c, k)) or not 0 <= a <= 1
                or abs(k) > 100 or p.symbol != key):
            raise ValueError(f"{key}: invalid curve profile")
        dy = a*s + (1-a)*l
        rate = k*dy + c*dy*dy/2
        original[key] = p
        nonlinear |= c != 0
        # Pass the exact local return through the existing Decimal attribution engine.
        # Its rate factor is sensitivity times shift. Restore actual inputs below.
        transformed[key] = replace(p, rate_sensitivity=2*rate)
    if s == l and not nonlinear:
        return calculate_compound_stress(holdings, replace(scenario, interest_rate_shock=float(s)),
                                         sensitivities=original, **kwargs)
    result = calculate_compound_stress(holdings, replace(scenario, interest_rate_shock=.5),
                                       sensitivities=transformed, **kwargs)
    actual = CurveScenario(result.scenario.us_equity_shock, result.scenario.jp_equity_shock,
                           result.scenario.fx_shock, float(s) if s == l else None,
                           scenario.label, float(s), float(l))
    rows = tuple(replace(row, rate_sensitivity=float(original[row.symbol].rate_sensitivity))
                 if row.asset_class != AssetClass.JPY_CASH else row for row in result.holdings)
    return replace(result, scenario=actual, holdings=rows,
                   assumptions=("金利要因は k×Δy + C×Δy²/2。Δy は短期・長期の加重平均。",)
                   + result.assumptions[1:],
                   limitations=("単一の実効金利による二次近似。独立した年限別曲率は含まない。",)
                   + result.limitations[2:])
