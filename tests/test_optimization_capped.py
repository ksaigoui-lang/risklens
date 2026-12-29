"""Tests for Task 2: capped (30%) optimization UI/API wiring, binding markers, and infeasibility checks."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import HTTPServer

import numpy as np
import pytest

from risklens.capped import capped_allocations
from risklens.optimization_app import Optimization, parse_cap, report, sample


def test_demo_250_30pct_cap_matches_docs_and_marks_binding_assets() -> None:
    """Verify 30% cap on 250-day demo matches docs/capped-allocation.md and highlights binding assets."""
    data = report(250, mode="demo", cap=0.30)
    assert data["cap_enabled"] is True
    assert data["cap"] == pytest.approx(0.30)
    assert data["parity_label"] == "制約付きリスク予算"

    # Cross-check directly against independent capped_allocations()
    ref = capped_allocations(sample(250)[0].returns_df, cap=0.30)
    assert data["minimum"]["weights"] == pytest.approx(ref["minimum"], abs=1e-7)
    assert data["sharpe"]["weights"] == pytest.approx(ref["sharpe"], abs=1e-7)
    assert data["parity"]["weights"] == pytest.approx(ref["risk_budget"], abs=1e-7)

    # Verify docs/capped-allocation.md benchmark numbers:
    # minimum: [30%, 10%, 30%, 30%] -> binding [True, False, True, True]
    assert data["minimum"]["weights"] == pytest.approx([0.30, 0.10, 0.30, 0.30], abs=1e-4)
    assert data["minimum"]["cap_binding"] == [True, False, True, True]
    assert data["minimum"]["binding_assets"] == ["米A", "日A", "日B"]

    # sharpe: [30%, 30%, 10%, 30%] -> binding [True, True, False, True]
    assert data["sharpe"]["weights"] == pytest.approx([0.30, 0.30, 0.10, 0.30], abs=1e-4)
    assert data["sharpe"]["cap_binding"] == [True, True, False, True]
    assert data["sharpe"]["binding_assets"] == ["米A", "米B", "日B"]

    # constrained risk budget: [22.94%, 17.06%, 30%, 30%] -> binding [False, False, True, True]
    assert data["parity"]["weights"] == pytest.approx([0.2294, 0.1706, 0.30, 0.30], abs=2e-4)
    assert data["parity"]["cap_binding"] == [False, False, True, True]
    assert data["parity"]["binding_assets"] == ["日A", "日B"]

    # Every point on the capped efficient frontier respects 0 <= w_i <= 0.30 and sum == 1
    for pt in data["frontier"]:
        w = np.asarray(pt["weights"], dtype=float)
        assert w.min() >= -1e-8
        assert w.max() <= 0.30 + 1e-6
        assert w.sum() == pytest.approx(1.0, abs=1e-7)


def test_four_assets_25pct_cap_forces_exact_equal_weights() -> None:
    """Mandatory verification example #1: 4 assets + 25% cap => all allocations exactly 25% each."""
    data = report(250, mode="demo", cap=0.25)
    assert data["cap"] == pytest.approx(0.25)
    assert len(data["frontier"]) == 1
    for key in ("minimum", "sharpe", "parity"):
        assert data[key]["weights"] == pytest.approx([0.25, 0.25, 0.25, 0.25], abs=1e-9)
        assert data[key]["cap_binding"] == [True, True, True, True]
        assert data[key]["binding_assets"] == ["米A", "米B", "日A", "日B"]


def test_four_assets_24pct_cap_rejected_as_infeasible() -> None:
    """Mandatory verification example #2: 4 assets + 24% cap => infeasible error."""
    with pytest.raises(ValueError, match="実行不可能.*25.00%"):
        report(250, mode="demo", cap=0.24)

    for bad in (0.24, 1.05, float("nan"), "not_a_number", True):
        with pytest.raises(ValueError):
            parse_cap(bad, 4)


def test_http_optimization_capped_toggle_and_infeasible_400() -> None:
    server = HTTPServer(("127.0.0.1", 0), Optimization)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. HTML exposes cap toggle & cap % input & binding summary
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        assert 'id="capMode"' in html
        assert 'id="capPct"' in html
        assert 'id="bindingSummary"' in html

        # 2. 30% cap endpoint succeeds
        with urllib.request.urlopen(f"{base}/analysis?mode=demo&days=250&cap=0.30", timeout=5) as resp:
            body30 = json.loads(resp.read().decode("utf-8"))
        assert body30["cap_enabled"] is True
        assert body30["minimum"]["cap_binding"] == [True, False, True, True]

        # 3. 25% cap endpoint returns exact equal 25%
        with urllib.request.urlopen(f"{base}/analysis?mode=demo&days=250&cap=0.25", timeout=5) as resp:
            body25 = json.loads(resp.read().decode("utf-8"))
        assert body25["sharpe"]["weights"] == pytest.approx([0.25] * 4, abs=1e-9)

        # 4. 24% cap endpoint returns HTTP 400 with explicit infeasibility message
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base}/analysis?mode=demo&days=250&cap=0.24", timeout=5)
        assert exc_info.value.code == 400
        err = json.loads(exc_info.value.read().decode("utf-8"))
        assert "実行不可能" in err["error"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
