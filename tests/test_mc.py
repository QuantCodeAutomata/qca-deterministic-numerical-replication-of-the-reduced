"""
Tests for Monte Carlo simulation, quote surfaces, and performance metrics.
"""

import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.params import ModelParams, baseline_params
from src.hjb import solve_hjb
from src.quotes import precompute_myopic_quotes, OptimalQuoter, MyopicQuoter
from src.metrics import compute_metrics, compute_inventory_metric, build_table2
from src.diagnostics import compute_spread, compute_skew, validate_solution


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tiny_prm():
    """Nt=20 gives h=0.05; omega=0.1 + z_clip=50 (defaults) converge in ≤200 iters."""
    return ModelParams(Nt=20, Np=10, n_quotes=51, tol=1e-4, max_iter=200)


@pytest.fixture
def tiny_solution(tiny_prm):
    V, pb, pa = solve_hjb(tiny_prm)
    return V, pb, pa, tiny_prm


# ---------------------------------------------------------------------------
# Quote surface tests
# ---------------------------------------------------------------------------

def test_precompute_myopic_quotes_shape(tiny_prm):
    """Myopic quote surfaces have correct shapes."""
    pb, pa = precompute_myopic_quotes(tiny_prm)
    expected = (tiny_prm.Nt + 1, tiny_prm.Np + 1)
    assert pb.shape == expected
    assert pa.shape == expected


def test_myopic_quotes_in_unit_interval(tiny_prm):
    """All myopic quotes should be in [0, 1]."""
    pb, pa = precompute_myopic_quotes(tiny_prm)
    assert np.all(pb >= 0) and np.all(pb <= 1), "Myopic bid out of [0,1]"
    assert np.all(pa >= 0) and np.all(pa <= 1), "Myopic ask out of [0,1]"


def test_myopic_spread_non_negative(tiny_prm):
    """Myopic spread should be non-negative (ask > bid)."""
    pb, pa = precompute_myopic_quotes(tiny_prm)
    spread = pa - pb
    assert np.all(spread >= -1e-8), "Negative myopic spread detected"


def test_optimal_quoter_returns_valid_quotes(tiny_solution):
    V, _, _, prm = tiny_solution
    quoter = OptimalQuoter(V, prm)
    pb, pa = quoter.optimal_quotes(0.0, 0.5, 0.0)
    assert 0 <= pb <= 1, f"Bid out of [0,1]: {pb}"
    assert 0 <= pa <= 1, f"Ask out of [0,1]: {pa}"


def test_myopic_quoter_returns_valid_quotes(tiny_prm):
    quoter = MyopicQuoter(tiny_prm)
    pb, pa = quoter.optimal_quotes(0.0, 0.5, 0.0)
    assert 0 <= pb <= 1
    assert 0 <= pa <= 1


def test_optimal_quoter_bid_inactive_at_max_q(tiny_solution):
    """Bid should be NaN when q=Q."""
    V, _, _, prm = tiny_solution
    quoter = OptimalQuoter(V, prm)
    pb, pa = quoter.optimal_quotes(0.0, 0.5, prm.Q)
    assert np.isnan(pb), f"Expected NaN bid at q=Q, got {pb}"


def test_optimal_quoter_ask_inactive_at_min_q(tiny_solution):
    """Ask should be NaN when q=-Q."""
    V, _, _, prm = tiny_solution
    quoter = OptimalQuoter(V, prm)
    pb, pa = quoter.optimal_quotes(0.0, 0.5, -prm.Q)
    assert np.isnan(pa), f"Expected NaN ask at q=-Q, got {pa}"


# ---------------------------------------------------------------------------
# Diagnostics tests
# ---------------------------------------------------------------------------

def test_spread_shape_matches(tiny_solution):
    V, pb, pa, prm = tiny_solution
    spread = compute_spread(pb, pa)
    assert spread.shape == pb.shape


def test_skew_shape_matches(tiny_solution):
    V, pb, pa, prm = tiny_solution
    skew = compute_skew(pb, pa, prm.p_grid)
    assert skew.shape == pb.shape


def test_skew_near_zero_at_p05_q0(tiny_solution):
    """At p=0.5, q=0, skew should be near zero (market symmetry)."""
    V, pb, pa, prm = tiny_solution
    skew = compute_skew(pb, pa, prm.p_grid)
    qi_zero = int(np.argmin(np.abs(prm.q_grid)))
    pi_mid  = int(np.argmin(np.abs(prm.p_grid - 0.5)))
    skew_vals = skew[:prm.Nt, pi_mid, qi_zero]
    max_skew = np.nanmax(np.abs(skew_vals))
    assert max_skew < 0.1, f"Skew at (p=0.5, q=0) not near zero: {max_skew:.4f}"


def test_validation_passes_terminal_condition(tiny_solution):
    V, pb, pa, prm = tiny_solution
    results = validate_solution(V, pb, pa, prm)
    passed, msg = results["terminal_condition"]
    assert passed, f"Terminal condition check failed: {msg}"


def test_validation_quote_bounds(tiny_solution):
    V, pb, pa, prm = tiny_solution
    results = validate_solution(V, pb, pa, prm)
    passed, msg = results["quote_bounds"]
    assert passed, f"Quote bounds check failed: {msg}"


def test_validation_side_withdrawal(tiny_solution):
    V, pb, pa, prm = tiny_solution
    results = validate_solution(V, pb, pa, prm)
    passed, msg = results["side_withdrawal"]
    assert passed, f"Side withdrawal check failed: {msg}"


# ---------------------------------------------------------------------------
# Metrics tests
# ---------------------------------------------------------------------------

def test_compute_metrics_known_values():
    """Regression test: compute_metrics on a known distribution."""
    pnl = np.array([10.0, 20.0, 30.0, -5.0, -15.0])
    m = compute_metrics(pnl)
    assert abs(m["mean"] - 8.0) < 1e-10
    # std ddof=1
    expected_std = np.std(pnl, ddof=1)
    assert abs(m["std"] - expected_std) < 1e-8
    # var5 at 5th percentile of 5 values → smallest = -15
    assert m["var5"] > 0, "VaR5 should be positive (loss magnitude)"
    assert m["es5"] >= m["var5"], "ES5 should be >= VaR5"


def test_compute_metrics_std_positive():
    pnl = np.random.default_rng(0).normal(0, 1, 1000)
    m = compute_metrics(pnl)
    assert m["std"] > 0


def test_compute_metrics_all_equal():
    """Degenerate: all paths same PnL → std=0, VaR=ES=-mean if mean<0."""
    pnl = np.ones(100) * 5.0
    m = compute_metrics(pnl)
    assert abs(m["mean"] - 5.0) < 1e-10
    assert abs(m["std"]) < 1e-8
    assert abs(m["var5"] - (-5.0)) < 1e-8   # -quantile_5(5) = -5
    assert abs(m["es5"]  - (-5.0)) < 1e-8


def test_compute_inventory_metric():
    qT = np.array([-50.0, 50.0, 0.0, 25.0, -25.0])
    avg_q = compute_inventory_metric(qT)
    assert abs(avg_q - 30.0) < 1e-10


def test_build_table2_has_required_rows():
    """build_table2 must produce a DataFrame with the 5 required metrics."""
    pnl_opt   = np.random.default_rng(1).normal(12, 10, 200)
    pnl_bench = np.random.default_rng(2).normal(12, 28, 200)
    qT_opt    = np.random.default_rng(3).uniform(-20, 20, 200)
    qT_bench  = np.random.default_rng(4).uniform(-60, 60, 200)
    df = build_table2(pnl_opt, pnl_bench, qT_opt, qT_bench)
    assert len(df) == 5
    assert "Mean PnL"  in df["Metric"].values
    assert "Std PnL"   in df["Metric"].values
    assert "Avg |q_T|" in df["Metric"].values
    assert "VaR 5%"    in df["Metric"].values
    assert "ES 5%"     in df["Metric"].values


def test_es_gte_var():
    """ES >= VaR at the same level."""
    rng = np.random.default_rng(99)
    pnl = rng.normal(0, 20, 5000)
    m = compute_metrics(pnl)
    assert m["es5"] >= m["var5"] - 1e-8, "ES must be >= VaR at the same confidence level"


# ---------------------------------------------------------------------------
# Edge-case tests
# ---------------------------------------------------------------------------

def test_metrics_single_path():
    pnl = np.array([7.5])
    m = compute_metrics(pnl)
    assert abs(m["mean"] - 7.5) < 1e-10


def test_metrics_empty_raises():
    """Empty array should raise an error (not mask it)."""
    with pytest.raises(Exception):
        compute_metrics(np.array([]))


def test_d2_small_grid():
    from src.fd import build_d2_matrix
    D2 = build_d2_matrix(2, 0.5)
    assert D2.shape == (3, 3)
    np.testing.assert_allclose(D2.dot(np.ones(3)), 0.0, atol=1e-10)
