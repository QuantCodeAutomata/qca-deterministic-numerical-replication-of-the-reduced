"""
Tests for src/model.py — model functions, mathematical properties.
"""

import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.params import baseline_params
from src.model import (
    logistic,
    logit,
    sigma_latent,
    sigma_tilde,
    varsigma,
    activity,
    spread_sensitivity,
    B_bid,
    B_ask,
    Lambda_bid,
    Lambda_ask,
    terminal_penalty,
    precompute_intensity_tables,
)


@pytest.fixture
def prm():
    return baseline_params()


# ---------------------------------------------------------------------------
# Logistic / logit
# ---------------------------------------------------------------------------

def test_logistic_inverse_of_logit():
    """logistic(logit(p)) == p for p in (0, 1)."""
    p = np.linspace(0.01, 0.99, 50)
    np.testing.assert_allclose(logistic(logit(p)), p, atol=1e-12)


def test_logit_inverse_of_logistic():
    """logit(logistic(x)) == x."""
    x = np.linspace(-5, 5, 50)
    np.testing.assert_allclose(logit(logistic(x)), x, atol=1e-12)


def test_logistic_range():
    """logistic output must be in (0, 1)."""
    x = np.linspace(-10, 10, 100)
    out = logistic(x)
    assert np.all(out > 0) and np.all(out < 1)


def test_logistic_at_zero():
    """logistic(0) == 0.5."""
    assert abs(logistic(np.array([0.0]))[0] - 0.5) < 1e-14


# ---------------------------------------------------------------------------
# Volatility functions
# ---------------------------------------------------------------------------

def test_sigma_latent_positivity(prm):
    """Latent volatility must be positive."""
    x = np.linspace(-5, 5, 50)
    for t in [0.0, 0.5, 1.0]:
        s = sigma_latent(t, x, prm)
        assert np.all(s > 0), f"sigma_latent non-positive at t={t}"


def test_sigma_tilde_matches_sigma_latent(prm):
    """sigma_tilde(t, p) == sigma_latent(t, logit(p))."""
    p = np.linspace(0.05, 0.95, 30)
    t = 0.5
    st = sigma_tilde(t, p, prm)
    sl = sigma_latent(t, logit(p), prm)
    np.testing.assert_allclose(st, sl, atol=1e-12)


def test_varsigma_zero_at_boundaries(prm):
    """varsigma → 0 as p → 0 or p → 1 because p(1-p) → 0."""
    p_near_0 = np.array([1e-5])
    p_near_1 = np.array([1 - 1e-5])
    assert varsigma(0.5, p_near_0, prm)[0] < 1e-3
    assert varsigma(0.5, p_near_1, prm)[0] < 1e-3


def test_sigma_latent_baseline_value(prm):
    """sigma(0, 0) = sigma_0 + sigma_2 (since t=0 kills sigma_1 term, x=0 kills sigma_2 denominator)."""
    expected = prm.sigma_0 + prm.sigma_2  # sigma_1*(0/T)^eta = 0, sigma_2/(1+0^2) = sigma_2
    actual = sigma_latent(0.0, np.array([0.0]), prm)[0]
    assert abs(actual - expected) < 1e-12


# ---------------------------------------------------------------------------
# Activity function
# ---------------------------------------------------------------------------

def test_activity_positivity(prm):
    """Activity must be non-negative."""
    p = np.linspace(prm.p_min, prm.p_max, 50)
    for t in [0.0, 0.5, 1.0]:
        A = activity(t, p, prm)
        assert np.all(A >= 0)


def test_activity_zero_at_boundaries(prm):
    """Activity → 0 as p → 0 or 1 because sqrt(p*(1-p)) → 0.

    At p=1e-6 the factor sqrt(p*(1-p))≈1e-3 so with A_0~100 activity~0.1.
    Use p very close to 0 so activity is unambiguously tiny.
    """
    # sqrt(1e-10*(1-1e-10)) ≈ 1e-5; activity ≈ 100*1e-5 = 1e-3
    assert activity(0.5, np.array([1e-10]), prm)[0] < 1e-1
    assert activity(0.5, np.array([1 - 1e-10]), prm)[0] < 1e-1
    # Activity is strictly smaller at p=1e-10 than at p=0.5
    assert activity(0.5, np.array([1e-10]), prm)[0] < activity(0.5, np.array([0.5]), prm)[0]


# ---------------------------------------------------------------------------
# Spread sensitivity
# ---------------------------------------------------------------------------

def test_spread_sensitivity_monotone(prm):
    """k(t) should be non-decreasing in t (since kappa>0 and k_1>k_0)."""
    t = np.linspace(0, prm.T, 20)
    k = spread_sensitivity(t, prm)
    assert np.all(np.diff(k) >= 0)


def test_spread_sensitivity_bounds(prm):
    """k(t) in [k_0, k_1]."""
    t = np.linspace(0, prm.T, 50)
    k = spread_sensitivity(t, prm)
    assert np.all(k >= prm.k_0 - 1e-10)
    assert np.all(k <= prm.k_1 + 1e-10)


# ---------------------------------------------------------------------------
# Intensity shape functions
# ---------------------------------------------------------------------------

def test_B_bid_at_midpoint(prm):
    """B^b(t, p, p) = 1 for any t, p (since ratio=1, exponent=0)."""
    p = np.array([0.3, 0.5, 0.7])
    for t in [0.1, 0.5, 0.9]:
        b = B_bid(t, p, p, prm)
        np.testing.assert_allclose(b, 1.0, atol=1e-10)


def test_B_ask_at_midpoint(prm):
    """B^a(t, p, p) = 1."""
    p = np.array([0.3, 0.5, 0.7])
    for t in [0.1, 0.5, 0.9]:
        b = B_ask(t, p, p, prm)
        np.testing.assert_allclose(b, 1.0, atol=1e-10)


def test_B_bid_at_zero_quote(prm):
    """B^b(t, p, pi=0) = 0 (no execution when quote is 0)."""
    p = np.array([0.5])
    pi = np.array([0.0])
    b = B_bid(0.5, p, pi, prm)
    assert abs(b[0]) < 1e-10


def test_Lambda_bid_non_negative(prm):
    """Lambda^b must be non-negative."""
    p = np.linspace(prm.p_min, prm.p_max, 20)
    pi = np.linspace(0.01, 0.99, 20)
    Lb = Lambda_bid(0.5, p, pi, prm)
    assert np.all(Lb >= 0)


def test_Lambda_ask_non_negative(prm):
    """Lambda^a must be non-negative."""
    p = np.linspace(prm.p_min, prm.p_max, 20)
    pi = np.linspace(0.01, 0.99, 20)
    La = Lambda_ask(0.5, p, pi, prm)
    assert np.all(La >= 0)


# ---------------------------------------------------------------------------
# Terminal penalty
# ---------------------------------------------------------------------------

def test_terminal_penalty_zero_inventory(prm):
    """Phi(p, 0) = 0."""
    p = np.linspace(prm.p_min, prm.p_max, 30)
    phi = terminal_penalty(p, 0.0, prm)
    np.testing.assert_allclose(phi, 0.0, atol=1e-14)


def test_terminal_penalty_negative(prm):
    """Phi(p, q) <= 0 for q != 0 (risk penalty)."""
    p = np.linspace(prm.p_min, prm.p_max, 30)
    for q in [-100, -50, 10, 50, 100]:
        phi = terminal_penalty(p, float(q), prm)
        assert np.all(phi <= 0)


def test_terminal_penalty_symmetric_in_q(prm):
    """Phi(p, q) == Phi(p, -q) since q^2 term."""
    p = np.linspace(prm.p_min, prm.p_max, 20)
    np.testing.assert_allclose(
        terminal_penalty(p, 50.0, prm),
        terminal_penalty(p, -50.0, prm),
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# Intensity tables
# ---------------------------------------------------------------------------

def test_precompute_intensity_tables_shape(prm):
    """Tables have shape (Np+1, n_quotes)."""
    Lb, La = precompute_intensity_tables(0.5, prm.p_grid, prm.pi_grid, prm)
    assert Lb.shape == (prm.Np + 1, prm.n_quotes)
    assert La.shape == (prm.Np + 1, prm.n_quotes)


def test_precompute_intensity_tables_no_nan(prm):
    """No NaN in precomputed tables (endpoint handling)."""
    Lb, La = precompute_intensity_tables(0.5, prm.p_grid, prm.pi_grid, prm)
    assert not np.any(np.isnan(Lb)), "NaN in Lambda^b table"
    assert not np.any(np.isnan(La)), "NaN in Lambda^a table"
