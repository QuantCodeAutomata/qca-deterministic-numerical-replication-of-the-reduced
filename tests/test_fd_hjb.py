"""
Tests for src/fd.py (finite-difference matrix) and src/hjb.py (HJB solver).
"""

import numpy as np
import pytest
import scipy.sparse as sp
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.params import ModelParams, baseline_params
from src.fd import build_d2_matrix, build_system_matrix
from src.hjb import (
    eval_hamiltonians_vec,
    argmax_hamiltonians_vec,
    solve_hjb,
)
from src.model import terminal_penalty, precompute_intensity_tables


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def prm():
    return baseline_params()


@pytest.fixture
def tiny_prm():
    """Small grid for fast tests — Nt=20, omega=0.1 (default), max_iter=200."""
    return ModelParams(Nt=20, Np=10, n_quotes=51, tol=1e-4, max_iter=200)


# ---------------------------------------------------------------------------
# FD matrix tests
# ---------------------------------------------------------------------------

def test_d2_matrix_shape(prm):
    D2 = build_d2_matrix(prm.Np, prm.dp)
    assert D2.shape == (prm.Np + 1, prm.Np + 1)


def test_d2_matrix_is_sparse(prm):
    D2 = build_d2_matrix(prm.Np, prm.dp)
    assert sp.issparse(D2)


def test_d2_matrix_neumann_boundary(prm):
    """D2 row sums should be zero (Neumann BCs)."""
    D2 = build_d2_matrix(prm.Np, prm.dp)
    D2_dense = D2.toarray()
    # With Neumann ghost-point elimination, row sums differ from pure interior
    # but the boundary rows should be consistent: D2 @ const = 0
    const_vec = np.ones(prm.Np + 1)
    result = D2.dot(const_vec)
    np.testing.assert_allclose(result, 0.0, atol=1e-10)


def test_d2_applies_constant_to_zero():
    """D2 applied to constant function should give zero (Neumann)."""
    D2 = build_d2_matrix(20, 0.05)
    x = np.ones(21)
    np.testing.assert_allclose(D2.dot(x), 0.0, atol=1e-10)


def test_system_matrix_identity_limit():
    """With h→0 or varsigma=0, A_n → I."""
    Np = 10
    D2 = build_d2_matrix(Np, 0.1)
    vs2 = np.zeros(Np + 1)
    A = build_system_matrix(vs2, D2, h=0.1)
    I = np.eye(Np + 1)
    np.testing.assert_allclose(A.toarray(), I, atol=1e-12)


def test_system_matrix_positive_diagonal():
    """Main diagonal of A should be >= 1 (diagonally dominant)."""
    Np = 20
    dp  = 0.05
    D2  = build_d2_matrix(Np, dp)
    vs2 = np.ones(Np + 1) * 0.01
    A   = build_system_matrix(vs2, D2, h=0.01)
    diag = A.diagonal()
    assert np.all(diag > 0), "System matrix diagonal must be positive"


def test_system_matrix_dtype():
    D2 = build_d2_matrix(10, 0.1)
    A  = build_system_matrix(np.ones(11) * 0.01, D2, h=0.1)
    assert A.dtype == np.float64


# ---------------------------------------------------------------------------
# Hamiltonian evaluation tests
# ---------------------------------------------------------------------------

def test_hamiltonians_zero_at_inactive_side(prm):
    """H^b = 0 if q_is_max; H^a = 0 if q_is_min."""
    Lb, La = precompute_intensity_tables(0.5, prm.p_grid, prm.pi_grid, prm)
    z = np.zeros(prm.Np + 1)

    H_b, H_a = eval_hamiltonians_vec(
        Lb, La, prm.pi_grid, prm.p_grid,
        z, z, prm.Delta,
        q_is_max=True, q_is_min=False,
    )
    np.testing.assert_allclose(H_b, 0.0, atol=1e-14)
    assert np.all(H_a >= 0)

    H_b2, H_a2 = eval_hamiltonians_vec(
        Lb, La, prm.pi_grid, prm.p_grid,
        z, z, prm.Delta,
        q_is_max=False, q_is_min=True,
    )
    np.testing.assert_allclose(H_a2, 0.0, atol=1e-14)
    assert np.all(H_b2 >= 0)


def test_hamiltonians_non_negative(prm):
    """Hamiltonians H^b and H^a should be >= 0 (paper eq: sup_pi ...)."""
    Lb, La = precompute_intensity_tables(0.5, prm.p_grid, prm.pi_grid, prm)
    z = np.zeros(prm.Np + 1)
    H_b, H_a = eval_hamiltonians_vec(
        Lb, La, prm.pi_grid, prm.p_grid,
        z, z, prm.Delta,
        q_is_max=False, q_is_min=False,
    )
    assert np.all(H_b >= 0)
    assert np.all(H_a >= 0)


def test_argmax_quote_bounds(prm):
    """Optimal quotes must be in [0, 1]."""
    Lb, La = precompute_intensity_tables(0.3, prm.p_grid, prm.pi_grid, prm)
    z = np.zeros(prm.Np + 1)
    pb, pa = argmax_hamiltonians_vec(
        Lb, La, prm.pi_grid, prm.p_grid,
        z, z, q_is_max=False, q_is_min=False,
    )
    assert np.all(pb >= 0) and np.all(pb <= 1), "Bid quotes out of [0,1]"
    assert np.all(pa >= 0) and np.all(pa <= 1), "Ask quotes out of [0,1]"


def test_argmax_nan_at_inactive_side(prm):
    """Side-inactive argmax should return NaN."""
    Lb, La = precompute_intensity_tables(0.5, prm.p_grid, prm.pi_grid, prm)
    z = np.zeros(prm.Np + 1)
    pb, _ = argmax_hamiltonians_vec(
        Lb, La, prm.pi_grid, prm.p_grid,
        z, z, q_is_max=True, q_is_min=False,
    )
    assert np.all(np.isnan(pb)), "Bid side should be NaN when q=Q"

    _, pa = argmax_hamiltonians_vec(
        Lb, La, prm.pi_grid, prm.p_grid,
        z, z, q_is_max=False, q_is_min=True,
    )
    assert np.all(np.isnan(pa)), "Ask side should be NaN when q=-Q"


# ---------------------------------------------------------------------------
# HJB solver tests (using tiny grid for speed)
# ---------------------------------------------------------------------------

def test_hjb_output_shapes(tiny_prm):
    """solve_hjb returns tensors of correct shapes."""
    V, pb_surf, pa_surf = solve_hjb(tiny_prm)
    expected = (tiny_prm.Nt + 1, tiny_prm.Np + 1, tiny_prm.Nq)
    assert V.shape == expected,        f"V shape mismatch: {V.shape} != {expected}"
    assert pb_surf.shape == expected,  f"pi_b shape mismatch"
    assert pa_surf.shape == expected,  f"pi_a shape mismatch"


def test_hjb_terminal_condition(tiny_prm):
    """V[T] must equal the terminal penalty exactly."""
    V, _, _ = solve_hjb(tiny_prm)
    for qi, q in enumerate(tiny_prm.q_grid):
        expected = terminal_penalty(tiny_prm.p_grid, q, tiny_prm)
        np.testing.assert_allclose(
            V[tiny_prm.Nt, :, qi], expected, atol=1e-10,
            err_msg=f"Terminal condition failure at q={q}",
        )


def test_hjb_quotes_in_unit_interval(tiny_prm):
    """All non-NaN quotes should be in [0, 1]."""
    _, pb_surf, pa_surf = solve_hjb(tiny_prm)

    pb_valid = pb_surf[~np.isnan(pb_surf)]
    pa_valid = pa_surf[~np.isnan(pa_surf)]

    assert np.all(pb_valid >= 0) and np.all(pb_valid <= 1), "Bid quotes out of [0,1]"
    assert np.all(pa_valid >= 0) and np.all(pa_valid <= 1), "Ask quotes out of [0,1]"


def test_hjb_side_withdrawal(tiny_prm):
    """Bid is NaN at q=Q and ask is NaN at q=-Q."""
    _, pb_surf, pa_surf = solve_hjb(tiny_prm)

    qi_max = int(np.argmax(tiny_prm.q_grid))
    qi_min = int(np.argmin(tiny_prm.q_grid))

    # Excluding terminal time (always NaN)
    assert np.all(np.isnan(pb_surf[:tiny_prm.Nt, :, qi_max])), \
        "Bid should be NaN at q=Q for all t < T"
    assert np.all(np.isnan(pa_surf[:tiny_prm.Nt, :, qi_min])), \
        "Ask should be NaN at q=-Q for all t < T"


def test_hjb_spread_positive(tiny_prm):
    """Spread pi_a - pi_b >= 0 wherever both sides are active."""
    _, pb_surf, pa_surf = solve_hjb(tiny_prm)
    spread = pa_surf - pb_surf
    finite_mask = ~np.isnan(spread)
    assert np.all(spread[finite_mask] >= -1e-8), "Negative spread detected"


def test_hjb_value_function_real_valued(tiny_prm):
    """V must not contain NaN or Inf."""
    V, _, _ = solve_hjb(tiny_prm)
    assert not np.any(np.isnan(V)), "NaN in value function"
    assert not np.any(np.isinf(V)), "Inf in value function"


def test_hjb_zero_risk_aversion():
    """
    When gamma=0 and gamma_T=0 the running and terminal penalties vanish.
    The solver should still converge without errors.
    """
    prm_zero = ModelParams(gamma=0.0, gamma_T=0.0, Nt=5, Np=10, n_quotes=51,
                           tol=1e-4, max_iter=10)
    V, pb_surf, pa_surf = solve_hjb(prm_zero)
    # Terminal condition V[T]=0 everywhere when gamma_T=0
    np.testing.assert_allclose(V[prm_zero.Nt], 0.0, atol=1e-12)
