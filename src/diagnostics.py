"""
Diagnostic and validation functions for the solved HJB value function
and quote surfaces.

Computes spread = pi_a - pi_b and skew = 0.5*(pi_a+pi_b) - p.
Runs internal structural validation checks.
"""

from __future__ import annotations
from typing import Tuple

import numpy as np

from src.params import ModelParams
from src.model import terminal_penalty


# ---------------------------------------------------------------------------
# Spread and skew surfaces
# ---------------------------------------------------------------------------

def compute_spread(
    pi_b_surf: np.ndarray,
    pi_a_surf: np.ndarray,
) -> np.ndarray:
    """
    Compute spread = pi_a - pi_b.

    Shape of output matches pi_b_surf/pi_a_surf.
    NaN where either side is inactive.
    """
    return pi_a_surf - pi_b_surf


def compute_skew(
    pi_b_surf: np.ndarray,
    pi_a_surf: np.ndarray,
    p_grid: np.ndarray,
) -> np.ndarray:
    """
    Compute skew = 0.5*(pi_a+pi_b) - p.

    Parameters
    ----------
    pi_b_surf : (Nt+1, Np+1, Nq)
    pi_a_surf : (Nt+1, Np+1, Nq)
    p_grid    : (Np+1,)

    Returns
    -------
    skew : (Nt+1, Np+1, Nq)
    """
    mid = 0.5 * (pi_a_surf + pi_b_surf)
    # Broadcast p_grid over (t, p, q): p is axis 1
    return mid - p_grid[None, :, None]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_solution(
    V: np.ndarray,
    pi_b_surf: np.ndarray,
    pi_a_surf: np.ndarray,
    prm: ModelParams,
    rtol: float = 1e-3,
) -> dict:
    """
    Run internal structural validation on the solved quantities.

    Checks
    ------
    1. Terminal condition exactness (max relative error).
    2. Quote bounds: pi_b, pi_a in [0, 1].
    3. Side withdrawal at inventory boundaries.
    4. Near-zero skew at (p=0.5, q=0).
    5. Spread positivity (pi_a >= pi_b).

    Returns
    -------
    results : dict mapping check name → (passed: bool, details)
    """
    results = {}
    p_grid = prm.p_grid
    q_grid = prm.q_grid
    Nt = prm.Nt

    # --- 1. Terminal condition ---
    V_T_expected = np.zeros_like(V[Nt, :, :])
    for qi, q in enumerate(q_grid):
        V_T_expected[:, qi] = terminal_penalty(p_grid, q, prm)
    max_err_terminal = np.max(np.abs(V[Nt] - V_T_expected))
    results["terminal_condition"] = (
        max_err_terminal < rtol,
        f"max|V(T)-Phi|={max_err_terminal:.2e}",
    )

    # --- 2. Quote bounds ---
    valid_pb = np.all((pi_b_surf[:-1] >= 0) | np.isnan(pi_b_surf[:-1]))
    valid_pb &= np.all((pi_b_surf[:-1] <= 1) | np.isnan(pi_b_surf[:-1]))
    valid_pa = np.all((pi_a_surf[:-1] >= 0) | np.isnan(pi_a_surf[:-1]))
    valid_pa &= np.all((pi_a_surf[:-1] <= 1) | np.isnan(pi_a_surf[:-1]))
    results["quote_bounds"] = (
        valid_pb and valid_pa,
        f"bid_in_[0,1]={valid_pb}  ask_in_[0,1]={valid_pa}",
    )

    # --- 3. Side withdrawal at q=Q (bid NaN) and q=-Q (ask NaN) ---
    qi_max = int(np.argmax(q_grid))
    qi_min = int(np.argmin(q_grid))
    bid_withdrawn = np.all(np.isnan(pi_b_surf[:, :, qi_max]))
    ask_withdrawn = np.all(np.isnan(pi_a_surf[:, :, qi_min]))
    results["side_withdrawal"] = (
        bid_withdrawn and ask_withdrawn,
        f"bid_NaN_at_q=Q={bid_withdrawn}  ask_NaN_at_q=-Q={ask_withdrawn}",
    )

    # --- 4. Near-zero skew at (p~0.5, q=0) ---
    qi_zero = int(np.argmin(np.abs(q_grid)))
    pi_mid  = int(np.argmin(np.abs(p_grid - 0.5)))
    skew_at_q0_p05 = (
        0.5 * (pi_a_surf[:Nt, pi_mid, qi_zero] + pi_b_surf[:Nt, pi_mid, qi_zero])
        - p_grid[pi_mid]
    )
    max_skew_q0_p05 = np.nanmax(np.abs(skew_at_q0_p05))
    results["skew_zero_at_p05_q0"] = (
        max_skew_q0_p05 < 0.05,
        f"max|skew(p=0.5,q=0)|={max_skew_q0_p05:.4f}",
    )

    # --- 5. Spread positivity ---
    spread_vals = (pi_a_surf - pi_b_surf)[:Nt]
    valid_spread = np.all((spread_vals >= -1e-8) | np.isnan(spread_vals))
    results["spread_positive"] = (
        valid_spread,
        f"spread>=0 everywhere={valid_spread}",
    )

    return results


def print_validation_report(results: dict) -> None:
    """Pretty-print validation results."""
    print("\n=== HJB Solution Validation ===")
    all_pass = True
    for name, (passed, details) in results.items():
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"  [{status}] {name}: {details}")
    print(f"\n  Overall: {'ALL PASS' if all_pass else 'SOME FAILURES'}")
