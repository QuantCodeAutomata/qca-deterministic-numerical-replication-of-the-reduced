"""
HJB backward solver for the reduced prediction-market market-maker problem.

Numerical scheme:
  - Backward induction from T to 0 (implicit Euler in time).
  - Second-order finite differences in price with homogeneous Neumann BCs.
  - Nonlinear RHS handled by fixed-point (Picard) iteration.
  - One LU factorisation of A_n per time step, reused across all
    inventory states and fixed-point iterations.

The reduced HJB (paper notation):
  0 = -d_t V - 0.5 varsigma^2 d_pp V + gamma q^2 varsigma^2
      - 1_{q<Q}  H^b(t,p; z_b)
      - 1_{q>-Q} H^a(t,p; z_a)

where
  z_b = (V(t,p,q) - V(t,p,q+Delta)) / Delta
  z_a = (V(t,p,q) - V(t,p,q-Delta)) / Delta

Terminal condition:
  V(T, p, q) = -gamma_T q^2 p(1-p)

Hamiltonians (grid-search maximisation):
  H^b(t,p;z) = Delta * max_{pi in [0,1]} Lambda^b(t,p,pi)*[(p-pi)-z]
  H^a(t,p;z) = Delta * max_{pi in [0,1]} Lambda^a(t,p,pi)*[(pi-p)-z]
"""

from __future__ import annotations
import logging
import time
from typing import List, Tuple

import numpy as np
import scipy.sparse.linalg as spla

from src.params import ModelParams
from src.model import varsigma, terminal_penalty, precompute_intensity_tables
from src.fd import build_d2_matrix, build_system_matrix

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Anderson acceleration helper
# ---------------------------------------------------------------------------

def _anderson_step(
    x_flat:      np.ndarray,        # (n,)  current iterate (flat)
    g_flat:      np.ndarray,        # (n,)  G(x) — one application of the iteration map (flat)
    x_hist:      List[np.ndarray],  # mutable history of past flat iterates
    g_hist:      List[np.ndarray],  # mutable history of past flat G(x) values
    beta:        float,             # mixing / damping for the AA proposal ∈ (0, 1]
    m_aa:        int,               # memory depth
    beta_picard: float = 0.1,       # mixing used for the conservative Picard fallback
    max_step_ratio: float = 3.0,    # max ‖AA step‖ / ‖Picard step‖ before rejection
) -> np.ndarray:
    """Type-I Anderson acceleration (Walker & Ni, SIAM J. Numer. Anal. 2011).

    Maintains and mutates *x_hist* / *g_hist* in-place (circular buffer of depth
    m_aa + 1).  Automatically falls back to *conservative* damped Picard
    (using *beta_picard*) whenever:
    - fewer than two history points exist,
    - any non-finite value is detected in the residual or history,
    - the LS solve fails or returns non-finite coefficients, or
    - the AA proposal exceeds *max_step_ratio* × the Picard step norm.

    History is cleared on every fallback to prevent stale AA directions from
    corrupting the next proposal.

    Formula
    -------
    f_i = G(x_i) - x_i
    ΔF[:,j] = f_{j+1} - f_j  ;  ΔX[:,j] = x_{j+1} - x_j
    θ*  = argmin_θ ‖f_k + ΔF θ‖₂²   (regularised LS, rcond=1e-4)
    x_{k+1} = x_k + β f_k + (β ΔF − ΔX) θ*
    """
    f_flat  = g_flat - x_flat                   # residual f(x^k) = G(x^k) – x^k
    picard  = x_flat + beta_picard * f_flat     # conservative Picard fallback

    # --- guard: non-finite residual wipes history ----------------------------
    if not np.isfinite(f_flat).all():
        x_hist.clear()
        g_hist.clear()
        return picard

    # --- maintain circular history -------------------------------------------
    x_hist.append(x_flat.copy())
    g_hist.append(g_flat.copy())
    if len(x_hist) > m_aa + 1:
        x_hist.pop(0)
        g_hist.pop(0)

    m_k = len(x_hist) - 1   # number of column-differences available
    if m_k < 1:
        return picard        # need at least one pair

    # --- build difference matrices -------------------------------------------
    F_mat = np.column_stack([g - x for x, g in zip(x_hist, g_hist)])  # (n, m_k+1)
    X_mat = np.column_stack(x_hist)                                     # (n, m_k+1)
    dF    = np.diff(F_mat, axis=1)   # (n, m_k)
    dX    = np.diff(X_mat, axis=1)   # (n, m_k)

    # --- guard: non-finite history -------------------------------------------
    if not (np.isfinite(dF).all() and np.isfinite(dX).all()):
        x_hist.clear()
        g_hist.clear()
        return picard

    # Regularised LS with conservative rcond to keep ‖theta‖ bounded.
    # rcond=1e-4 discards directions with singular value < 1e-4 * σ_max,
    # preventing massive theta from nearly-collinear residual columns.
    try:
        theta, _, _, _ = np.linalg.lstsq(dF, -f_flat, rcond=1e-4)
    except np.linalg.LinAlgError:
        x_hist.clear()
        g_hist.clear()
        return picard

    if not np.isfinite(theta).all():
        x_hist.clear()
        g_hist.clear()
        return picard

    x_aa = x_flat + beta * f_flat + (beta * dF - dX) @ theta

    # --- norm guard: reject if AA step overshoots Picard by > max_step_ratio --
    # Reference is ‖picard – x‖₂ = beta_picard * ‖f‖₂ (the Picard step norm).
    # This guard is valid when beta_aa ≈ beta_picard (enforced by params.py);
    # a zero-correction AA step then equals the Picard step, so the guard
    # allows the correction to add up to (max_step_ratio - 1) × Picard step.
    picard_step_norm = np.linalg.norm(picard - x_flat) + 1e-30   # = beta_picard*‖f‖₂
    aa_step_norm     = np.linalg.norm(x_aa   - x_flat)
    if not np.isfinite(x_aa).all() or aa_step_norm > max_step_ratio * picard_step_norm:
        # Reject: clear history so next call starts fresh
        x_hist.clear()
        g_hist.clear()
        return picard

    return x_aa


# ---------------------------------------------------------------------------
# Hamiltonian evaluation (vectorised over price and quote grids)
# ---------------------------------------------------------------------------

def eval_hamiltonians_vec(
    Lb: np.ndarray,
    La: np.ndarray,
    pi_grid: np.ndarray,
    p_grid: np.ndarray,
    z_b: np.ndarray,
    z_a: np.ndarray,
    Delta: float,
    q_is_max: bool,
    q_is_min: bool,
    z_clip: float = 50.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluate bid and ask Hamiltonians H^b and H^a for one inventory level,
    fully vectorised over the price grid and quote candidate grid.

    Parameters
    ----------
    Lb : (Np+1, n_quotes)   Lambda^b table
    La : (Np+1, n_quotes)   Lambda^a table
    pi_grid : (n_quotes,)
    p_grid  : (Np+1,)
    z_b     : (Np+1,)       shadow value for bid side
    z_a     : (Np+1,)       shadow value for ask side
    Delta   : float
    q_is_max : bool         inventory at +Q → bid inactive
    q_is_min : bool         inventory at -Q → ask inactive
    z_clip  : float         clip bound for z values to prevent float64 overflow
                            during early fixed-point iterations (default 50).

    Returns
    -------
    H_b : (Np+1,)
    H_a : (Np+1,)
    """
    n_p = len(p_grid)

    if q_is_max:
        H_b = np.zeros(n_p)
    else:
        # Clip z before multiply: prevents float64 overflow from large Λ * z
        # when the Picard iterate has not yet converged.
        z_b_c = np.clip(z_b, -z_clip, z_clip)
        # objective_b[j, k] = Lb[j,k] * ((p[j] - pi[k]) - z_b[j])
        c_b = p_grid[:, None] - pi_grid[None, :]          # (Np+1, n_quotes)
        obj_b = Lb * (c_b - z_b_c[:, None])               # (Np+1, n_quotes)
        obj_b = np.nan_to_num(obj_b, nan=-np.inf, posinf=-np.inf, neginf=-np.inf)
        H_b = Delta * np.maximum(0.0, np.max(obj_b, axis=1))

    if q_is_min:
        H_a = np.zeros(n_p)
    else:
        z_a_c = np.clip(z_a, -z_clip, z_clip)
        # objective_a[j, k] = La[j,k] * ((pi[k] - p[j]) - z_a[j])
        c_a = pi_grid[None, :] - p_grid[:, None]           # (Np+1, n_quotes)
        obj_a = La * (c_a - z_a_c[:, None])                # (Np+1, n_quotes)
        obj_a = np.nan_to_num(obj_a, nan=-np.inf, posinf=-np.inf, neginf=-np.inf)
        H_a = Delta * np.maximum(0.0, np.max(obj_a, axis=1))

    return H_b, H_a


def argmax_hamiltonians_vec(
    Lb: np.ndarray,
    La: np.ndarray,
    pi_grid: np.ndarray,
    p_grid: np.ndarray,
    z_b: np.ndarray,
    z_a: np.ndarray,
    q_is_max: bool,
    q_is_min: bool,
    z_clip: float = 50.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return optimal bid and ask quotes (argmax of Hamiltonian objectives).

    Parameters
    ----------
    z_clip : float   clip bound for z values (same as in eval_hamiltonians_vec).

    Returns
    -------
    pi_b_opt : (Np+1,)   optimal bid quotes (NaN if side inactive)
    pi_a_opt : (Np+1,)   optimal ask quotes (NaN if side inactive)
    """
    n_p = len(p_grid)
    nan_vec = np.full(n_p, np.nan)

    if q_is_max:
        pi_b_opt = nan_vec.copy()
    else:
        z_b_c = np.clip(z_b, -z_clip, z_clip)
        c_b   = p_grid[:, None] - pi_grid[None, :]
        obj_b = Lb * (c_b - z_b_c[:, None])
        obj_b = np.nan_to_num(obj_b, nan=-np.inf, posinf=-np.inf, neginf=-np.inf)
        idx_b = np.argmax(obj_b, axis=1)
        pi_b_opt = pi_grid[idx_b]

    if q_is_min:
        pi_a_opt = nan_vec.copy()
    else:
        z_a_c = np.clip(z_a, -z_clip, z_clip)
        c_a   = pi_grid[None, :] - p_grid[:, None]
        obj_a = La * (c_a - z_a_c[:, None])
        obj_a = np.nan_to_num(obj_a, nan=-np.inf, posinf=-np.inf, neginf=-np.inf)
        idx_a = np.argmax(obj_a, axis=1)
        pi_a_opt = pi_grid[idx_a]

    return pi_b_opt, pi_a_opt


# ---------------------------------------------------------------------------
# Main HJB solver
# ---------------------------------------------------------------------------

def solve_hjb(prm: ModelParams) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve the reduced HJB backward in time.

    Vectorised over the inventory dimension: all Nq states are processed as
    a single batched 3-D numpy operation (Nq, Np+1, n_quotes) per FP step,
    and the LU solve is called once with a (Np+1, Nq) right-hand-side matrix.
    This removes the Python loop over the 21 inventory states in the inner
    iteration, yielding ~10–20× speed-up over the scalar version.

    Returns
    -------
    V         : np.ndarray, shape (Nt+1, Np+1, Nq)
    pi_b_surf : np.ndarray, shape (Nt+1, Np+1, Nq)  NaN where side inactive
    pi_a_surf : np.ndarray, shape (Nt+1, Np+1, Nq)  NaN where side inactive
    """
    t_grid  = prm.t_grid   # (Nt+1,)
    p_grid  = prm.p_grid   # (Np+1,)
    pi_grid = prm.pi_grid  # (n_quotes,)

    Nt    = prm.Nt
    Np    = prm.Np
    Nq    = prm.Nq
    h     = prm.h
    Delta = prm.Delta

    # Index of q = +Q and q = -Q in q_grid
    idx_max_q = Nq - 1   # q_grid[-1] == +Q
    idx_min_q = 0        # q_grid[0]  == -Q

    # ------------------------------------------------------------------ #
    # Price-space constants (independent of t and q)
    # ------------------------------------------------------------------ #
    # c_b[j, k] = p[j] - pi[k],  c_a[j, k] = pi[k] - p[j]
    c_b = p_grid[:, None] - pi_grid[None, :]   # (Np+1, n_quotes)
    c_a = pi_grid[None, :] - p_grid[:, None]   # (Np+1, n_quotes)

    # ------------------------------------------------------------------ #
    # Allocate output tensors
    # ------------------------------------------------------------------ #
    V         = np.zeros((Nt + 1, Np + 1, Nq), dtype=np.float64)
    pi_b_surf = np.full((Nt + 1, Np + 1, Nq), np.nan, dtype=np.float64)
    pi_a_surf = np.full((Nt + 1, Np + 1, Nq), np.nan, dtype=np.float64)

    # ------------------------------------------------------------------ #
    # Terminal condition  V(T, p, q) = -gamma_T * q^2 * p*(1-p)
    # ------------------------------------------------------------------ #
    for qi, q in enumerate(prm.q_grid):
        V[Nt, :, qi] = terminal_penalty(p_grid, q, prm)

    # ------------------------------------------------------------------ #
    # Build price FD matrix (independent of time/inventory)
    # ------------------------------------------------------------------ #
    D2 = build_d2_matrix(Np, prm.dp)

    # ------------------------------------------------------------------ #
    # Gamma * q^2 penalty coefficients, shape (Nq,)
    # ------------------------------------------------------------------ #
    gq2 = prm.gamma * prm.q_grid ** 2   # (Nq,)

    n_quotes = len(pi_grid)

    # ------------------------------------------------------------------ #
    # Pre-allocate working buffers (reused across all time steps and iters
    # to eliminate repeated GC-heavy 3-D tensor allocation).
    # ------------------------------------------------------------------ #
    _z_b    = np.zeros((Np + 1, Nq), dtype=np.float64)   # shadow bids
    _z_a    = np.zeros((Np + 1, Nq), dtype=np.float64)   # shadow asks
    # Objective tensor:  (Nq, Np+1, n_quotes)  — reused across FP iters
    _obj    = np.empty((Nq, Np + 1, n_quotes), dtype=np.float64)
    # max over quote axis:  (Nq, Np+1) — avoids .max() temporary
    _maxobj = np.empty((Nq, Np + 1), dtype=np.float64)
    _H_b    = np.empty((Np + 1, Nq), dtype=np.float64)
    _H_a    = np.empty((Np + 1, Nq), dtype=np.float64)
    _rhs    = np.empty((Np + 1, Nq), dtype=np.float64)
    _Vnew   = np.empty((Np + 1, Nq), dtype=np.float64)
    # Picard fallback buffer for one-step-delayed AA safeguard
    _V_picard = np.empty((Np + 1, Nq), dtype=np.float64)

    # Growth-factor threshold for the outer safeguard:
    # if the residual exceeds this factor × best_err (lowest residual seen so
    # far), the previous AA update is declared divergent and is reverted.
    # Using best_err (not _prev_err) avoids missing gradual oscillatory drift.
    # 5× headroom is permissive enough that legitimate non-monotone AA steps
    # (which overshoot then recover) are not discarded prematurely.
    _AA_SAFE_GROWTH: float = 5.0

    # ------------------------------------------------------------------ #
    # Helper: vectorised Hamiltonian over all qi at once (in-place)
    # ------------------------------------------------------------------ #
    def _hamiltonians_inplace(
        Lb_t:    np.ndarray,   # (Np+1, n_quotes)
        La_t:    np.ndarray,
        Lb_cb_t: np.ndarray,   # (Np+1, n_quotes)  Lb * c_b, precomputed
        La_ca_t: np.ndarray,   # (Np+1, n_quotes)  La * c_a, precomputed
        V_c:     np.ndarray,   # (Np+1, Nq)
        z_clip_val: float,
        delta:   float,
    ) -> None:
        """
        Compute H^b and H^a for all qi simultaneously into _H_b / _H_a.
        No heap allocation (all working arrays are pre-allocated).

        Lb/La are already NaN/Inf-clean (clipped in precompute_intensity_tables),
        so nan_to_num is unnecessary and omitted — saving ~68% of FP-loop cost.

        Decomposition (bid side):
          obj_b[qi,j,k] = Lb[j,k]*(c_b[j,k] - z_b[j,qi])
                        = Lb_cb[j,k] - Lb[j,k]*z_b[j,qi]
        """
        # --- shadow values -----------------------------------------------
        _z_b[:, :idx_max_q] = (V_c[:, :idx_max_q] - V_c[:, 1:]) / delta
        _z_b[:, idx_max_q]  = 0.0
        _z_a[:, 1:]         = (V_c[:, 1:] - V_c[:, :-1]) / delta
        _z_a[:, 0]          = 0.0
        np.clip(_z_b, -z_clip_val, z_clip_val, out=_z_b)
        np.clip(_z_a, -z_clip_val, z_clip_val, out=_z_a)

        # --- bid Hamiltonian ---------------------------------------------
        # _obj[qi,j,k] = Lb_cb[j,k] - Lb[j,k]*z_b[j,qi]
        np.multiply(_z_b.T[:, :, None], Lb_t[None, :, :], out=_obj)
        np.subtract(Lb_cb_t[None, :, :], _obj, out=_obj)
        # max over quote grid; clip at 0 then scale by delta
        np.max(_obj, axis=2, out=_maxobj)
        np.clip(_maxobj, 0.0, None, out=_maxobj)
        np.multiply(delta, _maxobj.T, out=_H_b)
        _H_b[:, idx_max_q] = 0.0   # bid inactive at q = +Q

        # --- ask Hamiltonian ---------------------------------------------
        np.multiply(_z_a.T[:, :, None], La_t[None, :, :], out=_obj)
        np.subtract(La_ca_t[None, :, :], _obj, out=_obj)
        np.max(_obj, axis=2, out=_maxobj)
        np.clip(_maxobj, 0.0, None, out=_maxobj)
        np.multiply(delta, _maxobj.T, out=_H_a)
        _H_a[:, idx_min_q] = 0.0   # ask inactive at q = -Q

    def _argmax_quotes_all(
        Lb_t:    np.ndarray,
        La_t:    np.ndarray,
        Lb_cb_t: np.ndarray,
        La_ca_t: np.ndarray,
        V_c:     np.ndarray,
        z_clip_val: float,
        delta:   float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return optimal bid/ask quotes for all (p, q) at once.
        Returns pb, pa each of shape (Np+1, Nq) with NaN where inactive.
        Reuses _obj, _z_b/_z_a, and _maxobj buffers.
        """
        _z_b[:, :idx_max_q] = (V_c[:, :idx_max_q] - V_c[:, 1:]) / delta
        _z_b[:, idx_max_q]  = 0.0
        _z_a[:, 1:]         = (V_c[:, 1:] - V_c[:, :-1]) / delta
        _z_a[:, 0]          = 0.0
        np.clip(_z_b, -z_clip_val, z_clip_val, out=_z_b)
        np.clip(_z_a, -z_clip_val, z_clip_val, out=_z_a)

        np.multiply(_z_b.T[:, :, None], Lb_t[None, :, :], out=_obj)
        np.subtract(Lb_cb_t[None, :, :], _obj, out=_obj)
        idx_b = _obj.argmax(axis=2).T   # (Np+1, Nq)
        pb = pi_grid[idx_b]
        pb[:, idx_max_q] = np.nan

        np.multiply(_z_a.T[:, :, None], La_t[None, :, :], out=_obj)
        np.subtract(La_ca_t[None, :, :], _obj, out=_obj)
        idx_a = _obj.argmax(axis=2).T   # (Np+1, Nq)
        pa = pi_grid[idx_a]
        pa[:, idx_min_q] = np.nan

        return pb, pa

    # ------------------------------------------------------------------ #
    # Backward induction
    # ------------------------------------------------------------------ #
    t0_total = time.time()

    for n in range(Nt - 1, -1, -1):
        t_n = t_grid[n]

        # Precompute varsigma^2 at (t_n, p_grid)
        vs  = varsigma(t_n, p_grid, prm)    # (Np+1,)
        vs2 = vs ** 2                        # (Np+1,)

        # gamma * q^2 * varsigma^2 for all (j, qi): (Np+1, Nq)
        gamma_q2_vs2 = vs2[:, None] * gq2[None, :]

        # System matrix A_n = I - (h/2)*diag(vs2)*D2; one LU factorisation
        A_n = build_system_matrix(vs2, D2, h)
        lu  = spla.splu(A_n)

        # Precompute intensity tables at t_n: Lb, La each (Np+1, n_quotes)
        Lb, La = precompute_intensity_tables(t_n, p_grid, pi_grid, prm)
        # Precompute Lb*c_b and La*c_a (independent of V; avoid re-multiply in FP loop)
        Lb_cb = Lb * c_b   # (Np+1, n_quotes)
        La_ca = La * c_a   # (Np+1, n_quotes)

        # Fixed-point iteration with safeguarded Anderson acceleration.
        #
        # Safeguard design (best-iterate residual check):
        #   - At iteration k compute G(V_cur) and measure err.
        #   - If err > _AA_SAFE_GROWTH × best_err (min residual seen so far)
        #     AND the previous step was an AA update, declare it divergent:
        #     revert V_cur to the saved Picard fallback, wipe AA history, redo.
        #   - Otherwise proceed: save Picard fallback for next step, then let
        #     AA (or plain Picard) propose the new V_cur.
        #
        # V_cur initialised from V_{n+1} (warm start)
        V_next = V[n + 1, :, :].copy()   # (Np+1, Nq)
        V_cur  = V_next.copy()

        # AA history: reset at every backward step (problem changes)
        _aa_x_hist: List[np.ndarray] = []
        _aa_g_hist: List[np.ndarray] = []

        use_aa = prm.m_aa > 0

        # Best-iterate tracker: if FP does not converge, fall back to the
        # iterate that achieved the smallest residual rather than the final one.
        best_err: float = np.inf
        V_best   = V_cur.copy()

        # Outer-safeguard state: err from the previous iteration and whether
        # the previous step was an AA (non-Picard) update.
        _prev_err:       float = np.inf
        _prev_was_aa:    bool  = False

        for k in range(prm.max_iter):
            # G(V_cur): Hamiltonians + LU solve
            _hamiltonians_inplace(Lb, La, Lb_cb, La_ca, V_cur, prm.z_clip, Delta)
            np.subtract(V_next, h * (gamma_q2_vs2 - _H_b - _H_a), out=_rhs)
            np.copyto(_Vnew, lu.solve(_rhs))   # _Vnew = G(V_cur)

            # Convergence residual: sup-norm ‖G(x) – x‖
            err = float(np.max(np.abs(_Vnew - V_cur)))

            # ── Outer AA safeguard ────────────────────────────────────────
            # If the PREVIOUS step was an AA update and the residual now
            # exceeds _AA_SAFE_GROWTH × best_err (min residual seen so far),
            # revert V_cur to the saved Picard fallback and clear AA history.
            if (
                _prev_was_aa
                and np.isfinite(err)
                and np.isfinite(best_err)
                and err > _AA_SAFE_GROWTH * best_err
            ):
                np.copyto(V_cur, _V_picard)   # revert to Picard fallback
                _aa_x_hist.clear()
                _aa_g_hist.clear()
                _prev_was_aa = False
                _prev_err    = np.inf
                # Redo G(V_cur) with the restored iterate
                _hamiltonians_inplace(Lb, La, Lb_cb, La_ca, V_cur, prm.z_clip, Delta)
                np.subtract(V_next, h * (gamma_q2_vs2 - _H_b - _H_a), out=_rhs)
                np.copyto(_Vnew, lu.solve(_rhs))
                err = float(np.max(np.abs(_Vnew - V_cur)))

            # ── Best-iterate tracker ──────────────────────────────────────
            if err < best_err and np.isfinite(V_cur).all():
                best_err = err
                np.copyto(V_best, V_cur)

            if err < prm.tol:
                np.copyto(V_cur, _Vnew)        # accept G(x^k) as converged iterate
                break

            # ── Save Picard fallback for next step's safeguard ────────────
            np.add(prm.omega * _Vnew, (1.0 - prm.omega) * V_cur, out=_V_picard)

            if use_aa:
                # Anderson acceleration — returns new flat iterate (with
                # automatic Picard fallback for non-finite/overshooting cases
                # and history cleared on every inner rejection).
                x_new_flat = _anderson_step(
                    V_cur.ravel(), _Vnew.ravel(),
                    _aa_x_hist, _aa_g_hist,
                    prm.beta_aa, prm.m_aa,
                    beta_picard=prm.omega,   # conservative fallback = omega
                )
                V_cur_new = x_new_flat.reshape(Np + 1, Nq)
                # Safety net: non-finite AA result → force pure Picard
                if not np.isfinite(V_cur_new).all():
                    _aa_x_hist.clear()
                    _aa_g_hist.clear()
                    np.copyto(V_cur, _V_picard)   # use pre-saved Picard
                    _prev_was_aa = False
                else:
                    # Detect whether _anderson_step returned its Picard
                    # fallback (‖proposal – Picard‖ / ‖Picard‖ < 1e-10).
                    # We cannot use np.array_equal because the two Picard
                    # expressions use different FP evaluation paths.
                    picard_norm = np.linalg.norm(_V_picard)
                    diff_norm   = np.linalg.norm(
                        x_new_flat - _V_picard.ravel()
                    )
                    is_picard_fallback = (
                        diff_norm <= 1e-10 * (picard_norm + 1e-30)
                    )
                    V_cur = V_cur_new
                    _prev_was_aa = not is_picard_fallback
            else:
                # Plain under-relaxation (Picard)
                np.copyto(V_cur, _V_picard)
                _prev_was_aa = False

            _prev_err = err
        else:
            # FP did not converge: restore the minimum-residual iterate so that
            # downstream quote extraction always sees a bounded, sensible value.
            if best_err < err or not np.isfinite(V_cur).all():
                np.copyto(V_cur, V_best)
                err = best_err
            logger.warning(
                "Time step n=%d (t=%.4f): FP did not converge "
                "after %d iters, residual=%.2e",
                n, t_n, prm.max_iter, err,
            )

        if n % 10 == 0:
            logger.info(
                "n=%d t=%.3f  fp_iters=%d  residual=%.2e",
                n, t_n, k + 1, err,
            )

        V[n, :, :] = V_cur

        # Extract optimal quotes (vectorised over all q)
        pi_b_surf[n, :, :], pi_a_surf[n, :, :] = _argmax_quotes_all(
            Lb, La, Lb_cb, La_ca, V_cur, prm.z_clip, Delta,
        )

    # Quotes at terminal time (no active quoting at T)
    pi_b_surf[Nt, :, :] = np.nan
    pi_a_surf[Nt, :, :] = np.nan

    logger.info("HJB solve complete in %.1f s", time.time() - t0_total)

    return V, pi_b_surf, pi_a_surf
