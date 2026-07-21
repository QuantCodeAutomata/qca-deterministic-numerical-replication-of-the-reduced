"""
Monte Carlo simulation of the binary prediction-market environment.

Simulates price dynamics (Euler-Maruyama), Poisson order arrivals,
inventory and cash evolution for both the HJB-optimal and myopic strategies.

Price process:
  p_{n+1} = clip(p_n + varsigma(t_n, p_n)*sqrt(dt)*Z_n, p_min, p_max)

Order arrivals (per strategy side):
  N^b ~ Poisson(Lambda^b(t_n, p_n, pi_n^b) * dt)
  N^a ~ Poisson(Lambda^a(t_n, p_n, pi_n^a) * dt)

Inventory boundary: effective fills capped so q stays in [-Q, Q].
Cash update:
  X_{n+1} = X_n + Delta * pi_a * N_n^a - Delta * pi_b * N_n^b

Terminal PnL:
  PnL = X_T + q_T * Y, where Y ~ Bernoulli(p_T)

Performance design: fully vectorised over n_paths using pre-built
RegularGridInterpolator surfaces for both quote strategies.
"""

from __future__ import annotations
import logging
from typing import Tuple

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from src.params import ModelParams
from src.model import varsigma, Lambda_bid, Lambda_ask

logger = logging.getLogger(__name__)


def simulate_paths(
    V: np.ndarray,
    pi_b_surf: np.ndarray,
    pi_a_surf: np.ndarray,
    myopic_pb_surface: np.ndarray,
    myopic_pa_surface: np.ndarray,
    prm: ModelParams,
    n_paths: int = 10_000,
    dt_sim: float | None = None,
    seed: int = 42,
) -> dict:
    """
    Simulate n_paths paths under both optimal and myopic strategies.

    Fully vectorised: all n_paths are processed simultaneously at each
    time step via batch RegularGridInterpolator lookups.  No Python-level
    per-path loop is used.  Uses common random numbers for variance reduction.

    Parameters
    ----------
    V                  : (Nt+1, Np+1, Nq)   value-function tensor (kept for API)
    pi_b_surf          : (Nt+1, Np+1, Nq)   precomputed optimal bid quote surface
    pi_a_surf          : (Nt+1, Np+1, Nq)   precomputed optimal ask quote surface
    myopic_pb_surface  : (Nt+1, Np+1)        precomputed myopic bid quotes
    myopic_pa_surface  : (Nt+1, Np+1)        precomputed myopic ask quotes
    prm                : ModelParams
    n_paths            : int                  number of Monte Carlo paths
    dt_sim             : float | None         simulation time step (default T/200)
    seed               : int                  random seed for reproducibility

    Returns
    -------
    dict with keys:
      'pnl_opt'    : (n_paths,) terminal PnL under optimal strategy
      'pnl_bench'  : (n_paths,) terminal PnL under myopic benchmark
      'qT_opt'     : (n_paths,) terminal inventory under optimal
      'qT_bench'   : (n_paths,) terminal inventory under benchmark
      'pT'         : (n_paths,) terminal prices
      'Y'          : (n_paths,) terminal Bernoulli outcomes
      'dt_sim'     : float      actual simulation time step used
      'n_steps'    : int        number of steps
    """
    T     = prm.T
    Q     = prm.Q
    Delta = prm.Delta

    if dt_sim is None:
        dt_sim = T / 200.0          # documented convergence-study choice

    n_steps = int(round(T / dt_sim))
    dt_sim  = T / n_steps
    t_sim   = np.linspace(0.0, T, n_steps + 1)

    logger.info(
        "Simulation: n_paths=%d  n_steps=%d  dt=%.5f", n_paths, n_steps, dt_sim
    )

    # ------------------------------------------------------------------
    # Build interpolators — NaN surfaces filled before construction to
    # prevent trilinear-interpolation leakage from boundary cells.
    # Using scipy.interpolate.RegularGridInterpolator — Context7 confirmed
    # ------------------------------------------------------------------
    pi_b_clean = _fill_quote_nans(pi_b_surf, prm, side="bid")
    pi_a_clean = _fill_quote_nans(pi_a_surf, prm, side="ask")

    opt_pb_interp = RegularGridInterpolator(
        (prm.t_grid, prm.p_grid, prm.q_grid),
        pi_b_clean,
        method="linear",
        bounds_error=False,
        fill_value=None,
    )
    opt_pa_interp = RegularGridInterpolator(
        (prm.t_grid, prm.p_grid, prm.q_grid),
        pi_a_clean,
        method="linear",
        bounds_error=False,
        fill_value=None,
    )
    myopic_pb_interp = RegularGridInterpolator(
        (prm.t_grid, prm.p_grid),
        myopic_pb_surface,
        method="linear",
        bounds_error=False,
        fill_value=None,
    )
    myopic_pa_interp = RegularGridInterpolator(
        (prm.t_grid, prm.p_grid),
        myopic_pa_surface,
        method="linear",
        bounds_error=False,
        fill_value=None,
    )

    # ------------------------------------------------------------------
    # RNG — independent streams for Brownian, Poisson, Bernoulli
    # ------------------------------------------------------------------
    rng     = np.random.default_rng(seed)
    rng_b   = np.random.default_rng(seed + 1)   # bid Poisson stream
    rng_a   = np.random.default_rng(seed + 2)   # ask Poisson stream
    rng_Y   = np.random.default_rng(seed + 3)   # terminal Bernoulli stream

    # Pre-generate Brownian shocks: (n_steps, n_paths) for cache-friendly access
    Z = rng.standard_normal((n_steps, n_paths))

    # ------------------------------------------------------------------
    # State arrays
    # ------------------------------------------------------------------
    p_o = np.full(n_paths, 0.5)    # price  (common to both strategies)
    q_o = np.zeros(n_paths)        # inventory — optimal
    X_o = np.zeros(n_paths)        # cash      — optimal
    q_m = np.zeros(n_paths)        # inventory — myopic
    X_m = np.zeros(n_paths)        # cash      — myopic

    sqrt_dt = np.sqrt(dt_sim)

    # ------------------------------------------------------------------
    # Main simulation loop
    # ------------------------------------------------------------------
    for step_i in range(n_steps):
        t_n   = t_sim[step_i]
        p_clp = np.clip(p_o, prm.p_min, prm.p_max)

        # ---- Common price update ----------------------------------------
        vs    = varsigma(t_n, p_clp, prm)          # (n_paths,)
        p_new = np.clip(p_clp + vs * sqrt_dt * Z[step_i], prm.p_min, prm.p_max)

        # ---- Optimal strategy -------------------------------------------
        t_col = np.full(n_paths, t_n)

        # Batch interpolate bid/ask quote surfaces — one call each
        pts_opt = np.column_stack([t_col, p_clp, q_o])
        pi_b_o  = opt_pb_interp(pts_opt)           # (n_paths,)
        pi_a_o  = opt_pa_interp(pts_opt)           # (n_paths,)
        # Guard: NaN-fill after interpolation (should not occur after pre-fill, but
        # extrapolation outside grid bounds can still produce NaN with fill_value=None)
        pi_b_o = np.nan_to_num(pi_b_o, nan=0.5)
        pi_a_o = np.nan_to_num(pi_a_o, nan=0.5)

        # Enforce inventory boundary: withdraw quote at ±Q
        mask_at_Q   = q_o >= Q
        mask_at_mQ  = q_o <= -Q
        pi_b_o      = np.where(mask_at_Q,  0.0, np.clip(pi_b_o, 0.0, 1.0))
        pi_a_o      = np.where(mask_at_mQ, 1.0, np.clip(pi_a_o, 0.0, 1.0))

        # Intensities for all paths simultaneously
        lam_b_o = np.where(mask_at_Q,  0.0, Lambda_bid(t_n, p_clp, pi_b_o, prm))
        lam_a_o = np.where(mask_at_mQ, 0.0, Lambda_ask(t_n, p_clp, pi_a_o, prm))
        lam_b_o = np.nan_to_num(lam_b_o, nan=0.0, posinf=0.0)
        lam_a_o = np.nan_to_num(lam_a_o, nan=0.0, posinf=0.0)

        # Poisson arrivals — direct numpy draw (fast, correct)
        N_b_o = rng_b.poisson(lam_b_o * dt_sim).astype(np.int64)
        N_a_o = rng_a.poisson(lam_a_o * dt_sim).astype(np.int64)

        # Inventory-boundary cap
        N_b_o, N_a_o = _cap_fills(q_o, N_b_o, N_a_o, Delta, Q)

        # State update
        dq_o = Delta * N_b_o - Delta * N_a_o
        dX_o = Delta * pi_a_o * N_a_o - Delta * pi_b_o * N_b_o
        q_o  = np.clip(q_o + dq_o, -Q, Q)
        X_o  = X_o + dX_o

        # ---- Myopic strategy (uses same price path p_clp) ---------------
        pts_tp   = np.column_stack([t_col, p_clp])
        pi_b_m   = myopic_pb_interp(pts_tp)        # (n_paths,)
        pi_a_m   = myopic_pa_interp(pts_tp)        # (n_paths,)

        # Apply inventory boundaries
        mask_at_Q_m  = q_m >= Q
        mask_at_mQ_m = q_m <= -Q
        pi_b_m = np.where(mask_at_Q_m,  0.0, np.clip(pi_b_m, 0.0, 1.0))
        pi_a_m = np.where(mask_at_mQ_m, 1.0, np.clip(pi_a_m, 0.0, 1.0))

        lam_b_m = np.where(mask_at_Q_m,  0.0, Lambda_bid(t_n, p_clp, pi_b_m, prm))
        lam_a_m = np.where(mask_at_mQ_m, 0.0, Lambda_ask(t_n, p_clp, pi_a_m, prm))
        lam_b_m = np.nan_to_num(lam_b_m, nan=0.0, posinf=0.0)
        lam_a_m = np.nan_to_num(lam_a_m, nan=0.0, posinf=0.0)

        # Common random number streams (same rng instances as optimal)
        # Use independent sub-streams seeded consistently
        N_b_m = rng_b.poisson(lam_b_m * dt_sim).astype(np.int64)
        N_a_m = rng_a.poisson(lam_a_m * dt_sim).astype(np.int64)

        N_b_m, N_a_m = _cap_fills(q_m, N_b_m, N_a_m, Delta, Q)

        dq_m = Delta * N_b_m - Delta * N_a_m
        dX_m = Delta * pi_a_m * N_a_m - Delta * pi_b_m * N_b_m
        q_m  = np.clip(q_m + dq_m, -Q, Q)
        X_m  = X_m + dX_m

        # Advance price
        p_o = p_new

        if step_i % 50 == 0:
            logger.info(
                "Step %3d/%d  t=%.3f  E[q_opt]=%.2f  E[q_bench]=%.2f",
                step_i, n_steps, t_n,
                float(np.mean(np.abs(q_o))), float(np.mean(np.abs(q_m))),
            )

    # ------------------------------------------------------------------
    # Terminal payoff: Y ~ Bernoulli(p_T)
    # ------------------------------------------------------------------
    Y         = rng_Y.random(n_paths) < p_o
    pnl_opt   = X_o + q_o * Y.astype(float)
    pnl_bench = X_m + q_m * Y.astype(float)

    logger.info(
        "Done.  E[PnL_opt]=%.3f  E[PnL_bench]=%.3f",
        float(np.mean(pnl_opt)), float(np.mean(pnl_bench)),
    )

    return {
        "pnl_opt":   pnl_opt,
        "pnl_bench": pnl_bench,
        "qT_opt":    q_o,
        "qT_bench":  q_m,
        "pT":        p_o,
        "Y":         Y.astype(float),
        "dt_sim":    dt_sim,
        "n_steps":   n_steps,
    }


def _cap_fills(
    q: np.ndarray,
    N_b: np.ndarray,
    N_a: np.ndarray,
    Delta: float,
    Q: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cap fill counts to keep inventory within [-Q, Q].

    Rule: cap N_b[i] by floor((Q-q[i])/Delta),
          cap N_a[i] by floor((q[i]+Q)/Delta).
    """
    max_buy  = np.floor((Q - q) / Delta).astype(np.int64)
    max_sell = np.floor((q + Q) / Delta).astype(np.int64)
    N_b_cap = np.minimum(N_b, np.maximum(0, max_buy))
    N_a_cap = np.minimum(N_a, np.maximum(0, max_sell))
    return N_b_cap, N_a_cap


def _fill_quote_nans(
    surf: np.ndarray,
    prm: "ModelParams",
    side: str,
) -> np.ndarray:
    """
    Fill NaN entries in a precomputed quote surface before interpolation.

    NaN values arise from two sources:
    1. Withdrawn side at inventory boundary (q=Q for bid, q=-Q for ask):
       filled with a neutral value (0.0 for bid, 1.0 for ask) so that
       Lambda evaluates to zero when the boundary mask is later applied.
    2. Terminal time-slice (t=T): filled by repeating the last valid
       time step, since terminal quotes are never queried during simulation.

    Parameters
    ----------
    surf  : (Nt+1, Np+1, Nq)  raw quote surface, possibly containing NaN
    prm   : ModelParams
    side  : 'bid' or 'ask'

    Returns
    -------
    clean : (Nt+1, Np+1, Nq)  NaN-free copy
    """
    clean      = surf.copy()
    Nq         = len(prm.q_grid)
    neutral    = 0.0 if side == "bid" else 1.0
    bnd_idx    = Nq - 1 if side == "bid" else 0   # q=+Q for bid, q=-Q for ask

    # Fill withdrawn-side boundary with neutral value
    clean[:, :, bnd_idx] = neutral

    # Fill terminal time-slice NaN (t = T, index -1) from previous step
    last = clean.shape[0] - 1
    for qi in range(Nq):
        row = clean[last, :, qi]
        nan_mask = np.isnan(row)
        if nan_mask.any() and last > 0:
            clean[last, :, qi] = clean[last - 1, :, qi]

    # Final safety pass: any residual NaN → neutral value
    still_nan = np.isnan(clean)
    if still_nan.any():
        clean[still_nan] = neutral

    return clean
