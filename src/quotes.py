"""
Quote extraction and interpolation for the HJB-optimal strategy.

For on-grid evaluation, quotes are precomputed in hjb.py.
For off-grid states (used in simulation), V is interpolated trilinearly
with scipy.interpolate.RegularGridInterpolator and quotes are re-optimised
on the candidate quote grid.
"""

from __future__ import annotations
from typing import Tuple

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from src.params import ModelParams
from src.model import precompute_intensity_tables
from src.hjb import argmax_hamiltonians_vec


class OptimalQuoter:
    """
    Wraps the solved V tensor and provides optimal-quote lookup for
    arbitrary (t, p, q) states via trilinear interpolation + re-optimisation.
    """

    def __init__(
        self,
        V: np.ndarray,
        prm: ModelParams,
    ) -> None:
        """
        Parameters
        ----------
        V   : np.ndarray, shape (Nt+1, Np+1, Nq)
        prm : ModelParams
        """
        self.V   = V
        self.prm = prm
        self._build_interpolator()

    def _build_interpolator(self) -> None:
        """Construct RegularGridInterpolator over (t, p, q)."""
        # Using scipy.interpolate.RegularGridInterpolator — Context7 confirmed
        self._interp = RegularGridInterpolator(
            (self.prm.t_grid, self.prm.p_grid, self.prm.q_grid),
            self.V,
            method="linear",
            bounds_error=False,
            fill_value=None,   # extrapolate at boundaries
        )

    def interp_V(self, t: float, p: float, q: float) -> float:
        """Interpolate V at an arbitrary (t, p, q) state."""
        return float(self._interp([[t, p, q]]))

    def interp_V_vec_p(self, t: float, p_arr: np.ndarray, q: float) -> np.ndarray:
        """
        Interpolate V at fixed (t, q) over a vector of price values.

        Parameters
        ----------
        t     : float
        p_arr : (n,)
        q     : float

        Returns
        -------
        v_arr : (n,)
        """
        pts = np.column_stack([
            np.full(len(p_arr), t),
            p_arr,
            np.full(len(p_arr), q),
        ])
        return self._interp(pts)

    def optimal_quotes(
        self,
        t: float,
        p: float,
        q: float,
    ) -> Tuple[float, float]:
        """
        Compute optimal bid and ask quotes at state (t, p, q).

        Steps:
          1. Interpolate V at (t, p, q±Delta) to compute z_b and z_a.
          2. Re-optimise on the quote candidate grid.

        Returns
        -------
        pi_b : float  (NaN if bid inactive)
        pi_a : float  (NaN if ask inactive)
        """
        prm = self.prm
        Delta = prm.Delta
        Q     = prm.Q

        q_is_max = q >= Q
        q_is_min = q <= -Q

        # Scalar V values at neighbouring inventory levels
        v0 = self.interp_V(t, p, q)

        if not q_is_max:
            v_up = self.interp_V(t, p, q + Delta)
            z_b_val = (v0 - v_up) / Delta
        else:
            z_b_val = 0.0

        if not q_is_min:
            v_dn = self.interp_V(t, p, q - Delta)
            z_a_val = (v0 - v_dn) / Delta
        else:
            z_a_val = 0.0

        # Precompute intensity tables at a single price point
        p_arr  = np.array([p])
        z_b_arr = np.array([z_b_val])
        z_a_arr = np.array([z_a_val])

        Lb, La = precompute_intensity_tables(t, p_arr, prm.pi_grid, prm)

        pb, pa = argmax_hamiltonians_vec(
            Lb, La, prm.pi_grid, p_arr,
            z_b_arr, z_a_arr,
            q_is_max, q_is_min,
        )

        return float(pb[0]), float(pa[0])


class MyopicQuoter:
    """
    Myopic (z=0) benchmark quoting strategy.

    The myopic strategy ignores inventory risk (sets z=0) so quotes
    depend only on (t, p) and not on q, except for side withdrawal at ±Q.
    """

    def __init__(self, prm: ModelParams) -> None:
        self.prm = prm

    def optimal_quotes(
        self,
        t: float,
        p: float,
        q: float,
    ) -> Tuple[float, float]:
        """
        Myopic quotes: argmax Lambda^b*(p-pi) and argmax Lambda^a*(pi-p).

        Returns
        -------
        pi_b : float  (NaN if bid inactive)
        pi_a : float  (NaN if ask inactive)
        """
        prm = self.prm
        q_is_max = q >= prm.Q
        q_is_min = q <= -prm.Q

        p_arr  = np.array([p])
        z_b_arr = np.zeros(1)
        z_a_arr = np.zeros(1)

        Lb, La = precompute_intensity_tables(t, p_arr, prm.pi_grid, prm)

        pb, pa = argmax_hamiltonians_vec(
            Lb, La, prm.pi_grid, p_arr,
            z_b_arr, z_a_arr,
            q_is_max, q_is_min,
        )
        return float(pb[0]), float(pa[0])


def precompute_myopic_quotes(prm: ModelParams) -> Tuple[np.ndarray, np.ndarray]:
    """
    Precompute myopic quotes over the full (t, p) grid for fast lookup.

    Returns
    -------
    myopic_pb : (Nt+1, Np+1)   bid quotes
    myopic_pa : (Nt+1, Np+1)   ask quotes
    """
    Nt, Np = prm.Nt, prm.Np
    myopic_pb = np.zeros((Nt + 1, Np + 1), dtype=np.float64)
    myopic_pa = np.zeros((Nt + 1, Np + 1), dtype=np.float64)

    z_zeros = np.zeros(Np + 1)

    for n, t in enumerate(prm.t_grid):
        Lb, La = precompute_intensity_tables(t, prm.p_grid, prm.pi_grid, prm)

        c_b = prm.p_grid[:, None] - prm.pi_grid[None, :]
        obj_b = Lb * c_b
        myopic_pb[n, :] = prm.pi_grid[np.argmax(obj_b, axis=1)]

        c_a = prm.pi_grid[None, :] - prm.p_grid[:, None]
        obj_a = La * c_a
        myopic_pa[n, :] = prm.pi_grid[np.argmax(obj_a, axis=1)]

    return myopic_pb, myopic_pa
