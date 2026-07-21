"""
Second-order finite-difference operator for the price dimension with
homogeneous Neumann boundary conditions.

Boundary stencil (ghost-point elimination):
  Left  boundary (j=0):  dV/dp|_{p_0}=0  →  V_{-1}=V_{1}
    D2[0,:] uses  2*(V[1]-V[0])/dp^2
  Right boundary (j=Np): dV/dp|_{p_Np}=0 →  V_{Np+1}=V_{Np-1}
    D2[Np,:] uses 2*(V[Np-1]-V[Np])/dp^2

Interior stencil (1 <= j <= Np-1):
    D2[j,:] = (V[j-1] - 2*V[j] + V[j+1]) / dp^2

The matrix is stored in CSC format for efficient LU factorisation with
scipy.sparse.linalg.splu.
"""

from __future__ import annotations
import numpy as np
import scipy.sparse as sp


def build_d2_matrix(Np: int, dp: float) -> sp.csc_matrix:
    """
    Build the (Np+1) x (Np+1) second-derivative finite-difference matrix
    with homogeneous Neumann boundary conditions.

    Parameters
    ----------
    Np : int
        Number of price-grid intervals (Np+1 nodes).
    dp : float
        Price-grid spacing.

    Returns
    -------
    D2 : scipy.sparse.csc_matrix, shape (Np+1, Np+1)
    """
    n = Np + 1
    inv_dp2 = 1.0 / dp ** 2

    # Standard interior diagonal entries
    main_diag = np.full(n, -2.0 * inv_dp2)
    off_diag  = np.full(n - 1, inv_dp2)

    # Build tridiagonal
    D2 = sp.diags(
        [off_diag, main_diag, off_diag],
        offsets=[-1, 0, 1],
        shape=(n, n),
        format="lil",
        dtype=np.float64,
    )

    # Neumann left boundary (j=0): replace super-diagonal 1/dp^2 by 2/dp^2
    D2[0, 0] = -2.0 * inv_dp2
    D2[0, 1] =  2.0 * inv_dp2   # ghost point V_{-1}=V_{1}

    # Neumann right boundary (j=Np): replace sub-diagonal 1/dp^2 by 2/dp^2
    D2[Np, Np]     = -2.0 * inv_dp2
    D2[Np, Np - 1] =  2.0 * inv_dp2  # ghost point V_{Np+1}=V_{Np-1}

    return D2.tocsc()


def build_system_matrix(
    varsigma_sq: np.ndarray,
    D2: sp.csc_matrix,
    h: float,
) -> sp.csc_matrix:
    """
    Build the implicit-Euler system matrix for a single time step.

    A = I - (h/2) * diag(varsigma_sq) * D2

    Parameters
    ----------
    varsigma_sq : np.ndarray, shape (Np+1,)
        varsigma(t_n, p_j)^2 at each price node.
    D2 : sp.csc_matrix
        Second-derivative operator from build_d2_matrix.
    h : float
        Time-step size.

    Returns
    -------
    A : scipy.sparse.csc_matrix, shape (Np+1, Np+1)
    """
    n = len(varsigma_sq)
    I = sp.eye(n, format="csc", dtype=np.float64)
    W = sp.diags(varsigma_sq, format="csc", dtype=np.float64)
    A = I - (h / 2.0) * W.dot(D2)
    return A.tocsc()
