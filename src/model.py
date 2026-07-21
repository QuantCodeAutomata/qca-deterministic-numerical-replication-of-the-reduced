"""
Model functions for the binary prediction-market market-maker HJB framework.

All formulas are implemented exactly as stated in the paper. References are
included as inline comments citing the relevant expression in the methodology.
"""

from __future__ import annotations
import numpy as np
from src.params import ModelParams


# ---------------------------------------------------------------------------
# Latent-to-price map and inverse
# ---------------------------------------------------------------------------

def logistic(x: np.ndarray) -> np.ndarray:
    """f(x) = 1/(1+exp(-x)) — logistic map from latent belief to price."""
    return 1.0 / (1.0 + np.exp(-x))


def logit(p: np.ndarray) -> np.ndarray:
    """f^{-1}(p) = log(p/(1-p)) — logit map, inverse of logistic."""
    return np.log(p / (1.0 - p))


# ---------------------------------------------------------------------------
# Volatility functions
# ---------------------------------------------------------------------------

def sigma_latent(t: float | np.ndarray, x: np.ndarray, prm: ModelParams) -> np.ndarray:
    """
    Latent-space volatility.

    sigma(t, x) = sigma_0 + sigma_1*(t/T)^eta + sigma_2/(1+x^2)
    """
    return (
        prm.sigma_0
        + prm.sigma_1 * (t / prm.T) ** prm.eta
        + prm.sigma_2 / (1.0 + x ** 2)
    )


def sigma_tilde(t: float | np.ndarray, p: np.ndarray, prm: ModelParams) -> np.ndarray:
    """
    Price-space volatility (via logit transformation).

    tilde_sigma(t, p) = sigma_0 + sigma_1*(t/T)^eta + sigma_2/(1+(log(p/(1-p)))^2)
    """
    x = logit(p)
    return (
        prm.sigma_0
        + prm.sigma_1 * (t / prm.T) ** prm.eta
        + prm.sigma_2 / (1.0 + x ** 2)
    )


def varsigma(t: float | np.ndarray, p: np.ndarray, prm: ModelParams) -> np.ndarray:
    """
    Price-process diffusion coefficient.

    varsigma(t, p) = p(1-p) * tilde_sigma(t, p)
    """
    return p * (1.0 - p) * sigma_tilde(t, p, prm)


# ---------------------------------------------------------------------------
# Activity (arrival-rate base) and spread sensitivity
# ---------------------------------------------------------------------------

def activity(t: float | np.ndarray, p: np.ndarray, prm: ModelParams) -> np.ndarray:
    """
    Market-activity function.

    A(t, p) = (A_0 + A_1*(exp(xi*t/T)-1)/(exp(xi)-1)) * sqrt(p*(1-p))
    """
    time_factor = (np.exp(prm.xi * t / prm.T) - 1.0) / (np.exp(prm.xi) - 1.0)
    return (prm.A_0 + prm.A_1 * time_factor) * np.sqrt(p * (1.0 - p))


def spread_sensitivity(t: float | np.ndarray, prm: ModelParams) -> np.ndarray | float:
    """
    Spread-sensitivity function.

    k(t) = k_0 + (k_1 - k_0)*(exp(kappa*t/T)-1)/(exp(kappa)-1)
    """
    time_factor = (np.exp(prm.kappa * t / prm.T) - 1.0) / (np.exp(prm.kappa) - 1.0)
    return prm.k_0 + (prm.k_1 - prm.k_0) * time_factor


# ---------------------------------------------------------------------------
# Intensity shape functions and full intensities
# ---------------------------------------------------------------------------

def B_bid(
    t: float | np.ndarray,
    p: np.ndarray,
    pi: np.ndarray,
    prm: ModelParams,
) -> np.ndarray:
    """
    Bid intensity shape function.

    B^b(t, p, pi) = (2*pi/(pi+p))^nu * exp(-k(t)*(p-pi))

    p and pi may be broadcast-compatible arrays.
    """
    k = spread_sensitivity(t, prm)
    ratio = 2.0 * pi / (pi + p)
    return (ratio ** prm.nu) * np.exp(-k * (p - pi))


def B_ask(
    t: float | np.ndarray,
    p: np.ndarray,
    pi: np.ndarray,
    prm: ModelParams,
) -> np.ndarray:
    """
    Ask intensity shape function.

    B^a(t, p, pi) = (2*(1-pi)/(2-pi-p))^nu * exp(-k(t)*(pi-p))

    p and pi may be broadcast-compatible arrays.
    """
    k = spread_sensitivity(t, prm)
    ratio = 2.0 * (1.0 - pi) / (2.0 - pi - p)
    return (ratio ** prm.nu) * np.exp(-k * (pi - p))


def Lambda_bid(
    t: float | np.ndarray,
    p: np.ndarray,
    pi: np.ndarray,
    prm: ModelParams,
) -> np.ndarray:
    """
    Total bid execution intensity.

    Lambda^b(t, p, pi) = A(t, p) * B^b(t, p, pi)
    """
    return activity(t, p, prm) * B_bid(t, p, pi, prm)


def Lambda_ask(
    t: float | np.ndarray,
    p: np.ndarray,
    pi: np.ndarray,
    prm: ModelParams,
) -> np.ndarray:
    """
    Total ask execution intensity.

    Lambda^a(t, p, pi) = A(t, p) * B^a(t, p, pi)
    """
    return activity(t, p, prm) * B_ask(t, p, pi, prm)


# ---------------------------------------------------------------------------
# Terminal penalty
# ---------------------------------------------------------------------------

def terminal_penalty(p: np.ndarray, q: float | np.ndarray, prm: ModelParams) -> np.ndarray:
    """
    Terminal inventory penalty.

    Phi(p, q) = -gamma_T * q^2 * p*(1-p)
    """
    return -prm.gamma_T * (q ** 2) * p * (1.0 - p)


# ---------------------------------------------------------------------------
# Precomputed intensity tables for vectorised Hamiltonian evaluation
# ---------------------------------------------------------------------------

def precompute_intensity_tables(
    t: float,
    p_grid: np.ndarray,
    pi_grid: np.ndarray,
    prm: ModelParams,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Precompute Lambda^b and Lambda^a tables over (p_grid, pi_grid).

    Returns
    -------
    Lb : shape (Np+1, n_quotes)  — Lambda^b(t, p_j, pi_k)
    La : shape (Np+1, n_quotes)  — Lambda^a(t, p_j, pi_k)
    """
    # Shape broadcasting: p_grid[:, None], pi_grid[None, :]
    p = p_grid[:, None]   # (Np+1, 1)
    pi = pi_grid[None, :] # (1, n_quotes)

    # Bid: guard against pi+p==0 (impossible for pi,p>0)
    Lb = Lambda_bid(t, p, pi, prm)

    # Ask: guard against 2-pi-p==0 (pi+p==2 only if both ==1, which is outside [p_min,p_max])
    La = Lambda_ask(t, p, pi, prm)

    # Clip NaN/Inf arising from edge-grid points (pi=0 makes B_bid=0, pi=1 makes B_ask=0)
    Lb = np.nan_to_num(Lb, nan=0.0, posinf=0.0, neginf=0.0)
    La = np.nan_to_num(La, nan=0.0, posinf=0.0, neginf=0.0)

    return Lb, La
