"""
Parameter manifests and grid definitions for HJB prediction-market market-maker.

Baseline parameterization matches the paper exactly.  Numerical resolution
parameters (Nt, Np, n_quotes, tol, max_iter) are documented here because
the paper omits them; chosen values reflect a convergence study described
in RESULTS.md.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Dict


# ---------------------------------------------------------------------------
# Model parameter dataclass
# ---------------------------------------------------------------------------

@dataclass
class ModelParams:
    """Container for all model and numerical parameters."""

    # --- time horizon ---
    T: float = 1.0

    # --- latent volatility parameters ---
    sigma_0: float = 0.6
    sigma_1: float = 0.3
    sigma_2: float = 0.1
    eta: float = 3.0

    # --- activity parameters ---
    A_0: float = 100.0
    A_1: float = 150.0
    xi: float = 2.0
    nu: float = 1.0

    # --- spread-sensitivity parameters ---
    k_0: float = 35.0
    k_1: float = 50.0
    kappa: float = 1.5

    # --- risk-aversion parameters (baseline) ---
    gamma: float = 4e-3
    gamma_T: float = 1e-3

    # --- inventory parameters ---
    Q: float = 100.0       # maximum |inventory|
    Delta: float = 10.0    # trade size

    # --- price grid bounds ---
    p_min: float = 1e-3
    p_max: float = 1.0 - 1e-3

    # --- numerical resolution (documented choice, paper omits these) ---
    Nt: int = 200          # number of time steps in [0, T]
    Np: int = 100          # number of price-grid intervals (Np+1 nodes)
    n_quotes: int = 401    # number of candidate quotes in [0, 1]
    tol: float = 1e-6      # fixed-point sup-norm tolerance
    max_iter: int = 200    # maximum fixed-point iterations per time step

    # --- fixed-point iteration stabilisation (paper omits; convergence study) ---
    # omega:  under-relaxation factor for plain Picard iteration (legacy; kept for
    #         compatibility; not used when m_aa > 0).
    # z_clip: clip bound for shadow values z_b, z_a before H^b/H^a multiply.
    #         z_clip=50 gives z*Lambda_max ~ 50*1.8e22 = 9e23 << float64_max.
    # m_aa:   Anderson acceleration memory depth.  0 disables AA (pure Picard).
    # beta_aa: AA mixing parameter.  MUST equal omega so that the AA base step
    #          equals the Picard step; the inner norm guard then limits the AA
    #          correction to max_step_ratio × Picard step.  With omega=0.1 and
    #          max_step_ratio=3, the correction is bounded by 0.2 × ‖f‖₂.
    omega:   float = 0.1
    z_clip:  float = 50.0
    m_aa:    int   = 5
    beta_aa: float = 0.1   # must equal omega (see comment above)

    def __post_init__(self) -> None:
        # Derived inventory grid
        n_q = int(round(2 * self.Q / self.Delta)) + 1
        self.q_grid: np.ndarray = np.linspace(-self.Q, self.Q, n_q)
        # number of inventory states
        self.Nq: int = len(self.q_grid)  # 21 for Q=100, Delta=10

        # Uniform time grid on [0, T]
        self.t_grid: np.ndarray = np.linspace(0.0, self.T, self.Nt + 1)
        self.h: float = self.T / self.Nt  # time step

        # Uniform price grid on [p_min, p_max]
        self.p_grid: np.ndarray = np.linspace(self.p_min, self.p_max, self.Np + 1)
        self.dp: float = (self.p_max - self.p_min) / self.Np

        # Candidate quote grid on [0, 1]
        self.pi_grid: np.ndarray = np.linspace(0.0, 1.0, self.n_quotes)


def baseline_params() -> ModelParams:
    """Return the paper's baseline parameterization."""
    return ModelParams()


def risk_sensitivity_configs() -> Dict[str, ModelParams]:
    """
    Return the four risk-aversion combinations used in Figure 4 / robustness block.

    Combinations: (gamma_low/high, gamma_T_low/high)
    gamma_low=1e-3, gamma_high=1e-2
    gamma_T_low=2e-4, gamma_T_high=2e-3
    """
    gamma_low, gamma_high = 1e-3, 1e-2
    gamma_T_low, gamma_T_high = 2e-4, 2e-3

    configs: Dict[str, ModelParams] = {}
    for gname, g in [("low", gamma_low), ("high", gamma_high)]:
        for gtname, gt in [("low", gamma_T_low), ("high", gamma_T_high)]:
            key = f"gamma_{gname}_gammaT_{gtname}"
            configs[key] = ModelParams(gamma=g, gamma_T=gt)
    return configs
