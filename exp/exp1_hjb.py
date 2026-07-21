"""
Experiment 1: Deterministic numerical replication of the HJB optimal
quote surfaces for a prediction-market market maker.

Runs:
  1. Baseline HJB solve.
  2. Generates Figures 1-4.
  3. Runs internal validation checks.
  4. Robustness block over four (gamma, gamma_T) combinations.
  5. Saves V tensor and quote surfaces to results/hjb_solution.npz.
"""

from __future__ import annotations
import sys
import os
import time
import logging

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.params import baseline_params, risk_sensitivity_configs
from src.hjb import solve_hjb
from src.diagnostics import (
    compute_spread,
    compute_skew,
    validate_solution,
    print_validation_report,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Figure helpers
# ---------------------------------------------------------------------------

def figure1_spread_vs_time(
    spread: np.ndarray,   # (Nt+1, Np+1, Nq)
    prm,
    save_path: str,
) -> None:
    """
    Figure 1: spread at q=0 vs time for p in {0.10,0.15,0.20,0.25,0.30,0.50}.
    """
    qi_zero = int(np.argmin(np.abs(prm.q_grid)))
    p_targets = [0.10, 0.15, 0.20, 0.25, 0.30, 0.50]

    fig, ax = plt.subplots(figsize=(8, 5))
    cmap = plt.get_cmap("tab10")

    for idx, p_tgt in enumerate(p_targets):
        pi_p = int(np.argmin(np.abs(prm.p_grid - p_tgt)))
        s_vals = spread[:, pi_p, qi_zero]  # (Nt+1,)
        ax.plot(
            prm.t_grid, s_vals,
            label=f"p={p_tgt:.2f}",
            color=cmap(idx),
            linewidth=1.5,
        )

    ax.set_xlabel("Time t")
    ax.set_ylabel("Spread  $\\pi^a - \\pi^b$")
    ax.set_title("Figure 1: Spread vs Time at q=0")
    ax.legend(fontsize=9)
    ax.set_xlim(0, prm.T)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Saved Figure 1 → %s", save_path)


def figure2_skew_vs_price(
    skew: np.ndarray,   # (Nt+1, Np+1, Nq)
    prm,
    save_path: str,
) -> None:
    """
    Figure 2: skew at t=0 vs price for q in {-50,-25,0,25,50}.
    """
    t_idx = 0   # t=0 (first time step)
    q_targets = [-50.0, -25.0, 0.0, 25.0, 50.0]

    fig, ax = plt.subplots(figsize=(8, 5))
    cmap = plt.get_cmap("RdYlBu")
    cols = [cmap(i / (len(q_targets) - 1)) for i in range(len(q_targets))]

    for col, q_tgt in zip(cols, q_targets):
        qi = int(np.argmin(np.abs(prm.q_grid - q_tgt)))
        s_vals = skew[t_idx, :, qi]
        ax.plot(
            prm.p_grid, s_vals,
            label=f"q={int(q_tgt)}",
            color=col,
            linewidth=1.5,
        )

    ax.axhline(0, color="k", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Price p")
    ax.set_ylabel("Skew  $\\frac{1}{2}(\\pi^a+\\pi^b) - p$")
    ax.set_title("Figure 2: Skew vs Price at t=0")
    ax.legend(fontsize=9)
    ax.set_xlim(prm.p_min, prm.p_max)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Saved Figure 2 → %s", save_path)


def figure3_skew_heatmap(
    skew: np.ndarray,   # (Nt+1, Np+1, Nq)
    prm,
    save_path: str,
    title: str = "Figure 3: Skew Heatmap at p=0.5",
) -> None:
    """
    Figure 3: heatmap of skew at p=0.5 over (t, q) with symlog colour scale.
    """
    pi_mid = int(np.argmin(np.abs(prm.p_grid - 0.5)))
    skew_slice = skew[:, pi_mid, :].T   # (Nq, Nt+1)

    fig, ax = plt.subplots(figsize=(9, 5))

    vmax = np.nanmax(np.abs(skew_slice))
    norm = mcolors.SymLogNorm(linthresh=0.01, linscale=0.5, vmin=-vmax, vmax=vmax)
    im = ax.pcolormesh(
        prm.t_grid, prm.q_grid, skew_slice,
        cmap="RdBu_r", norm=norm, shading="auto",
    )
    cbar = fig.colorbar(im, ax=ax, label="Skew", extend="both")
    ax.set_xlabel("Time t")
    ax.set_ylabel("Inventory q")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Saved heatmap → %s", save_path)


def figure4_robustness_heatmaps(save_dir: str) -> None:
    """
    Figure 4: skew heatmap for all four (gamma, gamma_T) combinations.
    """
    configs = risk_sensitivity_configs()

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=True, sharex=True)
    axes = axes.flatten()

    for ax_i, (name, prm_cfg) in enumerate(configs.items()):
        logger.info("Robustness: solving HJB for config '%s' ...", name)
        V_r, pb_r, pa_r = solve_hjb(prm_cfg)
        skew_r = compute_skew(pb_r, pa_r, prm_cfg.p_grid)
        pi_mid = int(np.argmin(np.abs(prm_cfg.p_grid - 0.5)))
        skew_slice = skew_r[:, pi_mid, :].T

        vmax = np.nanmax(np.abs(skew_slice))
        norm = mcolors.SymLogNorm(linthresh=0.01, linscale=0.5, vmin=-vmax, vmax=vmax)
        im = axes[ax_i].pcolormesh(
            prm_cfg.t_grid, prm_cfg.q_grid, skew_slice,
            cmap="RdBu_r", norm=norm, shading="auto",
        )
        label = name.replace("_", " ")
        axes[ax_i].set_title(label, fontsize=9)
        axes[ax_i].set_xlabel("t")
        axes[ax_i].set_ylabel("q")
        fig.colorbar(im, ax=axes[ax_i], label="Skew")

    fig.suptitle("Figure 4: Skew Heatmap Robustness (p=0.5)")
    fig.tight_layout()
    path4 = os.path.join(save_dir, "figure4_robustness.png")
    fig.savefig(path4, dpi=150)
    plt.close(fig)
    logger.info("Saved Figure 4 → %s", path4)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_exp1() -> None:
    logger.info("=" * 60)
    logger.info("Experiment 1: HJB solve and figure generation")
    logger.info("=" * 60)

    prm = baseline_params()
    logger.info(
        "Numerical settings: Nt=%d Np=%d n_quotes=%d tol=%.1e max_iter=%d",
        prm.Nt, prm.Np, prm.n_quotes, prm.tol, prm.max_iter,
    )

    t0 = time.time()
    V, pi_b_surf, pi_a_surf = solve_hjb(prm)
    elapsed = time.time() - t0
    logger.info("HJB solve completed in %.1f s", elapsed)

    # --- Spread and Skew surfaces ---
    spread = compute_spread(pi_b_surf, pi_a_surf)
    skew   = compute_skew(pi_b_surf, pi_a_surf, prm.p_grid)

    # --- Figure 1: spread vs time ---
    figure1_spread_vs_time(
        spread, prm,
        save_path=os.path.join(RESULTS_DIR, "figure1_spread_vs_time.png"),
    )

    # --- Figure 2: skew vs price ---
    figure2_skew_vs_price(
        skew, prm,
        save_path=os.path.join(RESULTS_DIR, "figure2_skew_vs_price.png"),
    )

    # --- Figure 3: skew heatmap ---
    figure3_skew_heatmap(
        skew, prm,
        save_path=os.path.join(RESULTS_DIR, "figure3_skew_heatmap.png"),
    )

    # --- Validation ---
    val_results = validate_solution(V, pi_b_surf, pi_a_surf, prm)
    print_validation_report(val_results)

    # --- Save solution ---
    npz_path = os.path.join(RESULTS_DIR, "hjb_solution.npz")
    np.savez_compressed(
        npz_path,
        V=V,
        pi_b_surf=pi_b_surf,
        pi_a_surf=pi_a_surf,
        spread=spread,
        skew=skew,
        t_grid=prm.t_grid,
        p_grid=prm.p_grid,
        q_grid=prm.q_grid,
        Nt=prm.Nt,
        Np=prm.Np,
        n_quotes=prm.n_quotes,
        tol=prm.tol,
        max_iter=prm.max_iter,
        runtime_s=elapsed,
    )
    logger.info("Saved HJB solution → %s", npz_path)

    # --- Figure 4: Robustness ---
    figure4_robustness_heatmaps(RESULTS_DIR)

    # --- Print summary stats ---
    qi_zero = int(np.argmin(np.abs(prm.q_grid)))
    pi_mid  = int(np.argmin(np.abs(prm.p_grid - 0.5)))
    print("\n--- Summary diagnostics ---")
    print(f"Spread at (t=0, p=0.5, q=0):  {spread[0, pi_mid, qi_zero]:.4f}")
    print(f"Spread at (t=T, p=0.5, q=0):  {spread[prm.Nt-1, pi_mid, qi_zero]:.4f}")
    print(f"Skew   at (t=0, p=0.5, q=0):  {skew[0, pi_mid, qi_zero]:.4f}")

    logger.info("Experiment 1 complete.")


if __name__ == "__main__":
    run_exp1()
