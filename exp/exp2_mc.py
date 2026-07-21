"""
Experiment 2: Monte Carlo comparison of HJB-optimal vs myopic strategy.

Runs 10,000 paths under both strategies using common random numbers,
computes Table 2 metrics, and generates Figure 5 distribution plots.

Depends on results/hjb_solution.npz from Experiment 1.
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
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.params import baseline_params
from src.simulate import simulate_paths
from src.quotes import precompute_myopic_quotes
from src.metrics import compute_metrics, compute_inventory_metric, build_table2

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Figure 5
# ---------------------------------------------------------------------------

def figure5_distributions(
    pnl_opt: np.ndarray,
    pnl_bench: np.ndarray,
    qT_opt: np.ndarray,
    qT_bench: np.ndarray,
    save_path: str,
) -> None:
    """
    Figure 5: distribution of terminal PnL and terminal inventory for
    both strategies.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # --- PnL distributions ---
    ax = axes[0]
    bins_pnl = np.linspace(
        min(np.percentile(pnl_bench, 1), np.percentile(pnl_opt, 1)),
        max(np.percentile(pnl_bench, 99), np.percentile(pnl_opt, 99)),
        60,
    )
    ax.hist(pnl_bench, bins=bins_pnl, alpha=0.5, label="Benchmark (Myopic)", color="steelblue", density=True)
    ax.hist(pnl_opt,   bins=bins_pnl, alpha=0.5, label="Optimal (HJB)",       color="tomato",    density=True)
    ax.axvline(np.mean(pnl_bench), color="steelblue", linestyle="--", linewidth=1.5, label=f"Bench mean={np.mean(pnl_bench):.2f}")
    ax.axvline(np.mean(pnl_opt),   color="tomato",    linestyle="--", linewidth=1.5, label=f"Opt mean={np.mean(pnl_opt):.2f}")
    ax.set_xlabel("Terminal PnL = $X_T + q_T Y$")
    ax.set_ylabel("Density")
    ax.set_title("Figure 5a: Terminal PnL Distribution")
    ax.legend(fontsize=8)

    # --- Terminal inventory distributions ---
    ax = axes[1]
    bins_q = np.linspace(-105, 105, 43)
    ax.hist(qT_bench, bins=bins_q, alpha=0.5, label="Benchmark (Myopic)", color="steelblue", density=True)
    ax.hist(qT_opt,   bins=bins_q, alpha=0.5, label="Optimal (HJB)",       color="tomato",    density=True)
    ax.set_xlabel("Terminal Inventory $q_T$")
    ax.set_ylabel("Density")
    ax.set_title("Figure 5b: Terminal Inventory Distribution")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Saved Figure 5 → %s", save_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_exp2() -> None:
    logger.info("=" * 60)
    logger.info("Experiment 2: Monte Carlo comparison")
    logger.info("=" * 60)

    prm = baseline_params()

    # --- Load HJB solution ---
    npz_path = os.path.join(RESULTS_DIR, "hjb_solution.npz")
    if not os.path.exists(npz_path):
        logger.info("hjb_solution.npz not found; running Experiment 1 first ...")
        from exp.exp1_hjb import run_exp1
        run_exp1()

    data = np.load(npz_path, allow_pickle=True)
    V         = data["V"]
    pi_b_surf = data["pi_b_surf"]
    pi_a_surf = data["pi_a_surf"]
    logger.info(
        "Loaded V tensor shape=%s  pi_b_surf shape=%s  runtime=%.1f s",
        V.shape, pi_b_surf.shape, float(data["runtime_s"]),
    )

    # --- Precompute myopic quotes ---
    logger.info("Precomputing myopic quote surfaces ...")
    myopic_pb, myopic_pa = precompute_myopic_quotes(prm)

    # --- Run simulation ---
    dt_sim = prm.T / 200.0  # documented: 200 steps per unit time
    logger.info("Simulating 10,000 paths with dt=%.4f ...", dt_sim)

    t0 = time.time()
    sim_results = simulate_paths(
        V, pi_b_surf, pi_a_surf, myopic_pb, myopic_pa, prm,
        n_paths=10_000,
        dt_sim=dt_sim,
        seed=42,
    )
    sim_elapsed = time.time() - t0
    logger.info("Simulation completed in %.1f s", sim_elapsed)

    pnl_opt   = sim_results["pnl_opt"]
    pnl_bench = sim_results["pnl_bench"]
    qT_opt    = sim_results["qT_opt"]
    qT_bench  = sim_results["qT_bench"]

    # --- Table 2 ---
    df_table2 = build_table2(pnl_opt, pnl_bench, qT_opt, qT_bench)
    print("\n" + "=" * 70)
    print("Table 2: Monte Carlo Performance Comparison")
    print("=" * 70)
    print(df_table2.to_string(index=False, float_format="%.2f"))
    print("=" * 70)

    # Save table
    df_table2.to_csv(os.path.join(RESULTS_DIR, "table2_mc_comparison.csv"), index=False)
    logger.info("Saved Table 2 → results/table2_mc_comparison.csv")

    # --- Figure 5 ---
    figure5_distributions(
        pnl_opt, pnl_bench, qT_opt, qT_bench,
        save_path=os.path.join(RESULTS_DIR, "figure5_distributions.png"),
    )

    # --- Save simulation results ---
    np.savez_compressed(
        os.path.join(RESULTS_DIR, "mc_results.npz"),
        pnl_opt=pnl_opt,
        pnl_bench=pnl_bench,
        qT_opt=qT_opt,
        qT_bench=qT_bench,
        pT=sim_results["pT"],
        Y=sim_results["Y"],
        dt_sim=dt_sim,
        n_steps=sim_results["n_steps"],
    )
    logger.info("Saved Monte Carlo results → results/mc_results.npz")

    # --- Validation ---
    pT  = sim_results["pT"]
    logger.info("Validation checks:")
    logger.info("  Prices in [p_min,p_max]: %s", np.all((pT >= prm.p_min) & (pT <= prm.p_max)))
    logger.info("  Inventory opt in [-Q,Q]: %s", np.all(np.abs(qT_opt) <= prm.Q + 1e-6))
    logger.info("  Inventory bench in [-Q,Q]: %s", np.all(np.abs(qT_bench) <= prm.Q + 1e-6))
    logger.info(
        "  Avg |q_T| opt < bench: %s (%.2f < %.2f)",
        np.mean(np.abs(qT_opt)) < np.mean(np.abs(qT_bench)),
        np.mean(np.abs(qT_opt)),
        np.mean(np.abs(qT_bench)),
    )

    logger.info("Experiment 2 complete.")


if __name__ == "__main__":
    run_exp2()
