# Deterministic Numerical Replication of the Reduced HJB for a Prediction-Market Market Maker

This repository replicates the numerical HJB section of a binary prediction-market
market-making paper.  It contains two experiments:

1. **Experiment 1** — Solve the reduced Hamilton–Jacobi–Bellman PDE numerically,
   extract optimal bid/ask quote surfaces, and reproduce the qualitative figure
   results (Figures 1–4).

2. **Experiment 2** — Monte Carlo comparison of the HJB-optimal strategy against a
   myopic benchmark, replicating Table 2 and Figure 5.

## Repository Structure

```
├── configs/              YAML parameter manifests (baseline, risk-sensitivity)
├── data/                 Placeholder (no external data — fully synthetic)
├── exp/
│   ├── exp1_hjb.py       Experiment 1 runner (HJB solve + figures)
│   └── exp2_mc.py        Experiment 2 runner (Monte Carlo simulation)
├── src/
│   ├── params.py         ModelParams dataclass + grid constructors
│   ├── model.py          All model functions (f, sigma, A, k, intensities, Phi)
│   ├── fd.py             Finite-difference price operator (Neumann BCs)
│   ├── hjb.py            Backward HJB solver with fixed-point iteration + LU reuse
│   ├── quotes.py         Hamiltonian grid-search + quote surface extraction
│   ├── diagnostics.py    Spread/skew surfaces, validation checks
│   └── simulate.py       Vectorised Monte Carlo simulation engine
├── tests/
│   ├── test_model.py     Unit tests for model functions
│   ├── test_fd_hjb.py    Tests for finite-difference operator and HJB solver
│   └── test_mc.py        Tests for simulation and metrics
├── results/              Output figures, NPZ tensors, CSV tables, RESULTS.md
└── AGENTS.md             Persistent implementation notes
```

## Quick Start

```bash
# Install dependencies
pip install numpy scipy matplotlib seaborn pandas

# Run Experiment 1 (HJB solve, ~40 s)
python -m exp.exp1_hjb

# Run Experiment 2 (Monte Carlo, ~1 s — requires results/hjb_solution.npz)
python -m exp.exp2_mc

# Run all tests
pytest tests/ -v
```

## Key Parameters

| Symbol | Value | Description |
|--------|-------|-------------|
| T | 1.0 | Time horizon |
| σ₀, σ₁, σ₂ | 0.6, 0.3, 0.1 | Latent volatility components |
| η | 3 | Volatility time exponent |
| A₀, A₁ | 100, 150 | Activity intensity parameters |
| k₀, k₁ | 35, 50 | Spread sensitivity parameters |
| γ | 4e-3 | Running inventory-risk penalty |
| γ_T | 1e-3 | Terminal inventory-risk penalty |
| Q, Δ | 100, 10 | Inventory bound and trade size |

## Results Summary

See [`results/RESULTS.md`](results/RESULTS.md) for full numerical results.

### Table 2 Highlights

| Metric | Myopic | Optimal | Improvement |
|--------|--------|---------|-------------|
| Std PnL | 27.95 | 10.45 | −62.6% |
| Avg \|q_T\| | 48.66 | 15.32 | −68.5% |
| VaR 5% | 32.46 | 4.71 | −85.5% |
| ES 5% | 39.78 | 9.66 | −75.7% |

## Implementation Notes

- Custom HJB/PDE implementation using **scipy.sparse** (`splu`) for LU factorisation reuse.
- Hamiltonian optimisation via grid search over 401-point quote candidate grid.
- Trilinear interpolation of V via `scipy.interpolate.RegularGridInterpolator`.
- Vectorised Monte Carlo across all 10 000 paths simultaneously.
- No specialised quant-finance package required.
