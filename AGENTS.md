# AGENTS.md — Persistent Implementation Notes

## Project
Prediction-market HJB market-making replication.  
Repo: qca-deterministic-numerical-replication-of-the-reduced

## Repository Layout
- `src/params.py`      — ModelParams dataclass + grid constructors (time, price, inventory, quote)
- `src/model.py`       — f, f_inv, sigma_latent, tilde_sigma, varsigma, activity A, spread k,
                         B^b, B^a, Lambda^b, Lambda^a, terminal penalty Phi
- `src/fd.py`          — build_d2_neumann(): sparse Neumann-BC second-derivative operator
- `src/hjb.py`         — solve_hjb(): backward implicit-Euler + fixed-point iteration, LU reuse
- `src/quotes.py`      — compute_hamiltonians(), extract_quote_surfaces()
- `src/diagnostics.py` — compute_spread_skew(), validate_solution()
- `src/simulate.py`    — simulate_paths(): vectorised MC for 10 000 paths

## Critical Implementation Details

### HJB Solver (src/hjb.py)
- **LU reuse**: scipy.sparse.linalg.splu factorises A_n = I − (h/2) diag(ς²) D₂ once per
  time step; the same SuperLU object is reused for all 21 inventory states × all fixed-point
  iterations at that step.
- **Fixed-point coupling**: H^b and H^a at step n depend on z_b/z_a which depend on V_n,
  so we iterate V_n^(k) → V_n^(k+1) until ‖V_n^(k+1)−V_n^(k)‖_∞ < tol = 1e-6.
- **Inventory constraints**: bid withdrawn (λ^b=0) at q=Q; ask withdrawn (λ^a=0) at q=−Q.
- **Boundary conditions**: homogeneous Neumann at p_min and p_max via ghost-point elimination
  (modify first/last rows of D₂).

### Quote Surfaces (src/quotes.py + src/simulate.py)
- NaN entries are expected and correct:
  - pi_b_surf[…, q_idx_max] = NaN (bid withdrawn at q=Q)
  - pi_a_surf[…, q_idx_min] = NaN (ask withdrawn at q=−Q)
  - both surfaces NaN at t=T (terminal slice)
- **NaN-fill before interpolation**: `_fill_quote_nans()` in simulate.py forward-fills NaN
  slices so RegularGridInterpolator doesn't propagate NaN into interior states.
- Post-interpolation: `np.nan_to_num(..., nan=fallback)` guards added.

### Monte Carlo Simulation (src/simulate.py)
- Fully vectorised across all 10 000 paths.
- Common random numbers: same Brownian shocks + Poisson streams used for both strategies.
- Inventory cap rule: `max_buy = floor((Q−q)/Δ)`, `max_sell = floor((q+Q)/Δ)`.
- Prices clipped to [1e-3, 0.999] after every Euler step.
- Myopic benchmark precomputed on (t, p) grid for speed.

## Numerical Settings (Baseline)
- Nt=200, Np=100, n_quotes=401, tol=1e-6, max_iter=200
- Spread (non-NaN): mean=0.048, max=0.065, min=0.020
- Skew at (t=0, p=0.5, q=0): exactly 0.0

## Test Suite
- 62 tests in tests/ — all pass.
- Tests cover: model functions, FD operator properties, HJB terminal condition,
  quote bounds, inventory constraints, MC validation, VaR/ES computation.

## Known Gotchas
- The price grid is [p_min, p_max] = [1e-3, 0.999] with p_max = 1−1e-3 = 0.999
  (not 1.0−1e-3 computed at float precision; use the literal 0.999).
- varsigma(t,p) = p(1−p)·tilde_sigma(t,p) and must use the PRICE-SPACE tilde_sigma,
  NOT the latent-space sigma.
- HJB runtime: ~41 s; MC runtime: ~1.2 s.
