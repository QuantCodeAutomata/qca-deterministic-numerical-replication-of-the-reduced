"""
Performance metrics for Monte Carlo comparison.

Sign convention (matching paper Table 2):
  - VaR and ES are reported as positive downside-loss magnitudes.
  - Loss L = -PnL
  - VaR_5%  = quantile_95%(L)  =  -quantile_5%(PnL)
  - ES_5%   = E[L | L >= VaR_5%]  =  -E[PnL | PnL <= quantile_5%(PnL)]
"""

from __future__ import annotations
from typing import Dict

import numpy as np
import pandas as pd


def compute_metrics(pnl: np.ndarray) -> Dict[str, float]:
    """
    Compute summary statistics for a PnL array.

    Parameters
    ----------
    pnl : (n_paths,)

    Returns
    -------
    dict with keys: mean, std, var5, es5
    """
    mean_pnl = float(np.mean(pnl))
    std_pnl  = float(np.std(pnl, ddof=1))

    # VaR and ES at 5% level
    q5 = float(np.quantile(pnl, 0.05))
    var5 = -q5                              # positive loss magnitude
    tail = pnl[pnl <= q5]
    es5  = float(-np.mean(tail)) if len(tail) > 0 else var5

    return {"mean": mean_pnl, "std": std_pnl, "var5": var5, "es5": es5}


def compute_inventory_metric(q_T: np.ndarray) -> float:
    """Average absolute terminal inventory."""
    return float(np.mean(np.abs(q_T)))


def build_table2(
    pnl_opt: np.ndarray,
    pnl_bench: np.ndarray,
    qT_opt: np.ndarray,
    qT_bench: np.ndarray,
) -> pd.DataFrame:
    """
    Assemble Table 2 comparison.

    Returns
    -------
    pd.DataFrame with columns: metric, Benchmark, Optimal
    """
    m_opt   = compute_metrics(pnl_opt)
    m_bench = compute_metrics(pnl_bench)

    avg_q_opt   = compute_inventory_metric(qT_opt)
    avg_q_bench = compute_inventory_metric(qT_bench)

    rows = [
        ("Mean PnL",          m_bench["mean"],  m_opt["mean"]),
        ("Std PnL",           m_bench["std"],   m_opt["std"]),
        ("Avg |q_T|",         avg_q_bench,       avg_q_opt),
        ("VaR 5%",            m_bench["var5"],  m_opt["var5"]),
        ("ES 5%",             m_bench["es5"],   m_opt["es5"]),
    ]

    df = pd.DataFrame(rows, columns=["Metric", "Benchmark (Myopic)", "Optimal (HJB)"])

    # Paper targets for reference
    paper_bench = [12.47, 28.11, 49.37, 32.41, 40.50]
    paper_opt   = [12.39, 10.34, 15.23,  4.20,  9.68]
    df["Paper Benchmark"] = paper_bench
    df["Paper Optimal"]   = paper_opt

    return df
