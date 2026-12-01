"""Sobol indices and the independent base sample from a Saltelli experiment set.

Kept free of matplotlib, so notebooks (src.workbench) can use it without the
`matplotlib.use("Agg")` that the CLI figure modules set at import.

    compute_indices  S1/ST (+95% conf) per factor for each outcome (SALib)
    extract_ab       the independent A and B rows of a Saltelli sample
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from SALib.analyze import sobol


def compute_indices(problem: dict, outcomes: dict, outcome_names: list[str], second_order: bool,
                    seed: int | None = None, verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """(table, indices) for every outcome in outcome_names.

    table has one row per (outcome, factor): S1, S1_conf, ST, ST_conf and
    interaction = ST - S1. indices maps outcome -> {S1, S1_conf, ST, ST_conf}
    arrays in problem["names"] order. An outcome with (near-)zero variance has
    no defined indices; it gets zeros, as the per-combination CSVs always have.
    seed fixes SALib's bootstrap of the confidence intervals.
    """
    k = problem["num_vars"]
    rows, indices = [], {}
    for outcome in outcome_names:
        y = np.asarray(outcomes[outcome], dtype=float)
        if np.var(y) < 1e-30:
            if verbose:
                print(f"  NOTE: {outcome} has (near-)zero variance; indices set to 0.")
            zeros = np.zeros(k)
            si = {"S1": zeros, "S1_conf": zeros, "ST": zeros, "ST_conf": zeros}
        else:
            kw = {} if seed is None else {"seed": seed}
            res = sobol.analyze(problem, y, calc_second_order=second_order, print_to_console=False, **kw)
            si = {key: np.nan_to_num(np.asarray(res[key]), nan=0.0)
                  for key in ("S1", "S1_conf", "ST", "ST_conf")}
        indices[outcome] = si
        for name, s1, s1c, st, stc in zip(problem["names"], si["S1"], si["S1_conf"], si["ST"], si["ST_conf"]):
            rows.append({"outcome": outcome, "factor": name, "S1": s1, "S1_conf": s1c,
                         "ST": st, "ST_conf": stc, "interaction": st - s1})
    return pd.DataFrame(rows), indices


def extract_ab(v: np.ndarray, n_base: int) -> np.ndarray | None:
    """The two independent base matrices A and B out of a Saltelli sample.

    block = rows / N is (2k+2) when second-order indices were computed and
    (k+2) otherwise; A sits at offset 0 and B at offset block-1 in BOTH
    layouts, so this needs no knowledge of k. Returns None if the row count is
    not a clean multiple of N, rather than silently mis-slicing.
    """
    if n_base <= 0 or len(v) % n_base != 0:
        return None
    block = len(v) // n_base
    if block < 3:
        return None
    return np.concatenate([v[0::block], v[block - 1::block]])
