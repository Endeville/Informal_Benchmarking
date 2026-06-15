"""
Corrected / formal leave-one-out (LOO) benchmarking.

For each observed covariate X_j, treat it as if it were the "missing" A:
  1. Remove X_j from the short regression  →  X_{-j} are the controls
  2. Compute benchmark C_Y² and C_D² using X_j as the mock confounder,
     with X_j's partial R² computed against X_{-j} (not the full X).
     Leaving X_j out and recomputing its partial R² against X_{-j} is
     what makes this the corrected (not informal) procedure — the benchmark
     strength of X_j is measured in the same restricted set that would be
     used if X_j were truly absent.
  3. Compute benchmark B = √(C_Y² · C_D² · S²)

Interpretation: B is the OVB bound you would face if the hidden confounder A
were exactly as powerful as X_j in explaining both D and Y.
"""

import numpy as np
from ovb_formula import compute_S2, compute_C_Y2, compute_C_D2, compute_partial_R2


def loo_benchmark(Y, D, X_matrix, *, mock_indices=None,
                  A_true=None, A_D_true=None, A_Y_true=None):
    """
    Parameters
    ----------
    Y, D          : 1-D arrays
    X_matrix      : 2-D array, shape (n, p),  p >= 2
    mock_indices  : list of int, optional — restrict LOO to these column indices.
                    Default: all p columns.
    A_true        : (n,) or (n, k) array, optional — single-channel true confounder.
                    When supplied, oracle entry uses A_true for both C_D2 and C_Y2.
    A_D_true      : (n,) or (n, k) array, optional — treatment channel of the true
                    confounder (two-channel mode).  Must be paired with A_Y_true.
    A_Y_true      : (n,) or (n, k) array, optional — outcome channel of the true
                    confounder (two-channel mode).  Must be paired with A_D_true.

    Priority: if A_D_true and A_Y_true are both given, two-channel oracle is used
    (C_D2 from A_D_true, C_Y2 from A_Y_true).  A_true is ignored in that case.
    If only A_true is given, single-channel oracle (current behavior).

    Returns
    -------
    results  : list of dicts, one per mock covariate (plus optional oracle entry at end)
    S2_full  : float — S² from the full short regression (all X included)
    B_max    : float — max B across LOO mock entries (oracle excluded)
    """
    n, p = X_matrix.shape
    if p < 2:
        raise ValueError("LOO requires at least 2 covariates in X.")

    indices = list(mock_indices) if mock_indices is not None else list(range(p))

    S2_full = compute_S2(Y, D, X_matrix)

    # Resolve oracle mode
    _two_channel = (A_D_true is not None) and (A_Y_true is not None)
    if _two_channel:
        A_col_D = np.reshape(A_D_true, (n, -1))
        A_col_Y = np.reshape(A_Y_true, (n, -1))
        A_col   = A_col_D   # used for per-covariate true_k_* benchmarks (D-channel)
    else:
        A_col = np.reshape(A_true, (n, -1)) if A_true is not None else None
        A_col_D = A_col
        A_col_Y = A_col

    results = []
    for j in indices:
        A_mock      = X_matrix[:, j]
        X_remainder = np.delete(X_matrix, j, axis=1)

        C_Y2 = compute_C_Y2(Y, D, X_remainder, A_mock)
        C_D2 = compute_C_D2(D, X_remainder, A_mock)
        B2   = C_Y2 * C_D2 * S2_full

        entry = {
            "covariate": f"X_{j + 1}",
            "C_Y2": C_Y2,
            "C_D2": C_D2,
            "B2":   B2,
            "B":    np.sqrt(B2),
        }

        if A_col is not None:
            # True partial R² of A with D and Y controlling for X_{-j}
            true_R2_D_A = compute_partial_R2(D, X_remainder, A_col)
            true_R2_Y_A = compute_partial_R2(Y, np.column_stack([D, X_remainder]), A_col)
            # Benchmark partial R² for X_j (C_Y2 is already R²(Y~Xj|D,X_{-j}))
            R2_D_Xj = compute_partial_R2(D, X_remainder, A_mock)  # η² before C_D2 transform
            # true_k_D and true_k_Y: how much stronger is A than X_j in each model
            entry["true_k_D"] = true_R2_D_A / R2_D_Xj if R2_D_Xj > 1e-10 else np.nan
            entry["true_k_Y"] = true_R2_Y_A / C_Y2    if C_Y2    > 1e-10 else np.nan
        else:
            entry["true_k_D"] = np.nan
            entry["true_k_Y"] = np.nan

        results.append(entry)

    non_oracle = results  # before oracle entry is appended
    B_max = max(r["B"] for r in non_oracle) if non_oracle else 0.0

    if A_col is not None or _two_channel:
        # Anchor to the covariate that sets B_max — the one whose benchmark bound
        # the coverage analysis is about. nanmax would pick the weakest X_j (where
        # A/X_j ratio is highest), which is the wrong end for the coverage story.
        bmax_idx = max(range(len(non_oracle)), key=lambda i: non_oracle[i]["B"])
        true_k_D_worst = float(non_oracle[bmax_idx]["true_k_D"])
        true_k_Y_worst = float(non_oracle[bmax_idx]["true_k_Y"])
        # Two-channel: C_D2 from treatment channel, C_Y2 from outcome channel.
        # Single-channel: both from A_col (backward-compatible).
        C_Y2_o = compute_C_Y2(Y, D, X_matrix, A_col_Y)
        C_D2_o = compute_C_D2(D, X_matrix, A_col_D)
        B2_o   = C_Y2_o * C_D2_o * S2_full
        results.append({
            "covariate": "A_true",
            "C_Y2":    C_Y2_o,
            "C_D2":    C_D2_o,
            "B2":      B2_o,
            "B":       np.sqrt(B2_o),
            "true_k_D": np.nan,
            "true_k_Y": np.nan,
            "oracle":  True,
        })
    else:
        true_k_D_worst = np.nan
        true_k_Y_worst = np.nan

    return results, S2_full, B_max, true_k_D_worst, true_k_Y_worst
