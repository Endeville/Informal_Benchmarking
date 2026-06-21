"""
Core OVB bias-bound formulas from Corollary 1 (Chernozhukov et al., 2024).

Implements the squared bias bound  B² = C_Y² · C_D² · S²  and derived
practitioner-facing statistics (RV_α, adjusted estimate, adjusted t-statistic).
All computations use ordinary OLS with a fast QR path; no external regression
library is required for the core math (statsmodels is imported for callers only).

  S²   = E(Y - g_s)² · E[α_s²]          -- identifiable from short data alone
  C_Y² = η²_{Y ~ A | D, X}              -- partial R² of A with outcome
  C_D² = η²_{D ~ A | X} / (1 - η²)     -- precision gain of A in treatment

The bound satisfies |θ_s - θ|² ≤ B².  LOO benchmarking (loo_benchmark.py)
plugs observed covariates in for A to obtain an empirical upper bound.

NOTE on C_Y²: must be computed as (RSS_short - RSS_long) / RSS_short, NOT as
R²(Y_resid ~ A). The two differ when A is correlated with D (the usual case).
"""

import warnings
import numpy as np
import statsmodels.api as sm  # kept for external callers; internal paths use numpy below


def _ols_resid(y, X_nc):
    """OLS residuals of y ~ [1, X_nc] via QR. 4× faster than statsmodels."""
    n = len(y)
    Xc = np.empty((n, (X_nc.shape[1] if X_nc.ndim == 2 else 1) + 1))
    Xc[:, 0] = 1.0
    if X_nc.ndim == 1:
        Xc[:, 1] = X_nc
    else:
        Xc[:, 1:] = X_nc
    Q, _ = np.linalg.qr(Xc, mode='reduced')
    return y - Q @ (Q.T @ y)


def _rss(Y, X_regressors):
    r = _ols_resid(Y, X_regressors)
    return float(r @ r)


def _partial_R2(y, X, A):
    """η²_{y ~ A | X} = (RSS_without_A - RSS_with_A) / RSS_without_A."""
    rss_short = _rss(y, X)
    rss_long  = _rss(y, np.column_stack([X, A]))
    return (rss_short - rss_long) / rss_short


def compute_partial_R2(y, X, A) -> float:
    """Partial R² of A with y, controlling for X.

    η²_{y ~ A | X} = (RSS_without_A - RSS_with_A) / RSS_without_A

    Public wrapper used by loo_benchmark for the true_k computation.
    Works for scalar A (n,) or multi-column A (n, k).
    """
    return _partial_R2(y, X, A)


def compute_S2(Y, D, X) -> float:
    """
    S² = E(Y - g_s)² · E[α_s²]

    Identifiable from observed data; the scale factor in the bias bound.
      Y_res = Y - g_s         (short outcome regression residuals)
      D_res = D - E[D|X]      (residualised treatment)
      E[α_s²] = 1/E[D_res²]  since α_s = D_res / E[D_res²]
    """
    D_res = _ols_resid(D, X)
    Y_res = _ols_resid(Y, np.column_stack([D, X]))
    return float((Y_res @ Y_res) / (D_res @ D_res))


def compute_C_Y2(Y, D, X, A):
    """
    C_Y² = η²_{Y ~ A | D, X}

    Corollary 1, Equation (7)
    """
    return _partial_R2(Y, np.column_stack([D, X]), A)


def compute_C_D2(D, X, A):
    """
    C_D² = η²_{D ~ A | X} / (1 - η²_{D ~ A | X})

    Corollary 1, Equation (7). Returns np.inf when eta² = 1 (perfect collinearity
    between A_mock and X); B_max = inf and coverage trivially holds — flag this.
    """
    eta2 = _partial_R2(D, X, A)
    if eta2 >= 1.0:
        warnings.warn(
            "compute_C_D2: eta² ≈ 1 (near-perfect collinearity between A_mock and X). "
            "C_D² = ∞, B_max = ∞, coverage trivially passes. Check for collinear covariates.",
            RuntimeWarning, stacklevel=2,
        )
        return np.inf
    return eta2 / (1.0 - eta2)


def compute_B2(Y, D, X, A):
    """
    Full bias bound: B² = C_Y² · C_D² · S²

    Returns a dict with B, B², C_Y², C_D², S².
    """
    S2   = compute_S2(Y, D, X)
    C_Y2 = compute_C_Y2(Y, D, X, A)
    C_D2 = compute_C_D2(D, X, A)
    B2   = C_Y2 * C_D2 * S2
    return {
        "B2":   B2,
        "B":    np.sqrt(B2),
        "C_Y2": C_Y2,
        "C_D2": C_D2,
        "S2":   S2,
    }


def compute_B2_oracle(Y, D, X, A_true):
    """
    Bias bound using the true hidden confounder (god-mode access).

    Identical to compute_B2 but explicitly named to distinguish oracle use from
    LOO mock use. In simulations, compare this against B_max from loo_benchmark()
    to see how much the LOO approximation costs.
    """
    return compute_B2(Y, D, X, A_true)


def compute_f_alpha(tau_hat, se, S2, alpha=0.05, df=None):
    """
    Adjusted partial Cohen's f_α: max(0, |τ̂| − z·SE) / √S².

    NOT a robustness value — this quantity is unbounded and lives in Cohen's f space,
    not partial-R² space. Use compute_RV_alpha_canonical for the actual RV.

    Retained for the Chernozhukov (2024) symmetric-parameterization comparison table.

    df : residual degrees of freedom; if provided uses t(df) critical value instead of z.
    """
    if df is not None:
        from scipy.stats import t as t_dist
        z = t_dist.ppf(1 - alpha / 2, df)
    else:
        from scipy.stats import norm
        z = norm.ppf(1 - alpha / 2)
    lower_ci = abs(tau_hat) - z * se
    return max(0.0, lower_ci) / np.sqrt(max(S2, 1e-15))


def compute_partial_R2_DY(Y, D, X) -> float:
    """
    Partial R² of treatment D with outcome Y, after controlling for X.

    η²_{Y ~ D | X} = (RSS_X - RSS_{X,D}) / RSS_X

    Practitioner-observable quantity from the short regression. High values mean
    D and Y are strongly associated beyond what X explains.
    """
    return _partial_R2(Y, X, D)


def compute_RV_q(tau_hat: float, S2: float) -> float:
    """
    Robustness Value for the point estimate (C&H 2020, RV_q with q=1).

    Minimum equal partial-R² (C_Y²=C_D²=k) such that the bias bound equals
    |τ̂|, i.e., a confounder of strength k could fully explain away the point
    estimate.  Always ≥ RV_α because erasing the estimate requires less
    confounding than erasing significance.
    """
    f = abs(tau_hat) / np.sqrt(max(S2, 1e-15))
    return 0.5 * (np.sqrt(f**4 + 4 * f**2) - f**2)


def compute_RV_alpha_canonical(tau_hat, se, S2, alpha=0.05, df=None):
    """
    Canonical C&H (2020) significance-based Robustness Value.

    Closed form from Cinelli & Hazlett (2020) / sensemakr:
        f_α = max(0, |τ̂| − z·SE) / √S²
        RV_α = ½(√(f_α⁴ + 4f_α²) − f_α²)

    RV_α ∈ [0, 1] is the minimum equal partial-R² (C_Y²=C_D²=k) such that
    B = |τ̂| − z·SE at C_Y²=C_D²=k.  This is the headline number sensemakr reports.

    df : residual degrees of freedom; if provided uses t(df) critical value instead of z.
    """
    if df is not None:
        from scipy.stats import t as t_dist
        z = t_dist.ppf(1 - alpha / 2, df)
    else:
        from scipy.stats import norm
        z = norm.ppf(1 - alpha / 2)
    f = max(0.0, abs(tau_hat) - z * se) / np.sqrt(max(S2, 1e-15))
    return 0.5 * (np.sqrt(f**4 + 4 * f**2) - f**2)


def compute_adjusted_estimate(tau_hat: float, B: float) -> float:
    """
    Worst-case adjusted point estimate after removing the LOO bias bound.

    Returns τ̂ − sign(τ̂)·B. Allows sign-flip (negative result means the bound
    fully explains and reverses the estimate — the key diagnostic signal).
    """
    return tau_hat - np.sign(tau_hat) * B


def compute_adjusted_t(tau_hat: float, se: float, B: float) -> float:
    """
    Adjusted t-statistic: t-stat after removing the worst-case bias bound.

    Returns (τ̂ − sign(τ̂)·B) / SE. Negative when B > |τ̂|, and crosses zero
    at the cliff. NOTE: uses the original short-regression SE as a conservative
    denominator — a tighter SE from the long model would strengthen the signal.
    """
    return (tau_hat - np.sign(tau_hat) * B) / max(se, 1e-15)
