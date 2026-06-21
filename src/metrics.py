"""
Sweep-level evaluation metrics for OVB sensitivity analysis experiments.

Accepts per-trial arrays of shape (n_multipliers, n_trials) and returns
(n_multipliers,) sweep summaries for cross-experiment comparison.

  cliff_location       — shared interpolated cliff metric (cliff_m, cliff_r)
  sign_error_rate      — fraction of trials with sign(τ̂) ≠ sign(τ_true)
  bound_efficiency     — mean B_max/|τ̂| and (B_max − |OVB|) on valid trials
  decision_quality     — false-reassurance and false-alarm rates for an RV rule
  sweep_auc            — AUC of a diagnostic score vs. coverage-failure label
  compute_sweep_metrics — convenience wrapper returning all Layer-1 metrics at once
"""
import numpy as np


# ── Cliff location (shared standard) ─────────────────────────────────────────

def cliff_location(
    multipliers,
    coverage_pct,
    r_values=None,
    level: float = 50.0,
) -> tuple:
    """Locate the descending crossing of `level`% coverage by linear interpolation.

    Returns (cliff_m, cliff_r) where cliff_m is the interpolated multiplier where
    mean coverage first descends through `level`%, and cliff_r is mean r linearly
    interpolated at cliff_m.  Returns (nan, nan) if coverage never crosses `level`.

    multipliers  : (n_multipliers,)  m values, monotone ascending
    coverage_pct : (n_multipliers,)  coverage in % in [0, 100]
    r_values     : (n_multipliers,)  mean r = B_oracle/B_max per multiplier, or None
    level        : coverage threshold in % (default 50.0)
    """
    ms  = np.asarray(multipliers, dtype=float)
    cov = np.asarray(coverage_pct, dtype=float)
    r   = np.asarray(r_values, dtype=float) if r_values is not None else None

    for i in range(len(cov) - 1):
        if cov[i] >= level > cov[i + 1]:
            frac    = (level - cov[i]) / (cov[i + 1] - cov[i])
            cliff_m = float(ms[i] + frac * (ms[i + 1] - ms[i]))
            if r is None:
                return cliff_m, np.nan
            cliff_r = float(r[i] + frac * (r[i + 1] - r[i]))
            return cliff_m, cliff_r

    return np.nan, np.nan


# ── Per-multiplier summaries ──────────────────────────────────────────────────

def sign_error_rate(tau_short: np.ndarray, tau_true: float) -> np.ndarray:
    """Fraction of trials per multiplier where sign(τ̂_short) ≠ sign(τ_true).

    tau_short : (n_multipliers, n_trials)
    Returns   : (n_multipliers,)
    """
    return np.mean(np.sign(tau_short) != np.sign(tau_true), axis=1)


def bound_efficiency(
    bmax: np.ndarray,
    tau_hat: np.ndarray,
    ovb: np.ndarray,
) -> tuple:
    """B_max/|τ̂| and (B_max − |OVB|) averaged over valid trials only.

    A trial is "valid" when the bound holds: |OVB| ≤ B_max.
    Returns NaN for multipliers where no valid trials exist.

    bmax, tau_hat, ovb : (n_multipliers, n_trials)
    Returns            : (mean_bound_ratio, mean_excess_slack), each (n_multipliers,)
    """
    valid = ovb <= bmax
    n_m = bmax.shape[0]
    mean_bound_ratio  = np.full(n_m, np.nan)
    mean_excess_slack = np.full(n_m, np.nan)
    for i in range(n_m):
        v = valid[i]
        if v.sum() > 0:
            mean_bound_ratio[i]  = np.nanmean(bmax[i, v] / np.abs(tau_hat[i, v]))
            mean_excess_slack[i] = np.nanmean(bmax[i, v] - ovb[i, v])
    return mean_bound_ratio, mean_excess_slack


def decision_quality(
    declared_robust: np.ndarray,
    ovb: np.ndarray,
    bmax: np.ndarray,
) -> tuple:
    """False-reassurance rate and false-alarm rate per multiplier.

    false_reassurance_rate = P(declared robust | truth not robust)
    false_alarm_rate       = P(declared not robust | truth robust)

    declared_robust : (n_multipliers, n_trials) bool
    ovb, bmax       : (n_multipliers, n_trials)
    Returns         : (frr, far), each (n_multipliers,), NaN where denominator is 0
    """
    truth_robust = ovb <= bmax
    n_m = bmax.shape[0]
    frr = np.full(n_m, np.nan)
    far = np.full(n_m, np.nan)
    for i in range(n_m):
        n_not = (~truth_robust[i]).sum()
        n_yes = truth_robust[i].sum()
        if n_not > 0:
            frr[i] = (declared_robust[i] & ~truth_robust[i]).sum() / n_not
        if n_yes > 0:
            far[i] = (~declared_robust[i] & truth_robust[i]).sum() / n_yes
    return frr, far


# ── Sweep-level AUC ───────────────────────────────────────────────────────────

def _roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Trapezoidal-rule AUC; no sklearn dependency.

    Computes P(score at random positive > score at random negative).
    Returns NaN for degenerate inputs (all one class, or all NaN scores).
    """
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    mask   = ~np.isnan(scores)
    labels, scores = labels[mask], scores[mask]
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    order         = np.argsort(-scores)
    sorted_labels = labels[order]
    tp  = np.cumsum(sorted_labels)
    fp  = np.cumsum(1 - sorted_labels)
    tpr = np.concatenate([[0.0], tp / n_pos])
    fpr = np.concatenate([[0.0], fp / n_neg])
    return float(np.trapezoid(tpr, fpr))


def sweep_auc(
    coverage: np.ndarray,
    score: np.ndarray,
    coverage_threshold: float = 50.0,
) -> float:
    """AUC across the multiplier sweep.

    Oracle label at each multiplier: 1 if coverage < coverage_threshold (bound failing).
    Higher score is interpreted as a stronger "alarm" signal.

    coverage            : (n_multipliers,)  stored as % in [0, 100]
    score               : (n_multipliers,)
    coverage_threshold  : coverage % below which a multiplier is "failing" (default 50)
    Returns             : float AUC in [0, 1], or NaN if all labels are one class.

    Interpretation guide
    ────────────────────
    AUC(ρ)    ≈ 1.0 → ρ reliably rises as coverage fails (expected; ρ > 1 = violation)
    AUC(−RV)  ≈ 1.0 → lower RV_sig tracks coverage failure (use −mean_RV_sig as score)
    """
    labels = (np.asarray(coverage) < coverage_threshold).astype(int)
    return _roc_auc(labels, np.asarray(score))


# ── Convenience wrapper ───────────────────────────────────────────────────────

def compute_sweep_metrics(
    tau_short: np.ndarray,
    bmax: np.ndarray,
    ovb: np.ndarray,
    rv: np.ndarray,
    tau_true: float,
    rv_threshold: float = 0.1,
) -> dict:
    """Compute all Layer-1 metrics from per-trial arrays.

    Inputs (all):   (n_multipliers, n_trials)
    rv_threshold:   RV > rv_threshold ⇒ declared robust by RV rule

    Returns dict of (n_multipliers,) arrays:
      sign_error_rate      — % trials with wrong-sign estimate
      mean_bound_ratio     — mean B_max/|τ̂| on valid trials (NaN when none)
      mean_excess_slack    — mean B_max − |OVB| on valid trials (NaN when none)
      false_reassurance_rv — P(RV > threshold | bound violated)
      false_alarm_rv       — P(RV ≤ threshold | bound holds)
    """
    ser = sign_error_rate(tau_short, tau_true)
    mean_br, mean_es = bound_efficiency(bmax, tau_short, ovb)

    frr_rv, far_rv = decision_quality(rv > rv_threshold, ovb, bmax)

    return {
        'sign_error_rate':      ser,
        'mean_bound_ratio':     mean_br,
        'mean_excess_slack':    mean_es,
        'false_reassurance_rv': frr_rv,
        'false_alarm_rv':       far_rv,
    }
