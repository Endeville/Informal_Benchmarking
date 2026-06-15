"""
Robustness contour plot for OVB sensitivity analysis.

Renders a (C_D², C_Y²) contour plot used to communicate LOO sensitivity results
to practitioners.  Consumed by experiment notebooks after calling loo_benchmark().

Each isoline shows all (C_D², C_Y²) pairs where B equals a fixed fraction of |tau_hat|.
The outermost (solid) line is B = |tau_hat| — the danger boundary where the bound
fully explains the estimate. Inner dashed lines show B = 0.75|τ̂|, 0.5|τ̂|, 0.25|τ̂|,
giving the practitioner a sense of how far the LOO benchmark points sit from the boundary.

LOO benchmark points are overlaid as coloured dots; A_true (oracle) as a gold star.
"""

import numpy as np
import matplotlib.pyplot as plt

_ISOLINE_FRACTIONS = [1.0, 0.75, 0.5, 0.25]   # B / |tau_hat|


def plot_robustness_contour(tau_hat, S2, loo_results, ax=None, title="Robustness Contour",
                            x_max=None, y_max=None):
    """
    Parameters
    ----------
    tau_hat     : float   — short-regression treatment estimate
    S2          : float   — S² from the full short regression (from loo_benchmark)
    loo_results : list of dicts with keys 'covariate', 'C_Y2', 'C_D2', 'B'
                  Entries with 'oracle': True are plotted as gold stars, not coloured dots.
    ax          : matplotlib Axes, or None to create a new figure
    title       : str
    x_max       : float, optional — fix the C_D² axis limit (for cross-experiment comparison)
    y_max       : float, optional — fix the C_Y² axis limit (default: 1.05)

    Returns
    -------
    ax  : the Axes used
    f_q : float — |τ̂|/√S²; the C_D²=C_Y² diagonal crossing of the danger isoline
          in this (C_D², C_Y²) parameterisation. This is Cohen's f, not the partial-R²
          robustness value RV_q. Marked with a diamond when f_q ≤ 1.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))

    # f_q = |tau_hat| / sqrt(S²): equal-strength diagonal crossing in (C_D², C_Y²) space.
    # NOTE: this is Cohen's f, not the partial-R² robustness value RV_q. In (C_D², C_Y²)
    # coordinates the danger isoline B=|τ̂| crosses the diagonal C_D²=C_Y² at (f_q, f_q),
    # whereas sensemakr's RV_q lives in partial-R² space and requires the canonical transform.
    f_q = abs(tau_hat) / np.sqrt(max(S2, 1e-15))

    loo_only = [r for r in loo_results if not r.get('oracle')]
    oracle   = [r for r in loo_results if r.get('oracle')]

    c_d2_vals = [r['C_D2'] for r in loo_only]
    if x_max is None:
        x_max = max(max(c_d2_vals) * 1.6, f_q * 2.0, 0.4) if c_d2_vals else 0.4
    if y_max is None:
        y_max = 1.05

    c_d2_range = np.linspace(1e-4, x_max, 600)

    # Multi-isoline contours: B = f · |tau_hat|  →  C_Y² = (f·tau_hat)² / (S² · C_D²)
    colors_iso   = ['black', '#444444', '#777777', '#aaaaaa']
    styles_iso   = ['-',     '--',      '--',       '--']
    linewidths   = [2.0,     1.2,       1.2,        1.2]

    for frac, col, ls, lw in zip(_ISOLINE_FRACTIONS, colors_iso, styles_iso, linewidths):
        c_y2_iso = (frac * tau_hat) ** 2 / (S2 * c_d2_range)
        mask = c_y2_iso <= y_max
        if frac == 1.0:
            ax.plot(c_d2_range[mask], c_y2_iso[mask], color=col, linewidth=lw, linestyle=ls,
                    label=r'$B = |\hat{\tau}|$  (danger boundary)')
            ax.fill_between(c_d2_range[mask], c_y2_iso[mask], y_max,
                            color='crimson', alpha=0.07,
                            label=r'Danger zone  ($B \geq |\hat{\tau}|$)')
        else:
            pct = int(frac * 100)
            ax.plot(c_d2_range[mask], c_y2_iso[mask], color=col, linewidth=lw, linestyle=ls,
                    label=fr'$B = {pct}\%\,|\hat{{\tau}}|$')

    # LOO benchmark points
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(loo_only)))
    for r, col in zip(loo_only, colors):
        ax.scatter(r['C_D2'], r['C_Y2'], color=col, s=90, zorder=5,
                   label=r['covariate'])
        ax.annotate(r['covariate'], (r['C_D2'], r['C_Y2']),
                    textcoords='offset points', xytext=(6, 4), fontsize=9)

    # Oracle / true A point
    for r in oracle:
        ax.scatter(r['C_D2'], r['C_Y2'], marker='*', color='goldenrod', s=260, zorder=7,
                   label=f"True A  (B={r['B']:.3f})")
        ax.annotate('A_true', (r['C_D2'], r['C_Y2']),
                    textcoords='offset points', xytext=(6, 4), fontsize=9, fontweight='bold')

    # f_q = |τ̂|/√S²: where the danger isoline crosses C_D²=C_Y² in this parameterisation.
    # Labelled f_q (Cohen's f), not RV_q, to distinguish from the partial-R² robustness value.
    if f_q <= 1.0:
        ax.scatter([f_q], [f_q], marker='D', color='black', s=110, zorder=6,
                   label=fr'$f_q = {f_q:.3f}$')
        ax.annotate(fr'$f_q={f_q:.3f}$', (f_q, f_q),
                    textcoords='offset points', xytext=(6, -14), fontsize=9,
                    fontweight='bold')

    ax.set_xlabel(r'$C_D^2$  (treatment sensitivity)', fontsize=12)
    ax.set_ylabel(r'$C_Y^2$  (outcome sensitivity)', fontsize=12)
    ax.set_title(title, fontsize=12)
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.3)

    return ax, f_q
