# OVB Sensitivity Analysis — Stress-Test Codebase

Monte Carlo evaluation of the Cinelli–Hazlett / Chernozhukov leave-one-out (LOO) omitted-variable-bias sensitivity bound. The DGP is fully controlled so god-mode quantities (true bias, oracle bound) can be compared against the practitioner-facing bound to identify when and why the tool fails.

This repository is part of the 2026 Research Project of [TU Delft](https://github.com/TU-Delft-CSE/Research-Project).

---

## Notebook → Paper-Experiment Mapping

| Notebook | Paper experiment | Scenario |
|---|---|---|
| `experiment_01_baseline.ipynb` | Experiment 1 | Uniform panel: all X_j equal strength — sharpest cliff |
| `experiment_02_superstar.ipynb` | Experiment 2 | Superstar panel: one dominant X_j extends the safe zone |
| `experiment_04_proxy_recovery.ipynb` | Experiment 3 | Proxy recovery: rho_proxy swept 0 → 0.9, m fixed at Exp 1 cliff |
| `experiment_05_2d_surface.ipynb` | Experiment 4 | 2D surface: joint (m, rho_proxy) sweep; r=1 contour vs. 50% cliff |
| `experiment_06_alignment.ipynb` | Experiment 5 | Alignment: two-channel confounder, cliff shifts to r = 1/rho_align |
| `cross_experiment_analysis.ipynb` | Synthesis | Bootstrap cliff CIs, cross-experiment collapse onto r axis, FRR table |

Appendix notebooks (`notebooks/appendix/`): multiple simultaneous confounders (Exp B.1), sign-flip under opposite-direction confounding (Exp B.2).

---

## Source Modules (`src/`)

| Module | Role |
|---|---|
| `dgp.py` | `DGPConfig` frozen dataclass + `generate_data()`: samples (Y, D, X, A_D, A_Y) |
| `ovb_formula.py` | Core bias-bound math: S², C_Y², C_D², B², RV_α, adjusted estimate/t |
| `loo_benchmark.py` | Corrected / formal leave-one-out benchmarking: for each X_j, computes mock B_j |
| `robustness_plot.py` | (C_D², C_Y²) contour plot with LOO dots and oracle star |
| `metrics.py` | Sweep-level evaluation: coverage, bound efficiency, FRR/FAR, AUC |

---

## DGP Equations

```
X ~ N(0, I_{p×p})                           # observed covariates
A ~ N(0, 1)                                  # hidden confounder (independent of X by design)

D* = X β_DX + A β_DA + ε_D,  ε_D ~ N(0,1)
D  = 1[D* > 0]                               # BINARY treatment (probit threshold)

Y  = τ·D + X β_YX + A β_YA + ε_Y,  ε_Y ~ N(0,1)
```

**Treatment is BINARY (probit threshold) in all experiments.** This is the standard applied setting for sensemakr-style sensitivity analysis and matches how the framework is used in practice. The cliff result (coverage collapse at r ≈ 1, where r = B_oracle/B_max) is a structural property of the bound that does not depend on treatment form.

The confounder A is generated independently of X (`R²(A|X) ≈ 0`) to isolate the proxying-assumption failure — all other canonical OVB assumptions (linearity, constant τ, no measurement error) hold by construction.

**Alignment variant (Exp 5):** the two-channel confounder splits A into a treatment channel A_D and an outcome channel A_Y = ρ_align·A_D + √(1−ρ_align²)·η. At ρ_align=1 the DGP is byte-identical to the single-confounder baseline.

### Seeding

1-D sweeps (Exp 1, 2, 3, 5): `seed = m_idx * n_trials + trial`  
2-D surface (Exp 4): `seed = m_idx * n_trials + trial + rho_idx * (n_m * n_trials)`  
Alignment (Exp 5): `seed = m_idx * n_trials + trial` for all ρ_align levels (paired trials)

### The multiplier m vs. r

The confounder strength is swept via a multiplier `m` applied to the DGP coefficients (β_DA = β_YA = 0.5m). The bound's native coordinate is **r = B_oracle / B_max** — the ratio of the oracle bias bound (using true A) to the LOO bound (using the strongest benchmark X_j). Coverage fails structurally when r > 1, regardless of what m-value this corresponds to. Cliff locations are therefore reported in r; the exact m-value at the cliff is incidental and shifts when DGP parameters change.

---

## Running Experiments

```bash
source .venv/bin/activate
# Quick smoke test — verify all configs use BINARY treatment:
python test_binary_treatment.py

# Full execution (all six notebooks, ~20 min total):
cd notebooks
jupyter nbconvert --to notebook --execute --inplace experiment_01_baseline.ipynb
jupyter nbconvert --to notebook --execute --inplace experiment_02_superstar.ipynb
jupyter nbconvert --to notebook --execute --inplace experiment_04_proxy_recovery.ipynb
jupyter nbconvert --to notebook --execute --inplace experiment_05_2d_surface.ipynb
jupyter nbconvert --to notebook --execute --inplace experiment_06_alignment.ipynb
jupyter nbconvert --to notebook --execute --inplace cross_experiment_analysis.ipynb
```

Figures are saved to `notebooks/figures/`. Paper figures: `fig1_exp1.pdf`, `fig2_exp1_vs_exp2_m.pdf`, `fig3_collapse.pdf`, `fig4_diagnostic.pdf`, `fig5_exp3_recovery.pdf`, `fig_exp5_surface.pdf`, `experiment_06_alignment.pdf`.
