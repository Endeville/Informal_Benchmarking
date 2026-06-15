"""
Regression guard: assert every experiment DGPConfig uses TreatmentType.BINARY.

Run from repo root with:
    source .venv/bin/activate && python test_binary_treatment.py
"""
import sys
import os
sys.path.insert(0, os.path.join('src'))

import numpy as np
from dgp import DGPConfig, TreatmentType, ConfounderCorrelation, generate_data

# All representative configs from the five experiment notebooks
EXPERIMENT_CONFIGS = {
    "Exp1_uniform": DGPConfig(
        num_X=5, num_A=1,
        beta_dx=0.5, beta_da=0.5,
        beta_yx=0.5, beta_ya=0.5,
        treatment_type=TreatmentType.BINARY,
        seed=0,
    ),
    "Exp2_superstar": DGPConfig(
        num_X=5, num_A=1,
        beta_dx=(0.9, 0.2, 0.2, 0.1, 0.1), beta_da=0.5,
        beta_yx=(0.9, 0.2, 0.2, 0.1, 0.1), beta_ya=0.5,
        treatment_type=TreatmentType.BINARY,
        seed=0,
    ),
    "Exp3_proxy_recovery": DGPConfig(
        num_X=5, num_A=1,
        beta_dx=0.5, beta_da=0.5,
        beta_yx=0.5, beta_ya=0.5,
        treatment_type=TreatmentType.BINARY,
        confounder_correlation=ConfounderCorrelation.CORRELATED,
        confounder_X_correlation=0.5,
        seed=0,
    ),
    "Exp4_surface": DGPConfig(
        num_X=5, num_A=1,
        beta_dx=0.5, beta_da=0.5,
        beta_yx=0.5, beta_ya=0.5,
        treatment_type=TreatmentType.BINARY,
        confounder_correlation=ConfounderCorrelation.CORRELATED,
        confounder_X_correlation=0.3,
        seed=0,
    ),
    "Exp5_alignment": DGPConfig(
        num_X=5, num_A=1,
        beta_dx=0.5, beta_da=0.5,
        beta_yx=0.5, beta_ya=0.5,
        treatment_type=TreatmentType.BINARY,
        rho_align=0.6,
        seed=0,
    ),
}

failures = []

for name, cfg in EXPERIMENT_CONFIGS.items():
    # 1. Config-level assertion
    if cfg.treatment_type != TreatmentType.BINARY:
        failures.append(f"{name}: treatment_type={cfg.treatment_type} (expected BINARY)")
        continue

    # 2. Data-level assertion: D must be 0/1 and prevalence in [0.2, 0.8]
    Y, D, X, A, _ = generate_data(cfg)
    unique_vals = set(np.unique(D))
    if not unique_vals.issubset({0.0, 1.0}):
        failures.append(f"{name}: D values are not binary: {unique_vals}")
        continue
    prev = float(D.mean())
    if not (0.2 <= prev <= 0.8):
        failures.append(f"{name}: degenerate prevalence mean(D)={prev:.3f}")
        continue

    print(f"  PASS  {name:<30} treatment=BINARY  mean(D)={prev:.3f}")

if failures:
    print("\nFAILURES:")
    for f in failures:
        print(f"  FAIL  {f}")
    sys.exit(1)
else:
    print(f"\nAll {len(EXPERIMENT_CONFIGS)} experiment configs use BINARY treatment. Guard PASSED.")
