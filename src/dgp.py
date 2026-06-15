"""
DGP configuration and data generation for OVB simulation studies.

DGPConfig is a frozen dataclass (immutable, hashable experiment spec) that
encodes all parameters for a single experimental condition: sample size,
treatment type, confounder structure, regression coefficients, and seed.

All experiments use TreatmentType.BINARY (probit threshold, D = 1[D* > 0]),
which is the standard applied setting for sensitivity analysis tools like
sensemakr.  Each experiment notebook must set treatment_type=TreatmentType.BINARY
explicitly — do not rely on the default.

Pass a DGPConfig to generate_data() to sample (Y, D, X, A_D, A_Y).
"""

from dataclasses import dataclass
from enum import Enum
from typing import Union
import numpy as np


class TreatmentType(Enum):
    CONTINUOUS = "continuous"
    BINARY = "binary"           # D = 1(D* > 0), probit threshold


class TreatmentModel(Enum):
    LINEAR = "linear"           # D* = X @ β_dx + A @ β_da + ε
    NONLINEAR = "nonlinear"     # D* = sin(X @ β_dx) + A @ β_da + ε


class OutcomeType(Enum):
    LINEAR = "linear"                       # Y = τD + X @ β_yx + ε
    PARTIALLY_LINEAR = "partially_linear"   # Y = τD + X @ β_yx + A @ β_ya + ε
    NONPARAMETRIC = "nonparametric"         # Y = τ·sin(D) + X @ β_yx + A @ β_ya + ε


class ConfounderCorrelation(Enum):
    INDEPENDENT = "independent"     # A ~ N(0, I)
    CORRELATED = "correlated"       # A = ρ·X[:, :num_A] + √(1−ρ²)·noise  (Var(A) = 1)


class CovariateCorrelation(Enum):
    INDEPENDENT = "independent"         # X ~ N(0, I)
    EQUICORRELATED = "equicorrelated"   # Cov = (1-rho)·I + rho·11ᵀ
    TOEPLITZ = "toeplitz"               # Cov[i,j] = rho^|i-j|  (AR-1)


# --- Config ---

@dataclass(frozen=True)
class DGPConfig:
    n: int = 2000
    tau: float = 1.0

    # Observed covariates
    num_X: int = 5
    covariate_correlation: CovariateCorrelation = CovariateCorrelation.INDEPENDENT
    rho: float = 0.5   # used when covariate_correlation != INDEPENDENT

    # Hidden confounders
    num_A: int = 1
    confounder_correlation: ConfounderCorrelation = ConfounderCorrelation.INDEPENDENT
    # ρ used when confounder_correlation=CORRELATED; Var(A) is preserved regardless of value
    confounder_X_correlation: float = 0.7

    # Treatment
    treatment_type: TreatmentType = TreatmentType.BINARY
    treatment_model: TreatmentModel = TreatmentModel.LINEAR
    # Use float or tuple (not np.ndarray) to preserve hashability of frozen dataclass
    beta_dx: Union[float, tuple, np.ndarray] = 0.5
    beta_da: Union[float, tuple, np.ndarray] = 0.8

    # Outcome
    outcome_type: OutcomeType = OutcomeType.PARTIALLY_LINEAR
    beta_yx: Union[float, tuple, np.ndarray] = 0.5
    beta_ya: Union[float, tuple, np.ndarray] = 0.8

    # Two-channel alignment.  rho_align=1.0 (default) means A_D = A_Y — identical to
    # the single-confounder DGP, byte-for-byte.  rho_align<1 decorrelates the
    # treatment channel (A_D) from the outcome channel (A_Y = ρ·A_D + √(1−ρ²)·η),
    # where η is drawn LAST (after ε_Y) so no prior draw is disturbed.
    # Requires num_A=1 when rho_align != 1.0.
    rho_align: float = 1.0

    seed: int = 42

    @classmethod
    def variance_locked(cls, *, num_A: int, total_signal: float = 0.5, **kwargs) -> "DGPConfig":
        """
        Convenience constructor: normalise beta_da/ya so num_A confounders together
        contribute total_signal² variance — identical to the single-confounder baseline.

        Avoids the footgun of setting num_A > 1 without scaling: with k confounders each
        at strength s, total hidden variance is k·s² rather than s².
        """
        beta_per = total_signal / np.sqrt(num_A)
        return cls(num_A=num_A, beta_da=beta_per, beta_ya=beta_per, **kwargs)


# --- Helpers ---

def _to_vec(val, size):
    if isinstance(val, (int, float)):
        return np.full(size, float(val))
    return np.asarray(val, dtype=float)


def _covariance_matrix(num_X, rho, kind):
    if kind == CovariateCorrelation.EQUICORRELATED:
        return (1.0 - rho) * np.eye(num_X) + rho * np.ones((num_X, num_X))
    idx = np.arange(num_X)
    return rho ** np.abs(idx[:, None] - idx[None, :])


# --- Data generation ---

def generate_data(config: DGPConfig):
    """
    Sample (Y, D, X, A_D, A_Y) from the DGP specified by config.

    Returns
    -------
    Y   : (n,)        outcome
    D   : (n,)        treatment; float 0/1 if BINARY, continuous otherwise
    X   : (n, num_X)  observed covariates
    A_D : (n, num_A)  hidden confounder entering the treatment equation
    A_Y : (n, num_A)  hidden confounder entering the outcome equation

    When rho_align=1.0 (default): A_Y = A_D and the RNG sequence is byte-identical
    to the pre-alignment DGP (no extra draw).  At rho_align<1: A_Y is drawn after
    epsilon_Y so no prior draw is disturbed.

    Callers that do not need the alignment channel:
        Y, D, X, A, _ = generate_data(config)   # A = A_D
    """
    rng = np.random.default_rng(config.seed)

    # X
    if config.covariate_correlation == CovariateCorrelation.INDEPENDENT:
        X = rng.standard_normal((config.n, config.num_X))
    else:
        cov = _covariance_matrix(config.num_X, config.rho, config.covariate_correlation)
        X = rng.multivariate_normal(np.zeros(config.num_X), cov, size=config.n)

    # A_D (treatment channel) — same draw as the former single A
    if config.confounder_correlation == ConfounderCorrelation.INDEPENDENT:
        A_D = rng.standard_normal((config.n, config.num_A))
    else:
        if config.num_A > config.num_X:
            raise ValueError(
                f"CORRELATED confounder requires num_A ({config.num_A}) <= num_X ({config.num_X}). "
                "Use INDEPENDENT or reduce num_A."
            )
        rho_ax = config.confounder_X_correlation
        noise  = rng.standard_normal((config.n, config.num_A))
        # Variance-preserving mixture: Var(A_j) = ρ²·Var(X_j) + (1-ρ²)·Var(noise) = 1
        A_D = rho_ax * X[:, :config.num_A] + np.sqrt(1.0 - rho_ax ** 2) * noise

    beta_dx = _to_vec(config.beta_dx, config.num_X)
    beta_da = _to_vec(config.beta_da, config.num_A)
    beta_yx = _to_vec(config.beta_yx, config.num_X)
    beta_ya = _to_vec(config.beta_ya, config.num_A)

    # Treatment (uses A_D — unchanged from single-A path)
    noise_d = rng.standard_normal(config.n)
    if config.treatment_model == TreatmentModel.LINEAR:
        D_latent = X @ beta_dx + A_D @ beta_da + noise_d
    else:
        D_latent = np.sin(X @ beta_dx) + A_D @ beta_da + noise_d

    D = (D_latent > 0).astype(float) if config.treatment_type == TreatmentType.BINARY else D_latent

    # Outcome noise (drawn before eta so the RNG position is preserved at rho_align=1)
    noise_y = rng.standard_normal(config.n)

    # A_Y (outcome channel).  eta is the LAST draw so all prior draws are undisturbed.
    if abs(config.rho_align - 1.0) > 1e-10:
        if config.num_A != 1:
            raise ValueError(
                "rho_align != 1.0 requires num_A=1 (single two-channel confounder)."
            )
        eta = rng.standard_normal((config.n, 1))
        A_Y = config.rho_align * A_D + np.sqrt(1.0 - config.rho_align ** 2) * eta
    else:
        A_Y = A_D  # no extra draw; RNG byte-identical to the former single-A DGP

    # Outcome (uses A_Y)
    if config.outcome_type == OutcomeType.LINEAR:
        Y = config.tau * D + X @ beta_yx + noise_y
    elif config.outcome_type == OutcomeType.PARTIALLY_LINEAR:
        Y = config.tau * D + X @ beta_yx + A_Y @ beta_ya + noise_y
    else:
        Y = config.tau * np.sin(D) + X @ beta_yx + A_Y @ beta_ya + noise_y

    return Y, D, X, A_D, A_Y
