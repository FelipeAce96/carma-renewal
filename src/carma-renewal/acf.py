"""Compare the sample ACF with the theoretical ACF at renewal observations."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from carma import CarmaModel, CarmaParameters



def sample_acf(values: np.ndarray, max_lag: int) -> np.ndarray:
    """Compute the mean-centered sample ACF using a common denominator."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or max_lag < 0 or max_lag >= len(values):
        raise ValueError("values must be 1D and max_lag must be less than len(values)")
    centered = values - values.mean()
    denominator = centered @ centered
    if denominator == 0:
        raise ValueError("sample ACF is undefined for a constant series")
    return np.array([
        centered[: len(values) - lag] @ centered[lag:] / denominator
        for lag in range(max_lag + 1)
    ])


def renewal_acf(model: CarmaModel, beta: float, max_lag: int) -> np.ndarray:
    """Average gamma_Y over exponential renewal gaps, then divide by gamma_Y(0).

    For a gap T ~ Exp(beta), E[exp(A T)] = beta (beta I - A)^(-1).
    The sum of k independent gaps therefore gives the k-th matrix power.
    """
    if not np.isfinite(beta) or beta <= 0 or max_lag < 0:
        raise ValueError("beta must be positive and max_lag non-negative")

    matrix = model.companion_matrix
    transition = np.linalg.solve(beta * np.eye(model.params.p) - matrix,
                                 beta * np.eye(model.params.p))
    b = model.b_vector
    sigma_b = model.covariance_matrix @ b
    variance = model.levy_process.sigma2_l1
    gamma_zero = model.autocovariance(0.0)
    acf = np.empty(max_lag + 1)
    state = sigma_b
    for lag in range(max_lag + 1):
        acf[lag] = variance * (b @ state) / gamma_zero
        state = transition @ state
    return acf



