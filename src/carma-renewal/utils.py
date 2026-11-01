import numpy as np
import matplotlib.pyplot as plt
from carma import CarmaModel
from acf import sample_acf, renewal_acf


def get_renewal_times(n: int, beta: float = 1, seed: int = 32) -> np.ndarray:
    """Get renewal times of the exponential process."""

    if not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_)):
        raise TypeError("n must be an integer")

    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be positive and finite")  
    
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(scale=1/beta, size=n)
    return np.cumsum(gaps)


