from typing import Protocol, Tuple, runtime_checkable
from dataclasses import dataclass
import numpy as np


SEED = 64
rng = np.random.default_rng(SEED)

@runtime_checkable
class LevyProcess(Protocol):
    """Process that generates increments and a path at the given times."""

    def get_increments(self, times: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return the increments and their cumulative path."""
        ...


@dataclass
class BrownianMotion:
    """Brownian motion process."""
    mu: float
    sigma2: float

    def __post_init__(self):
        if not np.isfinite(self.mu):
            raise ValueError("mu must be finite")
        if not np.isfinite(self.sigma2) or self.sigma2 <= 0:
            raise ValueError("sigma2 must be positive and finite")

    @property
    def name(self):
        return f"Brownian Motion. Mu: {self.mu}, Sigma2: {self.sigma2}"

    
    def get_increments(self, times: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Get increments of the Brownian motion process."""
        delta_times = np.diff(times, prepend=0)
        increments = rng.normal(loc=self.mu * delta_times, scale=np.sqrt(self.sigma2 * delta_times))
        path = np.cumsum(increments)
        return increments, path

    def expected_value(self, times: np.ndarray) -> float:
        return self.mu * times


@dataclass
class BrownianMotionWithDrift:
    """Brownian motion process with drift."""
    b: float
    sigma2: float = 1.0

    def __post_init__(self):
        if not np.isfinite(self.b):
            raise ValueError("b must be finite")
        if not np.isfinite(self.sigma2) or self.sigma2 <= 0:
            raise ValueError("sigma2 must be positive and finite")
        

    @property
    def name(self):
        return f"Brownian Motion with Drift. B: {self.b}, Mu: 0, Sigma2: {self.sigma2}"

    def get_increments(self, times: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Get increments of the Brownian motion process."""
        delta_times = np.diff(times, prepend=0)
        increments = rng.normal(loc=self.b * delta_times, scale=np.sqrt(self.sigma2 * delta_times))
        path = np.cumsum(increments)
        return increments, path

    def expected_value(self, times: np.ndarray) -> float:
        return self.b * times


@dataclass
class PoissonProcess:
    """Poisson Process."""
    _lambda : float

    def __post_init__(self):
        if not np.isfinite(self._lambda) or self._lambda <= 0:
            raise ValueError("lambda must be positive and finite")

    @property
    def name(self):
        return f"Poisson Process. Lambda: {self._lambda}"

    def get_increments(self, times: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Get increments of the Poisson process."""
        delta_times = np.diff(times, prepend=0)
        increments = rng.poisson(lam=self._lambda * delta_times)
        path = np.cumsum(increments)
        return increments, path

    def expected_value(self, times: np.ndarray) -> float:
        return self._lambda * times



@dataclass
class CompoundPoissonProcess:
    """Compound Poisson process with normal jumps."""
    _lambda: float
    mu:float
    sigma2:float
    
    def __post_init__(self):
        if not np.isfinite(self._lambda) or self._lambda <= 0:
            raise ValueError("lambda must be positive and finite")
        if not np.isfinite(self.mu):
            raise ValueError("mu must be finite")
        if not np.isfinite(self.sigma2) or self.sigma2 <= 0:
            raise ValueError("sigma2 must be positive and finite")

    @property
    def name(self):
        return f"Compound Poisson Process. Lambda: {self._lambda}, Mu: {self.mu}, Sigma2: {self.sigma2}"

    def get_increments(self, times: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Get increments of the compound Poisson process."""
        delta_times = np.diff(times, prepend=0)
        num_jumps = rng.poisson(lam=self._lambda * delta_times)

        increments = np.array([rng.normal(loc=self.mu * nj, scale=np.sqrt(self.sigma2 * nj)) for nj in num_jumps])
        path = np.cumsum(increments)
        return increments, path

    def expected_value(self, times: np.ndarray) -> float:
        return self._lambda * self.mu * times

    

@dataclass
class GammaProcess:
    """Gamma process."""
    alpha: float
    beta: float

    def __post_init__(self):
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be positive and finite")
        if not np.isfinite(self.beta) or self.beta <= 0:
            raise ValueError("beta must be positive and finite")
        
    @property
    def name(self):
        return f"Gamma Process. Alpha: {self.alpha}, Beta: {self.beta}"

    def get_increments(self, times: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Get increments of the gamma process."""
        delta_times = np.diff(times, prepend=0)
        increments = rng.gamma(shape=self.alpha * delta_times, scale=1/self.beta)
        path = np.cumsum(increments)
        return increments, path

    def expected_value(self, times: np.ndarray) -> float:
        return (self.alpha / self.beta) * times


@dataclass
class SymmetricVarianceGammaProcess:
    """Symmetric Variance Gamma process."""
    alpha: float
    beta: float

    def __post_init__(self):
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be positive and finite")
        if not np.isfinite(self.beta) or self.beta <= 0:
            raise ValueError("beta must be positive and finite")

    @property
    def name(self):
        return f"Symmetric Variance Gamma Process. Alpha: {self.alpha}, Beta: {self.beta}"

    def get_increments(self, times: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Get increments of the symmetric variance gamma process."""
        delta_times = np.diff(times, prepend=0)
        gamma_positive_increments = rng.gamma(shape=self.alpha * delta_times, scale=1/self.beta)
        gamma_negative_increments = rng.gamma(shape=self.alpha * delta_times, scale=1/self.beta)
        increments = gamma_positive_increments - gamma_negative_increments
        path = np.cumsum(increments)
        return increments, path

    def expected_value(self, times: np.ndarray) -> float:
        return 0.0 * times



if __name__ == "__main__":

    from utils import get_renewal_times
    import matplotlib.pyplot as plt

    RENEWAL_TIMES = False

    if RENEWAL_TIMES:
        times = get_renewal_times(n=100, beta = 1, seed=SEED)
    else:
        times = np.linspace(0, 5, 100)


    levy_process = GammaProcess(alpha=2, beta=2)
    increments, path = levy_process.get_increments(times)

    # start from zero
    times = np.concatenate([[0], times])
    path = np.concatenate([[0], path])

    #plot
    plt.figure(figsize=(10, 6))
    plt.plot(times, path, marker='o', linestyle='-', color='b', markersize=0, label='Levy Process Path')
    plt.plot(times, levy_process.expected_value(times), linestyle='--', color='r', label='Expected Value')
    plt.title(f"{levy_process.name}")
    plt.xlabel("Time $t$")
    plt.ylabel("$L(t)$")
    plt.legend()
    plt.show()




