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


def plot_levy_process(levy_process, times: np.ndarray, path: np.ndarray):
    plt.figure(figsize=(10, 6))
    plt.plot(times, path, marker='o', linestyle='-', color='skyblue', markersize=0, label='Levy Process Path')
    plt.plot(times, levy_process.expected_value(times), linestyle='--', color='r', label='Expected Value')
    plt.title(f"{levy_process.name}")
    plt.xlabel("Time $t$")
    plt.ylabel("$L(t)$")
    plt.legend()
    plt.show()

def plot_carma_series(carma_model:CarmaModel, times: np.ndarray, values: np.ndarray):
    plt.figure(figsize=(10, 6))
    plt.plot(times, values, label="CARMA Process")
    plt.title(f"CARMA({carma_model.params.p}, {carma_model.params.q}) Process driven by {carma_model.levy_process.name}")
    plt.xlabel("Time $t$")
    plt.ylabel("$Y(t)$")
    plt.legend()
    plt.show()

def plot_acf_comparison(max_lag:int, values: np.ndarray, model: CarmaModel, beta: float) -> None:
    lags = np.arange(max_lag + 1)
    empirical = sample_acf(values, max_lag)
    theoretical = renewal_acf(model, beta, max_lag)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.vlines(lags, 0, empirical, color="0.55", linewidth=0.8,
                label="Sample ACF")
    ax.plot(lags, theoretical, color="#c9462b", linewidth=1.8,
            label="Theoretical renewal ACF")
    ax.axhline(0, color="0.3", linewidth=0.7)
    ax.set(xlim=(-0.5, max_lag + 0.5), ylim=(-0.12, 1.05),
            xlabel="Lag (renewal observations)", ylabel="Autocorrelation",
            title="Sample and theoretical autocorrelation")
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()
