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



def plot_acf_comparison(max_lag:int, times: np.ndarray, values: np.ndarray, model: CarmaModel, beta: float) -> None:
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



def main() -> None:
    from utils import get_renewal_times
    from levy_drivers import GammaProcess, PoissonProcess
    n = 2000
    max_lag = 80
    beta = 0.5
    params = CarmaParameters(a=np.array([0.9, 0.5]), b_free=np.array([0.2]))
    model = CarmaModel(params, GammaProcess(alpha=2.0, beta=2.0))
    
    times = get_renewal_times(n=n - 1, beta=beta)
    values = model.simulate(times=times, delta=0.01)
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

    output = Path(__file__).resolve().parents[2] / "figures" / "acf_comparison.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
