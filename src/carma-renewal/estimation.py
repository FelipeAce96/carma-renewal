import warnings
from duckdb import values
import numpy as np
from integration import TrapezoidalIntegration
from periodogram import irregular_periodogram
from carma import CarmaParameters, CarmaModel
from typing import Sequence
from scipy.optimize import differential_evolution, minimize, minimize_scalar
from dataclasses import dataclass


@dataclass(frozen=True)
class EstimationResult:
    """Result of the CARMA model estimation."""
    params: CarmaParameters
    sigma2_l1: float
    beta: float
    objective: float
    success: bool
    message: str
    frequency_points: int




class CarmaEstimator:

    def __init__(self, p: int, q: int):
        self.p = p
        self.q = q

        # Validate parameters
        self.validate_parameters(p, q)

    def validate_parameters(self, p:int, q:int):
        if p < 1:
            raise ValueError("Order p must be at least 1.")
        if q < 0:
            raise ValueError("Order q must be non-negative.")
        if q >= p:
            raise ValueError("Order q must be less than order p.")

    def validate_data(self, times:np.ndarray, values:np.ndarray) :
        if len(times) != len(values):
            raise ValueError("Times and values must have the same length.")
        if len(times) < 2:
            raise ValueError("At least two data points are required.")
        if times.ndim != 1 or values.ndim != 1:
            raise ValueError("Times and values must be 1D arrays.")
        

    def _warn_if_frequency_grid_is_coarse(self, times: np.ndarray, quad: TrapezoidalIntegration) -> None:
        """Flag a grid that aliases the fastest oscillations of the periodogram."""

        span = float(times[-1] - times[0])
        if not np.isfinite(span) or span <= 0:
            return
        frequency_step = float(quad.frequencies[1] - quad.frequencies[0])
        if frequency_step * span > np.pi:
            limit = float(quad.frequencies[-1])
            recommended = 2 * int(np.ceil(2.0 * limit * span / np.pi)) + 1
            warnings.warn(
                "frequency_points may underresolve the irregular periodogram "
                f"(frequency step {frequency_step:g}, observation span {span:g}); "
                f"consider at least {recommended} points for this frequency limit",
                RuntimeWarning,
                stacklevel=3,
            )

   

    def validate_beta(self, times: np.ndarray, beta: float | None) -> float:
        if beta is None:
            beta = 1.0 / float(np.mean(np.diff(times)))
        if not np.isfinite(beta) or beta <= 0:
            raise ValueError("beta must be positive")
        return float(beta)
        

    def estimate(self, times:np.ndarray, values:np.ndarray, beta: float | None,
        frequency_limit: int = 20,
        frequency_points: int = None,
        bounds: Sequence[tuple[float, float]] | None = None,
        seed: int | None = None,
        maxiter: int = 300,) -> dict:

        """
        Fit a CARMA(p,q) model to the given time series data using Whittle estimator for exponential times.

        Parameters:
        times: 1D array of observation times.
        values: 1D array of observed values corresponding to the times.
        beta: Rate parameter for the exponential distribution.
        bounds: Bounds for the optimization variables.
        seed: Random seed for reproducibility.
        maxiter: Maximum number of iterations for optimization.

        Returns:
        A dictionary containing the estimated parameters and other relevant information.
        """


        # Validations
        self.validate_data(times, values)
        beta = self.validate_beta(times, beta)
        
       
        if not frequency_points:
            # number of points must be an odd integer
            points = len(times) * 10
            frequency_points = points-1 if points % 2 == 0 else points

        # Compute the irregular periodogram.
        quad = TrapezoidalIntegration(frequency_limit, frequency_points)
        frequencies = quad.frequencies
        periodogram = irregular_periodogram(times, values, frequencies)

        def objective_function(vector: np.ndarray) -> float:
            vector = np.asarray(vector, dtype=float)
            print(f"Current parameter vector: {vector}")
            if vector.shape[0] != (self.p + self.q):
                raise ValueError(f"parameter vector must have length p+q, got {vector.shape[0]}.")
            
            # Check stability of the CARMA model with the given parameters
            params = CarmaParameters(a = vector[:self.p], b_free=vector[self.p:])
            if not params._is_stable:
                return 1e100

            # Compute the theoretical spectrum of Z(t) = sum(T(tk)) with tk ~ Exp(beta)
            try:
                phi = params.exponential_renewal_spectrum(
                    frequencies, beta, sigma2=1.0
                )
            except (ValueError, np.linalg.LinAlgError):
                return 1e100

            # Compute the integral of phi_z(u, params) / (1 + u^2) over the frequency grid
            s2 = quad.integrate(phi)
            if not np.isfinite(s2) or s2 <= 0 or np.any(phi <= 0):
                return 1e100

            # Return the Whittle likelihood objective function value. Equation (9). 
            return -1 * quad.integrate(np.log(phi / s2) * periodogram) 

        # Optimize the objective function to find the best parameters
        if not bounds:
            bounds = [(0.05, 6.0)] * self.p + [(0.05, 8.0)] * self.q

        result = differential_evolution(
            objective_function,
            bounds=bounds,
            seed=seed,
            maxiter=maxiter,
            polish=False,
            updating="immediate",
            )

        local = minimize(
            objective_function,
            result.x,
            method="L-BFGS-B",
            jac="3-point",
            bounds=bounds,
            options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 1000},
        )

        # Select the best result between the global and local optimization
        best = local if np.isfinite(local.fun) and local.fun < result.fun else result
        params = CarmaParameters(a=best.x[:self.p], b_free=best.x[self.p:])

        phi_tilde = params.exponential_renewal_spectrum(
            frequencies, beta, sigma2=1.0
        )
        sigma2_l1 = quad.integrate(periodogram) / quad.integrate(phi_tilde)

        return EstimationResult(
        params=params,
        sigma2_l1=float(sigma2_l1),
        beta=beta,
        objective=float(-best.fun),
        success=bool(best.success),
        frequency_points = int(frequency_points),
        message=str(best.message),
    )


if __name__ == "__main__":
    from levy_drivers import *
    from utils import get_renewal_times

    # Define a CARMA(p,q) model with specific parameters and a Levy processs
    params = CarmaParameters(a=np.array([0.8, 0.32, 0.21]), b_free=np.array([]))
    levy_process = CompoundPoissonProcess(_lambda = 2, mu = 0, sigma2=1)
    carma_model = CarmaModel(params=params, levy_process=levy_process)
    print(f"CARMA parameters: a={params.a}, b_free={params.b_free}, p={params.p}, q={params.q}, sigma2_l1={carma_model.levy_process.sigma2_l1}, is_stable={carma_model.is_stable}")

    # Generate renewal times and simluate the CARMA process
    beta = 1
    times = get_renewal_times(n=50_000, beta=beta)
    values = carma_model.simulate(times=times, delta=0.01)
    values = values - values.mean()


    # Estimate the parameters
    estimator = CarmaEstimator(p=params.p, q=params.q)
    result = estimator.estimate(times=times, values=values, beta=beta, seed=42, maxiter=1000)
    print(f"Estimated parameters: a={result.params.a}, b_free={result.params.b_free}, sigma2_l1={result.sigma2_l1}, beta={result.beta}, objective={result.objective}, success={result.success}, points={result.frequency_points}")



