import warnings
import numpy as np
from integration import TrapezoidalIntegration
from periodogram import irregular_periodogram
from carma import CarmaParameters, CarmaModel
from typing import Sequence
from scipy.optimize import NonlinearConstraint, differential_evolution, minimize, minimize_scalar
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


def carma21_resultant(vector: np.ndarray) -> float:
    """Return a(-b0); it vanishes exactly when a and b share a root."""
    a1, a2, b0 = vector
    return float(a2 - a1 * b0 + b0**2)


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


    def fit_ou_exponential(self, times:np.ndarray, values:np.ndarray, beta: float | None,
        frequency_limit: int = 20,
        frequency_points: int = None,
        bounds: tuple[float, float] = (0.05, 5.0),
        center: bool = False,
    ) -> EstimationResult:
        """Fit the paper's OU special case, equations (9)--(10).

        ``beta=None`` estimates the exponential arrival rate by the reciprocal
        sample mean gap.  Supplying the known sampling rate reproduces the paper's
        simulation design. ``center=True`` subtracts the sample mean before
        computing the periodogram.
        """

        # Validations
        self.validate_data(times, values)
        beta = self.validate_beta(times, beta)
        
        if not frequency_points:
            # number of points must be an odd integer
            points = len(times) * 10
            frequency_points = min(points-1 if points % 2 == 0 else points, 299_999)

        # Compute the irregular periodogram.
        quad = TrapezoidalIntegration(frequency_limit, frequency_points)
        frequencies = quad.frequencies
        periodogram = irregular_periodogram(times, values, frequencies, center=center)


        def negative_k(theta: float) -> float:
            shape = 1.0 / (2.0 * theta * beta) + 1.0 / (
                theta * theta + quad.frequencies**2
            )
            shape_integral = np.pi / (2.0 * theta * beta) + np.pi / (
                theta * (theta + 1.0)
            )
            log_g = np.log(shape / shape_integral)
            return -quad.integrate(log_g * periodogram)

        # Optimize the objective function to find the best parameters
        result = minimize_scalar(
            negative_k, bounds=bounds, method="bounded", options={"xatol": 1e-8}
        )

        theta = float(result.x)
        params = CarmaParameters(a=np.array([theta]), b_free=np.array([]))
        phi_tilde = params.exponential_renewal_spectrum(
                    frequencies, beta, sigma2=1.0
                )
        sigma2_l1 = quad.integrate(periodogram) / quad.integrate(phi_tilde)

        return EstimationResult(
            params=params,
            sigma2_l1=float(sigma2_l1),
            beta=beta,
            objective=float(-result.fun),
            success=bool(result.success),
            frequency_points = int(frequency_points),
            message=str(result.message),
    )
        

    def fit_carma_exponential(self, times:np.ndarray, values:np.ndarray, beta: float | None,
        frequency_limit: int = 20,
        frequency_points: int = None,
        bounds: Sequence[tuple[float, float]] | None = None,
        seed: int | None = None,
        maxiter: int = 300,
        center: bool = False,
        periodogram_backend: str = "direct",
        coprime_margin: float | None = None,
        ) -> EstimationResult:

        """
        Fit a CARMA(p,q) model to the given time series data using Whittle estimator for exponential times.

        Parameters:
        times: 1D array of observation times.
        values: 1D array of observed values corresponding to the times.
        beta: Rate parameter for the exponential distribution.
        bounds: Bounds for the optimization variables.
        seed: Random seed for reproducibility.
        maxiter: Maximum number of iterations for optimization.
        center: Whether to subtract the sample mean before the periodogram.
        periodogram_backend: ``"direct"`` or ``"finufft"``.
        coprime_margin: For CARMA(2,1), require a(-b0) >= this positive value.
            This selects the non-cancelling component containing the true
            parameters in the supplied Monte Carlo experiment.

        Returns:
        A dictionary containing the estimated parameters and other relevant information.
        """

        # Validations
        self.validate_data(times, values)
        beta = self.validate_beta(times, beta)
        constraint = None
        if coprime_margin is not None:
            if (self.p, self.q) != (2, 1):
                raise ValueError("coprime_margin is supported only for CARMA(2,1)")
            if not np.isfinite(coprime_margin) or coprime_margin <= 0:
                raise ValueError("coprime_margin must be positive and finite")
            constraint = NonlinearConstraint(
                carma21_resultant, float(coprime_margin), np.inf,
                jac=lambda v: np.array([-v[2], 1.0, 2.0 * v[2] - v[0]]),
            )
        
       
        if not frequency_points:
            # number of points must be an odd integer
            points = len(times) * 10
            frequency_points = points-1 if points % 2 == 0 else points

        # Compute the irregular periodogram.
        quad = TrapezoidalIntegration(frequency_limit, frequency_points)
        frequencies = quad.frequencies
        periodogram = irregular_periodogram(
            times, values, frequencies, center=center, backend=periodogram_backend
        )
        squared_frequencies = frequencies**2 if (self.p, self.q) == (2, 1) else None

        def objective_function(vector: np.ndarray) -> float:
            vector = np.asarray(vector, dtype=float)
            if vector.shape[0] != (self.p + self.q):
                raise ValueError(f"parameter vector must have length p+q, got {vector.shape[0]}.")
            
            if squared_frequencies is not None:
                # For CARMA(2,1), stability is equivalent to a1,a2 > 0.
                # Its state covariance gives b' Sigma b = (1+b0²/a2)/(2*a1).
                a1, a2, b0 = vector
                if a1 <= 0 or a2 <= 0:
                    return 1e100
                u2 = squared_frequencies
                pedestal = (1.0 + b0**2 / a2) / (2.0 * a1 * beta)
                transfer = (b0**2 + u2) / ((a2 - u2) ** 2 + a1**2 * u2)
                phi = beta / (2.0 * np.pi) * (pedestal + transfer)
            else:
                # General CARMA spectrum and stability check.
                params = CarmaParameters(a=vector[:self.p], b_free=vector[self.p:])
                if not params._is_stable:
                    return 1e100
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

            log_g = np.log(phi / s2)
            
            # Return the Whittle likelihood objective function value. Equation (9).
            return -1 * quad.integrate(log_g * periodogram)
            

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
            constraints=(constraint,) if constraint is not None else (),
            )

        if constraint is None:
            local = minimize(
                objective_function, result.x, method="L-BFGS-B",
                jac="3-point", bounds=bounds,
                options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 1000},
            )
        else:
            local = minimize(
                objective_function, result.x, method="SLSQP",
                jac="3-point", bounds=bounds, constraints=(constraint,),
                options={"ftol": 1e-12, "maxiter": 1000},
            )

        # A constrained local step may stop outside the admissible set.
        def admissible(candidate) -> bool:
            return (np.isfinite(candidate.fun)
                    and (constraint is None or carma21_resultant(candidate.x)
                         >= coprime_margin - 1e-10))

        candidates = [candidate for candidate in (result, local) if admissible(candidate)]
        if not candidates:
            raise RuntimeError("No admissible CARMA estimate was found")
        best = min(candidates, key=lambda candidate: candidate.fun)
    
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


    def estimate(self, times:np.ndarray, values:np.ndarray, beta: float | None,
        frequency_limit: int = 20,
        frequency_points: int = None,
        bounds: Sequence[tuple[float, float]] | None = None,
        seed: int | None = None,
        maxiter: int = 300,
        use_ou_method: bool = False,
        center: bool = False,
        periodogram_backend: str = "direct",
        coprime_margin: float | None = None,
        ) -> EstimationResult:
        """Fit the model; ``center=True`` subtracts the sample mean first."""

        if self.p == 1 and self.q == 0 and use_ou_method:
            return self.fit_ou_exponential(times, values, beta, frequency_limit, frequency_points, center=center)

        return self.fit_carma_exponential(
            times, values, beta, frequency_limit, frequency_points,
            bounds, seed, maxiter, center=center,
            periodogram_backend=periodogram_backend,
            coprime_margin=coprime_margin,
        )




if __name__ == "__main__":
    from levy_drivers import *
    from utils import get_renewal_times

    # Define a CARMA(p,q) model with specific parameters and a Levy processs
    params = CarmaParameters(a=np.array([0.9, 0.6, 0.3]), b_free=np.array([0.25]))
    levy_process = SymmetricVarianceGammaProcess(alpha=1, beta = 2)
    carma_model = CarmaModel(params=params, levy_process=levy_process)
    print(f"CARMA parameters: a={params.a}, b_free={params.b_free}, p={params.p}, q={params.q}, sigma2_l1={carma_model.levy_process.sigma2_l1}, is_stable={carma_model.is_stable}")

    # Generate renewal times and simluate the CARMA process
    beta = 1
    times = get_renewal_times(n=60_000, beta=beta)
    values = carma_model.simulate(times=times, delta=0.01)

    # Estimate the parameters
    estimator = CarmaEstimator(p=params.p, q=params.q)
    result = estimator.estimate(times=times, values=values, beta=beta, maxiter=1000)
    print(f"Estimated parameters: a={result.params.a}, b_free={result.params.b_free}, sigma2_l1={result.sigma2_l1}, beta={result.beta}, objective={result.objective}, success={result.success}, points={result.frequency_points}")



