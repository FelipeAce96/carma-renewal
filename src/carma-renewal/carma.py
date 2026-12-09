from dataclasses import dataclass
import numpy as np
from levy_drivers import LevyProcess
from scipy.linalg import expm, solve_continuous_lyapunov


@dataclass
class CarmaParameters:
    """Monic CARMA polynomials in the convention of the 2026 paper.

    ``a = (a1, ..., ap)`` represents
    ``a(z)=a0z**p+a1*z**(p-1)+...+ap``.
    ``b(z)=b0 + b1*z + ... + bq*z**q``.
    ``b_free`` contains ``(b0, ..., b[q-1])``

    a0 = 1
    bq = 1
    """

    a: np.ndarray
    b_free: np.ndarray

    def __post_init__(self):

        """Validate the parameters of the CARMA model."""

        if not isinstance(self.a, np.ndarray) or self.a.ndim != 1:
            raise ValueError("a must be a 1D numpy array")
        if not isinstance(self.b_free, np.ndarray) or self.b_free.ndim != 1:
            raise ValueError("b_free must be a 1D numpy array")

        # Determine the orders p and q from the lengths of a and b_free
        self.q = len(self.b_free)
        self.p = len(self.a)

        if self.q >= self.p:
            raise ValueError("q must be less than the length of a")

        # Validate stability of the CARMA model. (all roots of the polynomial a(z) must have negative real parts)
        self._roots =  np.roots(np.r_[1.0, self.a])
        self._is_stable = bool(np.all(np.real(self._roots) < 0.0))


    @property
    def companion_matrix(self) -> np.ndarray:
        """Get the companion matrix for the CARMA model."""
        matrix = np.zeros((self.p, self.p))
        if self.p > 1:
            matrix[:-1, 1:] = np.eye(self.p - 1)
        matrix[-1, :] = -self.a[::-1]
        return matrix

    @property
    def ep(self) -> np.ndarray:
        """Get the ep vector for the CARMA model."""
        ep = np.zeros(self.p)
        ep[-1] = 1
        return ep

    @property
    def b_vector(self) -> np.ndarray:
        b = np.zeros(self.p)
        if self.q > 0:
            b[: self.q] = self.b_free
        b[self.q] = 1.0
        return b

    @property
    def covariance_matrix(self) -> np.ndarray:
        return solve_continuous_lyapunov(
            self.companion_matrix, -np.outer(self.ep, self.ep)
        )

    def transfer_function_squared(self, frequencies: np.ndarray) -> np.ndarray:
        u = np.asarray(frequencies, dtype=float)
        a_value = np.polyval(np.r_[1.0, self.a], 1j * u)
        b_value = np.polynomial.polynomial.polyval(1j * u, self.b_vector)
        return np.abs(b_value / a_value) ** 2

    def exponential_renewal_spectrum(
        self, frequencies: np.ndarray, beta: float, sigma2: float = 1.0
    ) -> np.ndarray:
        """Compute the exponential renewal spectrum of the CARMA model. Equation (8) from Bosserhof's 2026 paper."""
        if beta <= 0 or sigma2 <= 0:
            raise ValueError("beta and sigma2 must be positive")
        
        pedestal = float(self.b_vector @ self.covariance_matrix @ self.b_vector) / beta
        constant =   (beta* sigma2) / (2.0 * np.pi)
        return (
            constant * (pedestal + self.transfer_function_squared(frequencies))
        )
       


@dataclass(frozen=False)
class CarmaModel:
    """CARMA model with parameters and a Levy process."""

    params: CarmaParameters
    levy_process: LevyProcess


    def __post_init__(self):

        # Validate the parameters and the Levy process
        if not isinstance(self.params, CarmaParameters):
            raise ValueError("params must be an instance of CarmaParameters")
        if not isinstance(self.levy_process, LevyProcess):
            raise ValueError("levy_process must be an instance of LevyProcess")
        if not self.params._is_stable:
            raise ValueError(f"The CARMA model is not stable. All roots of the polynomial a(z) must have negative real parts. Actual roots: {self.params._roots}")


    @property
    def roots(self) -> np.ndarray:
        return self.params._roots

    @property
    def is_stable(self) -> bool:
        return self.params._is_stable

    @property
    def companion_matrix(self) -> np.ndarray:
        return self.params.companion_matrix

    @property
    def ep(self) -> np.ndarray:
        """Get the ep vector for the CARMA model."""
        return self.params.ep

    @property
    def b_vector(self) -> np.ndarray:
        return self.params.b_vector

    @property
    def covariance_matrix(self) -> np.ndarray:
        return self.params.covariance_matrix

    def autocovariance(self, lag: float) -> float:
        """Compute gamma_Y(h) = Var(L(1)) b.T exp(A |h|) Sigma b."""
        if not np.isfinite(lag):
            raise ValueError("lag must be finite")
        matrix = self.companion_matrix
        b = self.b_vector
        cov_matrix = self.covariance_matrix
        exp_matrix = expm(matrix * abs(lag))
        return float(self.levy_process.sigma2_l1 * (b @ exp_matrix @ cov_matrix @ b))


    def simulate(
        self,
        times: np.ndarray,
        delta: float = 0.01,

    ) -> np.ndarray:
        """Simulate ``n`` observations at exponential renewal times.

        The first observation is at time zero. Starting from a zero state,
        Euler steps advance through the burn-in and then each renewal gap.
        By default, burn-in lasts ``20 / -max(Re(roots))``; 
        ``delta`` must satisfy the Euler stability bound.
        The Levy driver supplies one exact increment for each Euler step.

        Returns ``values`` with ``values[k] = b.T @ X(times[k])``.
        """

        if not np.isfinite(delta) or delta <= 0:
            raise ValueError("delta must be positive and finite")

        # Forward Euler is stable only when |1 + delta * rho| < 1, for every eigenvalue rho of the companion matrix.
        stability_bound = np.min(-2 * self.roots.real / np.abs(self.roots) ** 2)
        if delta >= stability_bound:
            raise ValueError(f"delta must be less than {stability_bound} for Euler stability")

        # Define burn-in duration as 20 times the inverse of the largest negative real part of the roots
        burn_in = 20 / -np.max(self.roots.real)

        # Define the state-space representation of the CARMA model
        matrix = self.companion_matrix
        ep = self.ep
        b = self.b_vector
        state = np.zeros(self.params.p, dtype=float) # X(t) state vector.

        def euler_advance(duration: float) -> None:
            """Advance the state to the end of one interval exactly."""
            if duration == 0:
                return
            steps = int(np.ceil(duration / delta))
            h = duration / steps
            # Driver times are relative to this interval, starting from zero.
            step_times = np.linspace(0.0, duration, steps + 1)[1:]
            increments, _ = self.levy_process.get_increments(step_times)
            if self.params.p == 2:
                # The two-state Euler update written componentwise avoids
                # allocating small NumPy arrays at every simulation step.
                a1, a2 = self.params.a
                x0, x1 = state
                for increment in increments:
                    x0, x1 = x0 + h * x1, x1 - h * (a2 * x0 + a1 * x1) + increment
                state[:] = x0, x1
                return
            for increment in increments:
                state[:] = state + h * (matrix @ state) + ep * increment

        euler_advance(burn_in)
        values = np.empty(len(times), dtype=float)
        values[0] = b @ state

        for k in range(1, len(times)):
            euler_advance(times[k] - times[k - 1])
            values[k] = b @ state

        return values



if __name__ == "__main__":
    from levy_drivers import *
    from utils import get_renewal_times, plot_carma_series, plot_acf_comparison

    # Define a CARMA(p,q) model with specific parameters and a Levy process
    params = CarmaParameters(a=np.array([0.8, 0.52]), b_free=np.array([0.25]))
    print(f"CARMA parameters: a={params.a}, b_free={params.b_free}, p={params.p}, q={params.q}")
    levy_process = GammaProcess(alpha=1.0, beta=2.0) 
    carma_model = CarmaModel(params=params, levy_process=levy_process)
    print(f"CARMA parameters: a={params.a}, b_free={params.b_free}, p={params.p}, q={params.q}, b_vector={carma_model.b_vector}, roots={carma_model.roots}, is_stable={carma_model.is_stable}")

    # Generate renewal times and simulate the CARMA process
    beta = 1
    times = get_renewal_times(n=1000, beta=beta)
    values = carma_model.simulate(times=times, delta=0.01)

    plot_carma_series(carma_model=carma_model, times=times, values=values)
    plot_acf_comparison(max_lag=30, values=values, model=carma_model, beta=beta)
