import numpy as np

class TrapezoidalIntegration:
    def __init__(self, frequency_limit: float = 20.0, points: int = 4097, normalize: bool = True):

        if frequency_limit <= 0:
            raise ValueError("frequency_limit must be positive")
        if points < 33 or points % 2 == 0:
            raise ValueError("points must be an odd integer of at least 33")

        frequencies = np.linspace(-frequency_limit, frequency_limit, points)
        step = frequencies[1] - frequencies[0]
        weights = np.full(points, step)
        weights[[0, -1]] *= 0.5  # First and last points have half weight.
        if normalize:
            weights /= 1.0 + frequencies**2

        self.step = step
        self.frequencies = frequencies
        self.weights = weights

    def integrate(self, values: np.ndarray) -> float:
        """Approximate the integral of values(x) / (1 + x**2) over the grid."""
        values = np.asarray(values, dtype=float)
        if values.shape != self.frequencies.shape:
            raise ValueError("values must have one entry per quadrature node")
        return float(np.dot(self.weights, values))


if __name__ == "__main__":
    limit = 20.0
    integrator = TrapezoidalIntegration(frequency_limit=limit, points=5001, normalize=False)
    x = integrator.frequencies
    values = x**2

    result = integrator.integrate(values)
    exact = 2 * limit**3 / 3
    print("Integral of x^2 from -20 to 20:")
    print(f"  Numerical: {result:.8f}")
    print(f"  Exact:     {exact:.8f}")
