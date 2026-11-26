"""Irregular-time periodogram used by Bosserhoff et al. (2026)."""
import numpy as np


def irregular_periodogram(
    times: np.ndarray,
    values: np.ndarray,
    frequencies: np.ndarray,
    chunk_size: int = 4096,
    *,
    center: bool = False,
) -> np.ndarray:
    r"""Evaluate ``|sum exp(-i*u*t_k)y_k|^2 / (2*pi*n)``.

    Frequencies are processed in chunks to keep memory bounded for long
    series. Set ``center=True`` to subtract the sample mean before computing
    the transform; by default, the supplied values are used unchanged.
    """

    t = np.asarray(times, dtype=float)
    y = np.asarray(values, dtype=float)
    u = np.asarray(frequencies, dtype=float)

    if t.ndim != 1 or y.ndim != 1 or t.shape != y.shape:
        raise ValueError("times and values must be one-dimensional and equally sized")
    if len(t) < 3 or not np.all(np.isfinite(t)) or not np.all(np.isfinite(y)):
        raise ValueError("at least three finite observations are required")
    if np.any(np.diff(t) <= 0):
        raise ValueError("times must be strictly increasing")

    if center:
        y = y - y.mean()

    result = np.empty_like(u)
    scale = 2.0 * np.pi * len(t)
    for start in range(0, len(u), chunk_size):
        stop = min(start + chunk_size, len(u))
        transform = np.exp(-1j * np.outer(u[start:stop], t)) @ y
        result[start:stop] = np.abs(transform) ** 2 / scale
    return result

if __name__ == "__main__":
    
    from utils import get_renewal_times
    from integration import TrapezoidalIntegration
    times = get_renewal_times(n=20, beta = 1)
    values = np.random.normal(size=len(times))
    limit = 20.0
    integrator = TrapezoidalIntegration(frequency_limit=limit, points=33)
    frecuencies = integrator.frequencies

    periodogram = irregular_periodogram(times, values, frecuencies)
    print(f"Periodogram: {periodogram.shape}")
    
