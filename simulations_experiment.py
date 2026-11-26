"""Repeat the CARMA(1,0) Monte Carlo experiment from Table 5.3.

Run from this directory with ``python simulations_experiment.py``. The defaults
produce 50 compound-Poisson and 30 variance-Gamma replications for each of
100, 500, and 1000 observations. Use ``--compound-reps 1 --vg-reps 1`` for
a quick check. Individual fits and their summary are written to CSV files.

The original table's random seeds are unknown, so the Monte Carlo averages
will be close to, but not identical to, the published numbers.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np


# The v2 source directory has a hyphen, so its modules are imported by path.
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src" / "carma-renewal"))

import levy_drivers
from carma import CarmaModel, CarmaParameters
from estimation import CarmaEstimator
from levy_drivers import CompoundPoissonProcess, SymmetricVarianceGammaProcess
from utils import get_renewal_times


# Parameters described in Table 5.3.
THETA_TRUE = 1.0
SAMPLING_RATE = 1.0
EULER_STEP = 0.01
FREQUENCY_LIMIT = 20.0
FREQUENCY_POINTS = 4097
THETA_BOUNDS = (0.05, 5.0)
TRUE_VARIANCE = {"compound_poisson": 2.0, "variance_gamma": 0.5}


def simulate_sample(driver: str, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Simulate one trajectory using the v2 Euler CARMA simulator."""
    times = get_renewal_times(n, beta=SAMPLING_RATE, seed=seed)

    # levy_drivers stores its RNG at module level. Resetting it here makes
    # replications independent and reproducible, separate from arrival times.
    levy_drivers.rng = np.random.default_rng(seed + 10_000_000)

    if driver == "compound_poisson":
        # Intensity 2, normal jumps N(0,1): Var[L(1)] = 2.
        noise = CompoundPoissonProcess(_lambda=2.0, mu=0.0, sigma2=1.0)
    elif driver == "variance_gamma":
        # Difference of two Gamma processes: alpha=1, rate=2, Var[L(1)]=0.5.
        noise = SymmetricVarianceGammaProcess(alpha=1.0, beta=2.0)
    else:
        raise ValueError(f"unknown driver: {driver}")

    parameters = CarmaParameters(a=np.array([THETA_TRUE]), b_free=np.array([]))
    values = CarmaModel(parameters, noise).simulate(times=times, delta=EULER_STEP)
    return times, values


def fit_sample(estimator: CarmaEstimator, times: np.ndarray,
               values: np.ndarray) -> tuple[float, float, bool]:
    """Estimate theta and the Lévy variance from one trajectory."""
    result = estimator.fit_ou_exponential(
        times, values, beta=SAMPLING_RATE,
        frequency_limit=FREQUENCY_LIMIT,
        frequency_points=FREQUENCY_POINTS,
        bounds=THETA_BOUNDS,
        center=False,  # Both simulated Lévy drivers already have mean zero.
    )
    return float(result.params.a[0]), float(result.sigma2_l1), result.success


def summarize(rows: list[dict]) -> dict:
    """Compute Monte Carlo means and root mean squared errors."""
    theta = np.array([row["theta_hat"] for row in rows])
    sigma2 = np.array([row["sigma2_hat"] for row in rows])
    driver = rows[0]["driver"]
    return {
        "driver": driver,
        "n": rows[0]["n"],
        "replications": len(rows),
        "theta_mean": float(np.mean(theta)),
        "theta_rmse": float(np.sqrt(np.mean((theta - THETA_TRUE) ** 2))),
        "sigma2_mean": float(np.mean(sigma2)),
        "sigma2_rmse": float(np.sqrt(np.mean((sigma2 - TRUE_VARIANCE[driver]) ** 2))),
        "successful_fits": sum(row["success"] for row in rows),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 500, 1000])
    parser.add_argument("--compound-reps", type=int, default=50)
    parser.add_argument("--vg-reps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "table53_v2.csv")
    args = parser.parse_args()

    if any(n < 3 for n in args.sizes) or args.compound_reps < 1 or args.vg_reps < 1:
        parser.error("sizes must be at least 3 and replication counts must be positive")

    estimator = CarmaEstimator(p=1, q=0)
    all_fits = []
    summaries = []
    repetitions = {"compound_poisson": args.compound_reps,
                   "variance_gamma": args.vg_reps}

    for driver_index, (driver, count) in enumerate(repetitions.items()):
        for n in args.sizes:
            group = []
            for replicate in range(count):
                # Unique seeds for each driver, sample size, and replication.
                seed = args.seed + driver_index * 1_000_000 + n * 1000 + replicate
                times, values = simulate_sample(driver, n, seed)
                theta_hat, sigma2_hat, success = fit_sample(estimator, times, values)
                group.append({
                    "driver": driver, "n": n, "replicate": replicate,
                    "seed": seed, "theta_hat": theta_hat,
                    "sigma2_hat": sigma2_hat, "success": success,
                })

            all_fits.extend(group)
            summary = summarize(group)
            summaries.append(summary)
            print(
                f"{driver:17s} n={n:4d}  "
                f"theta={summary['theta_mean']:.3f} ({summary['theta_rmse']:.3f})  "
                f"sigma2={summary['sigma2_mean']:.3f} ({summary['sigma2_rmse']:.3f})  "
                f"success={summary['successful_fits']}/{count}",
                flush=True,
            )

    write_csv(args.output, all_fits)
    summary_path = args.output.with_name(args.output.stem + "_summary.csv")
    write_csv(summary_path, summaries)
    print(f"Saved {args.output} and {summary_path}")


if __name__ == "__main__":
    main()
