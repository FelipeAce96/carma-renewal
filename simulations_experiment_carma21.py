"""Monte Carlo parameter recovery for a CARMA(2,1) model.

The design follows ``simulations_experiment.py``: exponential observation gaps,
two centered Levy drivers, Euler simulation, and the exponential-renewal Whittle
estimator. The frequency grid adapts to each observed time span. Each fit is
appended to a CSV file, so a stopped run can be resumed.

The default ``--roots real`` reproduces the existing design with AR roots
-0.3 and -0.5. ``--roots complex`` uses -0.4 +/- 0.4i. Run with
``--workers 4`` for parallel replications; use ``--reps 2`` for a smoke test.
"""

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src" / "carma-renewal"))

import levy_drivers
from carma import CarmaModel, CarmaParameters
from estimation import CarmaEstimator, carma21_resultant
from levy_drivers import CompoundPoissonProcess, SymmetricVarianceGammaProcess
from utils import get_renewal_times


@dataclass(frozen=True)
class Design:
    """True CARMA coefficients for one root configuration."""

    a: tuple[float, float]
    b0: float

    @property
    def roots(self) -> np.ndarray:
        return np.roots((1.0, *self.a))

    @property
    def resultant(self) -> float:
        return carma21_resultant((*self.a, self.b0))


DESIGNS = {
    "real": Design((0.8, 0.15), 0.08),     # -0.3, -0.5
    "complex": Design((0.8, 0.32), 0.08),  # -0.4 +/- 0.4i
}
TRUE_VARIANCE = {"compound_poisson": 2.0, "variance_gamma": 0.5}
DRIVERS = tuple(TRUE_VARIANCE)

SAMPLING_RATE = 1.0
EULER_STEP = 0.01
FREQUENCY_LIMIT = 20.0
MIN_FREQUENCY_POINTS = 4097
BOUNDS = ((0.2, 2.0), (0.02, 0.6), (0.01, 0.5))
MAXITER = 100

FIT_FIELDS = (
    "driver", "n", "replicate", "seed", "a1_hat", "a2_hat", "b0_hat",
    "sigma2_hat", "objective", "frequency_points", "success", "at_bound",
)


def frequency_points(times: np.ndarray, grid: str) -> int:
    """Resolve oscillations of the periodogram over the observed time span."""
    if grid == "fixed":
        return MIN_FREQUENCY_POINTS
    span = float(times[-1] - times[0])
    required = 2 * int(np.ceil(2 * FREQUENCY_LIMIT * span / np.pi)) + 1
    return max(MIN_FREQUENCY_POINTS, required)


def simulate_replication(driver: str, n: int, seed: int,
                         design: Design) -> tuple[np.ndarray, np.ndarray]:
    """Generate one trajectory with the same seeding as the main experiment."""
    times = get_renewal_times(n, beta=SAMPLING_RATE, seed=seed)
    levy_drivers.rng = np.random.default_rng(seed + 10_000_000)

    if driver == "compound_poisson":
        noise = CompoundPoissonProcess(_lambda=2.0, mu=0.0, sigma2=1.0)
    elif driver == "variance_gamma":
        noise = SymmetricVarianceGammaProcess(alpha=1.0, beta=2.0)
    else:
        raise ValueError(f"Unknown driver: {driver}")

    params = CarmaParameters(a=np.array(design.a), b_free=np.array([design.b0]))
    values = CarmaModel(params, noise).simulate(times=times, delta=EULER_STEP)
    return times, values


def run_replication(task: tuple[str, int, int, int, str, str, float | None, str]) -> dict:
    """Simulate and fit one independently seeded trajectory."""
    driver, n, replicate, seed, grid, periodogram_backend, coprime_margin, roots = task
    times, values = simulate_replication(driver, n, seed, DESIGNS[roots])
    result = CarmaEstimator(2, 1).fit_carma_exponential(
        times, values, beta=SAMPLING_RATE,
        frequency_limit=FREQUENCY_LIMIT,
        frequency_points=frequency_points(times, grid),
        bounds=BOUNDS,
        seed=seed + 20_000_000,
        maxiter=MAXITER,
        center=False,  # Both Levy drivers are centered by construction.
        periodogram_backend=periodogram_backend,
        coprime_margin=coprime_margin,
    )

    estimates = np.r_[result.params.a, result.params.b_free]
    at_bound = any(
        abs(value - edge) <= 1e-3 * (upper - lower)
        for value, (lower, upper) in zip(estimates, BOUNDS)
        for edge in (lower, upper)
    )
    return {
        "driver": driver, "n": n, "replicate": replicate, "seed": seed,
        "a1_hat": float(estimates[0]), "a2_hat": float(estimates[1]),
        "b0_hat": float(estimates[2]), "sigma2_hat": float(result.sigma2_l1),
        "objective": float(result.objective),
        "frequency_points": result.frequency_points,
        "success": bool(result.success),
        "at_bound": at_bound,
    }


def read_fits(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != FIT_FIELDS:
            raise ValueError(f"Unexpected CSV columns in {path}")
        return list(reader)


def summarize(rows: list[dict], design: Design) -> dict:
    """Monte Carlo means and RMSEs, including finite fits at a search bound."""
    driver = rows[0]["driver"]
    truth = dict(a1_hat=design.a[0], a2_hat=design.a[1], b0_hat=design.b0,
                 sigma2_hat=TRUE_VARIANCE[driver])
    output = {
        "driver": driver, "n": int(rows[0]["n"]), "replications": len(rows),
        "successful_fits": sum(row["success"] in (True, "True") for row in rows),
        "at_bound": sum(row["at_bound"] in (True, "True") for row in rows),
        "min_frequency_points": min(int(row["frequency_points"]) for row in rows),
        "max_frequency_points": max(int(row["frequency_points"]) for row in rows),
    }
    for name, true_value in truth.items():
        estimates = np.array([float(row[name]) for row in rows])
        if not np.all(np.isfinite(estimates)):
            raise ValueError(f"Non-finite {name} estimate in {driver}, n={output['n']}")
        stem = name.removesuffix("_hat")
        output[f"{stem}_mean"] = float(np.mean(estimates))
        output[f"{stem}_rmse"] = float(np.sqrt(np.mean((estimates - true_value) ** 2)))
    return output


def write_summary(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def check_constrained_design(args: argparse.Namespace, design: Design) -> None:
    """Prevent resuming a constrained experiment with a different design."""
    if args.coprime_margin is None:
        return
    metadata_path = args.output.with_suffix(args.output.suffix + ".design.json")
    design = {
        "a": list(design.a), "b0": design.b0,
        "bounds": [list(bound) for bound in BOUNDS],
        "coprime_margin": args.coprime_margin, "euler_step": EULER_STEP,
        "frequency_limit": FREQUENCY_LIMIT,
        "grid": args.grid, "min_frequency_points": MIN_FREQUENCY_POINTS,
        "periodogram_backend": args.periodogram_backend,
        "sampling_rate": SAMPLING_RATE, "seed": args.seed,
    }
    if args.output.exists():
        if not metadata_path.exists():
            raise ValueError(f"Missing design metadata for {args.output}")
        saved = json.loads(metadata_path.read_text(encoding="utf-8"))
        if saved != design:
            raise ValueError(f"Design mismatch for {args.output}")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(
            json.dumps(design, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 500, 1000])
    parser.add_argument("--reps", type=int, default=500, help="Replications per driver and size")
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--grid", choices=("adaptive", "fixed"), default="adaptive")
    parser.add_argument("--periodogram-backend", choices=("direct", "finufft"),
                        default="direct")
    parser.add_argument("--roots", choices=tuple(DESIGNS), default="real",
                        help="True AR root configuration (default: real)")
    parser.add_argument("--coprime-margin", type=float,
                        help="Require a(-b0) >= this positive value")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    design = DESIGNS[args.roots]
    if any(n < 3 for n in args.sizes) or args.reps < 1 or args.workers < 1:
        parser.error("Sizes must be at least 3; reps and workers must be positive")
    if (args.coprime_margin is not None
            and (not np.isfinite(args.coprime_margin)
                 or not 0 < args.coprime_margin < design.resultant)):
        parser.error(f"coprime-margin must lie between 0 and {design.resultant:g}")
    if args.output is None:
        suffix = "_coprime" if args.coprime_margin is not None else ""
        root_suffix = "_complex" if args.roots == "complex" else ""
        args.output = ROOT / "results" / f"carma21_v2_500_{args.grid}{root_suffix}{suffix}.csv"
    check_constrained_design(args, design)

    previous = read_fits(args.output)
    completed = {(r["driver"], int(r["n"]), int(r["replicate"])): r
                 for r in previous}
    if len(completed) != len(previous):
        raise ValueError(f"Duplicate replications in {args.output}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIT_FIELDS)
        if file.tell() == 0:
            writer.writeheader()
            file.flush()

        for driver_index, driver in enumerate(DRIVERS):
            for n in args.sizes:
                tasks = []
                for replicate in range(args.reps):
                    seed = args.seed + driver_index * 1_000_000 + n * 1000 + replicate
                    key = (driver, n, replicate)
                    if key in completed:
                        if int(completed[key]["seed"]) != seed:
                            raise ValueError(f"Seed mismatch for {key} in {args.output}")
                        expected_points = frequency_points(
                            get_renewal_times(n, beta=SAMPLING_RATE, seed=seed), args.grid
                        )
                        if int(completed[key]["frequency_points"]) != expected_points:
                            raise ValueError(f"Frequency grid mismatch for {key} in {args.output}")
                    else:
                        tasks.append((driver, n, replicate, seed, args.grid,
                                      args.periodogram_backend, args.coprime_margin,
                                      args.roots))

                pool = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
                try:
                    fits = pool.map(run_replication, tasks) if pool else map(run_replication, tasks)
                    done = args.reps - len(tasks)
                    for row in fits:
                        writer.writerow(row)
                        file.flush()
                        done += 1
                        if done % 25 == 0 or done == args.reps:
                            print(f"{driver} n={n}: {done}/{args.reps}", flush=True)
                finally:
                    if pool:
                        pool.shutdown()

    all_fits = read_fits(args.output)
    summaries = []
    for driver in DRIVERS:
        for n in args.sizes:
            group = [r for r in all_fits if r["driver"] == driver and int(r["n"]) == n
                     and int(r["replicate"]) < args.reps]
            if len(group) != args.reps:
                raise RuntimeError(f"Expected {args.reps} fits for {driver}, n={n}")
            summary = summarize(group, design)
            summaries.append(summary)
            metrics = "  ".join(
                f"{key}={summary[key + '_mean']:.3f} ({summary[key + '_rmse']:.3f})"
                for key in ("a1", "a2", "b0", "sigma2")
            )
            print(f"{driver:17s} n={n:4d}  {metrics}  "
                  f"success={summary['successful_fits']}/{args.reps}  "
                  f"at_bound={summary['at_bound']}/{args.reps}", flush=True)

    summary_path = args.output.with_name(args.output.stem + "_summary.csv")
    write_summary(summary_path, summaries)
    print(f"Saved {args.output} and {summary_path}")


if __name__ == "__main__":
    main()
