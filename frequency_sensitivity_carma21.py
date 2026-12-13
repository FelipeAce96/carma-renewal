"""Paired sensitivity study for the CARMA(2,1) frequency grid.

The default experiment reuses the compound-Poisson, n=500, real-root design.
Each replicate is simulated once and fitted on every (U, m) grid, where
frequencies are ``linspace(-U, U, m)``. Results are saved after each fit and
the command can be resumed with the same output path and design.
"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from simulations_experiment_carma21 import (
    BOUNDS, DESIGNS, EULER_STEP, MAXITER, ROOT, SAMPLING_RATE, TRUE_VARIANCE,
    CarmaEstimator, carma21_resultant, simulate_replication,
)


FIELDS = (
    "driver", "roots", "n", "replicate", "seed", "U", "m", "span",
    "delta_u_times_span", "a1_hat", "a2_hat", "b0_hat", "sigma2_hat",
    "objective", "success", "at_bound",
)


def fit_replication(task: tuple[str, str, int, int, int,
                                tuple[tuple[float, int], ...], float]) -> list[dict]:
    """Fit one seeded trajectory on its still-missing frequency grids."""
    driver, roots, n, replicate, seed, settings, margin = task
    times, values = simulate_replication(driver, n, seed, DESIGNS[roots])
    span = float(times[-1] - times[0])
    estimator = CarmaEstimator(2, 1)
    rows = []
    for U, m in settings:
        fit = estimator.fit_carma_exponential(
            times, values, beta=SAMPLING_RATE,
            frequency_limit=U, frequency_points=m, bounds=BOUNDS,
            seed=seed + 20_000_000, maxiter=MAXITER, center=False,
            periodogram_backend="finufft", coprime_margin=margin,
        )
        coefficients = np.r_[fit.params.a, fit.params.b_free]
        if carma21_resultant(coefficients) < margin - 1e-9:
            raise RuntimeError(f"Inadmissible estimate for replicate {replicate}, U={U}, m={m}")
        at_bound = any(
            abs(value - edge) <= 1e-3 * (upper - lower)
            for value, (lower, upper) in zip(coefficients, BOUNDS)
            for edge in (lower, upper)
        )
        rows.append({
            "driver": driver, "roots": roots, "n": n,
            "replicate": replicate, "seed": seed, "U": U, "m": m,
            "span": span, "delta_u_times_span": 2 * U * span / (m - 1),
            "a1_hat": float(coefficients[0]), "a2_hat": float(coefficients[1]),
            "b0_hat": float(coefficients[2]), "sigma2_hat": float(fit.sigma2_l1),
            "objective": float(fit.objective), "success": bool(fit.success),
            "at_bound": at_bound,
        })
    return rows


def read_fits(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Unexpected columns in {path}")
        return list(reader)


def summarize(rows: list[dict], roots: str, driver: str, n: int,
              U: float, m: int) -> dict:
    """Monte Carlo means and RMSEs for one frequency grid."""
    truth = (*DESIGNS[roots].a, DESIGNS[roots].b0, TRUE_VARIANCE[driver])
    values = np.array([[float(row[name]) for name in
                        ("a1_hat", "a2_hat", "b0_hat", "sigma2_hat")]
                       for row in rows])
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Non-finite estimate for U={U}, m={m}")
    output = {
        "driver": driver, "roots": roots, "n": n, "U": U, "m": m,
        "replications": len(rows),
        "successful_fits": sum(row["success"] in (True, "True") for row in rows),
        "at_bound": sum(row["at_bound"] in (True, "True") for row in rows),
        "coarse_grid": sum(float(row["delta_u_times_span"]) > np.pi for row in rows),
    }
    for index, name in enumerate(("a1", "a2", "b0", "sigma2")):
        output[f"{name}_mean"] = float(values[:, index].mean())
        output[f"{name}_rmse"] = float(np.sqrt(np.mean((values[:, index] - truth[index])**2)))
    return output


def paired_grid_change(rows: list[dict], reference: dict[int, dict]) -> dict:
    """RMS change from the finest m at the same U, paired by replicate."""
    output = {}
    for name in ("a1", "a2", "b0", "sigma2"):
        field = f"{name}_hat"
        differences = [float(row[field]) - float(reference[int(row["replicate"])][field])
                       for row in rows]
        output[f"{name}_grid_rms_change"] = float(np.sqrt(np.mean(np.square(differences))))
    return output


def plot_rmse(summary: list[dict], path: Path) -> None:
    """Show how recovery error changes across U and m."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), sharex=True)
    points = sorted({int(row["m"]) for row in summary})
    limits = sorted({float(row["U"]) for row in summary})
    for ax, name, label in zip(axes.flat,
                               ("a1", "a2", "b0", "sigma2"),
                               ("a₁", "a₂", "b₀", "σ²")):
        for m in points:
            by_limit = {float(row["U"]): float(row[f"{name}_rmse"])
                        for row in summary if int(row["m"]) == m}
            ax.plot(limits, [by_limit[U] for U in limits], marker="o",
                    label=f"m={m:,}")
        ax.set_title(label)
        ax.set_xscale("log")
        ax.set_xticks(limits, [f"{U:g}" for U in limits])
        ax.set_ylabel("RMSE")
        ax.grid(alpha=0.25)
    for ax in axes[-1]:
        ax.set_xlabel("Límite de frecuencia U")
    axes[0, 0].legend(frameon=False, fontsize=8)
    driver_label = {"compound_poisson": "Poisson compuesto",
                    "variance_gamma": "Variance Gamma"}[summary[0]["driver"]]
    fig.suptitle(f"{driver_label}, CARMA(2,1), n={summary[0]['n']}")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def check_design(args: argparse.Namespace) -> None:
    metadata = args.output.with_suffix(args.output.suffix + ".design.json")
    design = {
        "driver": args.driver, "roots": args.roots, "n": args.n,
        "a": list(DESIGNS[args.roots].a), "b0": DESIGNS[args.roots].b0,
        "variance": TRUE_VARIANCE[args.driver], "seed": args.seed,
        "frequency_limits": args.limits, "frequency_points": args.points,
        "coprime_margin": args.coprime_margin,
        "bounds": [list(pair) for pair in BOUNDS],
        "sampling_rate": SAMPLING_RATE, "euler_step": EULER_STEP,
        "maxiter": MAXITER, "center": False, "periodogram_backend": "finufft",
    }
    if args.output.exists():
        if not metadata.exists() or json.loads(metadata.read_text(encoding="utf-8")) != design:
            raise ValueError(f"Design mismatch or missing metadata for {args.output}")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        metadata.write_text(json.dumps(design, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", choices=tuple(TRUE_VARIANCE), default="compound_poisson")
    parser.add_argument("--roots", choices=tuple(DESIGNS), default="real")
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--reps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limits", type=float, nargs="+", default=[10.0, 20.0, 50.0, 100.0])
    parser.add_argument("--points", type=int, nargs="+", default=[4097, 16385, 65537])
    parser.add_argument("--coprime-margin", type=float, default=0.02)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results" / "carma21_cp_n500_frequency_sensitivity.csv")
    args = parser.parse_args()
    if args.n < 3 or args.reps < 1 or args.workers < 1:
        parser.error("n must be at least 3; reps and workers must be positive")
    if (any(not np.isfinite(U) or U <= 0 for U in args.limits)
            or len(set(args.limits)) != len(args.limits)):
        parser.error("limits must be distinct positive finite values")
    if (any(m < 33 or m % 2 == 0 for m in args.points)
            or len(set(args.points)) != len(args.points)):
        parser.error("points must be distinct odd integers of at least 33")
    if not 0 < args.coprime_margin < DESIGNS[args.roots].resultant:
        parser.error("coprime-margin must be positive and below its true value")
    check_design(args)

    settings = tuple((U, m) for U in args.limits for m in args.points)
    previous = read_fits(args.output)
    completed = {(int(row["replicate"]), float(row["U"]), int(row["m"])): row
                 for row in previous}
    if len(completed) != len(previous):
        raise ValueError(f"Duplicate fits in {args.output}")

    driver_index = tuple(TRUE_VARIANCE).index(args.driver)
    tasks = []
    for replicate in range(args.reps):
        seed = args.seed + driver_index * 1_000_000 + args.n * 1000 + replicate
        pending = []
        for U, m in settings:
            key = replicate, U, m
            if key in completed:
                if int(completed[key]["seed"]) != seed:
                    raise ValueError(f"Seed mismatch for {key}")
            else:
                pending.append((U, m))
        if pending:
            tasks.append((args.driver, args.roots, args.n, replicate, seed,
                          tuple(pending), args.coprime_margin))

    with args.output.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if file.tell() == 0:
            writer.writeheader()
            file.flush()
        pool = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
        try:
            fits = pool.map(fit_replication, tasks) if pool else map(fit_replication, tasks)
            done = args.reps - len(tasks)
            for batch in fits:
                for row in batch:
                    writer.writerow(row)
                    file.flush()
                    completed[(row["replicate"], row["U"], row["m"])] = row
                done += 1
                if done % 25 == 0 or done == args.reps:
                    print(f"replications: {done}/{args.reps}", flush=True)
        finally:
            if pool:
                pool.shutdown()

    all_fits = read_fits(args.output)
    summary = []
    finest_m = max(args.points)
    references = {
        U: {int(row["replicate"]): row for row in all_fits
            if float(row["U"]) == U and int(row["m"]) == finest_m
            and int(row["replicate"]) < args.reps}
        for U in args.limits
    }
    for U, m in settings:
        group = [row for row in all_fits if float(row["U"]) == U
                 and int(row["m"]) == m and int(row["replicate"]) < args.reps]
        if len(group) != args.reps:
            raise RuntimeError(f"Expected {args.reps} fits for U={U}, m={m}")
        result = summarize(group, args.roots, args.driver, args.n, U, m)
        result.update(paired_grid_change(group, references[U]))
        summary.append(result)
        print(f"U={U:g}, m={m}: a1={result['a1_mean']:.3f} ({result['a1_rmse']:.3f}), "
              f"a2={result['a2_mean']:.3f} ({result['a2_rmse']:.3f}), "
              f"b0={result['b0_mean']:.3f} ({result['b0_rmse']:.3f}), "
              f"sigma2={result['sigma2_mean']:.3f} ({result['sigma2_rmse']:.3f})")
    summary_path = args.output.with_name(args.output.stem + "_summary.csv")
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    figure_path = args.output.with_name(args.output.stem + "_rmse.png")
    plot_rmse(summary, figure_path)
    print(f"Saved {args.output}, {summary_path}, and {figure_path}")


if __name__ == "__main__":
    main()
