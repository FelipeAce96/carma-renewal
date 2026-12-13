"""Explore the paper's CLT for the CARMA(2,1) coefficient estimator.

Read the saved Monte Carlo estimates; no new trajectories are simulated.
The theorem concerns theta=(a1,a2,b0), not the separate Levy variance estimate.
Use ``--constrained`` for the real-root rerun and ``--complex`` for the
complex-root experiment, both with a coprime margin. The CSV diagnostics
include all four sample sizes; the Q-Q figures compare n=1000 and 5000.
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.stats import chi2, kurtosis, norm, normaltest, skew

from simulations_experiment_carma21 import DESIGNS


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
INPUTS = (
    RESULTS / "carma21_v2_500_adaptive.csv",
    RESULTS / "carma21_v2_n5000_adaptive.csv",
)
PARAMETERS = ("a1_hat", "a2_hat", "b0_hat")
DRIVERS = ("compound_poisson", "variance_gamma")
SIZES = (100, 500, 1000, 5000)


def load_groups(inputs: tuple[Path, ...], sizes: tuple[int, ...]) -> dict[tuple[str, int], list[dict]]:
    groups = {(driver, n): [] for driver in DRIVERS for n in sizes}
    seen = set()
    for path in inputs:
        with path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                key = row["driver"], int(row["n"])
                identity = (*key, int(row["replicate"]))
                if key not in groups or identity in seen:
                    raise ValueError(f"Unexpected or duplicate replication: {identity}")
                groups[key].append(row)
                seen.add(identity)
    for key, rows in groups.items():
        if len(rows) != 500:
            raise ValueError(f"Expected 500 replications for {key}, found {len(rows)}")
    return groups


def scaled_errors(rows: list[dict], n: int, truth: np.ndarray) -> np.ndarray:
    estimates = np.array([[float(row[name]) for name in PARAMETERS] for row in rows])
    if not np.all(np.isfinite(estimates)):
        raise ValueError("Non-finite coefficient estimate")
    return np.sqrt(n) * (estimates - truth)


def summarize(groups: dict[tuple[str, int], list[dict]], sizes: tuple[int, ...],
              truth: np.ndarray) -> list[dict]:
    output = []
    for driver in DRIVERS:
        for n in sizes:
            rows = groups[driver, n]
            errors = scaled_errors(rows, n, truth)
            for j, name in enumerate(PARAMETERS):
                z = errors[:, j]
                standardized = (z - z.mean()) / z.std(ddof=1)
                output.append({
                    "driver": driver, "n": n,
                    "parameter": name.removesuffix("_hat"),
                    "replications": len(rows),
                    "mean_scaled_error": float(z.mean()),
                    "sd_scaled_error": float(z.std(ddof=1)),
                    "skewness": float(skew(z, bias=False)),
                    "excess_kurtosis": float(kurtosis(z, fisher=True, bias=False)),
                    "normaltest_p": float(normaltest(z).pvalue),
                    "standardized_q025": float(np.quantile(standardized, 0.025)),
                    "standardized_q975": float(np.quantile(standardized, 0.975)),
                    "successful_fits": sum(row["success"] == "True" for row in rows),
                    "at_bound": sum(row["at_bound"] == "True" for row in rows),
                })
    return output


def plot_qq(groups: dict[tuple[str, int], list[dict]], path: Path,
            truth: np.ndarray) -> None:
    levels = np.linspace(0.01, 0.99, 99)
    theoretical = norm.ppf(levels)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), sharex=True, sharey=True)
    labels = {"compound_poisson": "Poisson compuesto",
              "variance_gamma": "Variance Gamma"}
    colors = {1000: "#ca5b31", 5000: "#256a9b"}

    for row_index, driver in enumerate(DRIVERS):
        for column_index, name in enumerate(PARAMETERS):
            ax = axes[row_index, column_index]
            ax.plot([-3, 3], [-3, 3], color="0.45", lw=1, ls="--")
            for n in (1000, 5000):
                errors = scaled_errors(groups[driver, n], n, truth)[:, column_index]
                standardized = (errors - errors.mean()) / errors.std(ddof=1)
                ax.plot(theoretical, np.quantile(standardized, levels),
                        color=colors[n], lw=1.6, label=f"n={n}")
            ax.set_title(f"{labels[driver]}: {name.removesuffix('_hat')}")
            ax.grid(alpha=0.2)
            if row_index == 1:
                ax.set_xlabel("Cuantil normal teórico")
            if column_index == 0:
                ax.set_ylabel("Cuantil empírico estandarizado")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Diagnóstico Q-Q de √n(θ̂ − θ₀)", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_joint_qq(groups: dict[tuple[str, int], list[dict]], path: Path,
                  truth: np.ndarray) -> None:
    """Compare squared Mahalanobis distances with chi-square(3) quantiles."""
    levels = np.linspace(0.01, 0.99, 99)
    theoretical = chi2.ppf(levels, df=3)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.1), sharex=True, sharey=True)
    labels = {"compound_poisson": "Poisson compuesto",
              "variance_gamma": "Variance Gamma"}
    for ax, driver in zip(axes, DRIVERS):
        ax.plot([0, 15], [0, 15], color="0.45", lw=1, ls="--")
        for n, color in ((1000, "#ca5b31"), (5000, "#256a9b")):
            errors = scaled_errors(groups[driver, n], n, truth)
            centered = errors - errors.mean(axis=0)
            inverse_covariance = np.linalg.inv(np.cov(errors, rowvar=False))
            distances = np.einsum(
                "ni,ij,nj->n", centered, inverse_covariance, centered
            )
            ax.plot(theoretical, np.quantile(distances, levels),
                    color=color, lw=1.6, label=f"n={n}")
        ax.set_title(labels[driver])
        ax.set_xlabel("Cuantil teórico χ²(3)")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Cuantil empírico de distancia²")
    axes[0].legend(frameon=False)
    fig.suptitle("Diagnóstico conjunto de (a₁, a₂, b₀)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def population_curvature_eigenvalues(truth: np.ndarray) -> np.ndarray:
    """Numerically approximate eigenvalues of -W in equation (31), sigma²=1."""
    nodes, weights = leggauss(1024)
    frequencies = np.tan(np.pi * nodes / 2.0)
    weights *= np.pi / 2.0  # du/(1+u²) becomes dt for u=tan(t).
    u2 = frequencies**2

    def spectrum(theta: np.ndarray) -> np.ndarray:
        a1, a2, b0 = theta
        pedestal = (1.0 + b0**2 / a2) / (2.0 * a1)
        transfer = (b0**2 + u2) / ((a2 - u2) ** 2 + a1**2 * u2)
        return (pedestal + transfer) / (2.0 * np.pi)

    phi = spectrum(truth)
    derivatives = []
    for index in range(len(truth)):
        h = 1e-5 * truth[index]
        high, low = truth.copy(), truth.copy()
        high[index] += h
        low[index] -= h
        phi_high, phi_low = spectrum(high), spectrum(low)
        log_phi_derivative = (np.log(phi_high) - np.log(phi_low)) / (2.0 * h)
        log_scale_derivative = (
            np.log(np.dot(weights, phi_high))
            - np.log(np.dot(weights, phi_low))
        ) / (2.0 * h)
        derivatives.append(log_phi_derivative - log_scale_derivative)
    score = np.array(derivatives).T
    minus_w = (score.T * (weights * phi)) @ score
    return np.linalg.eigvalsh(minus_w)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--constrained", action="store_true",
                        help="Analyze the real-root coprime experiment")
    parser.add_argument("--complex", action="store_true",
                        help="Analyze the complex-root coprime experiment")
    args = parser.parse_args()
    if args.complex and args.constrained:
        parser.error("Choose either --complex or --constrained")
    if args.complex:
        inputs = (RESULTS / "carma21_complex_coprime_100_500.csv",
                  RESULTS / "carma21_complex_coprime_1000_5000.csv")
        sizes = SIZES
        stem = "carma21_complex_normality"
        design = DESIGNS["complex"]
    elif args.constrained:
        inputs = (RESULTS / "carma21_real_coprime_100_500.csv",
                  RESULTS / "carma21_v2_coprime_1000_5000.csv")
        sizes = SIZES
        stem = "carma21_coprime_normality"
        design = DESIGNS["real"]
    else:
        inputs = INPUTS
        sizes = SIZES
        stem = "carma21_normality"
        design = DESIGNS["real"]
    truth = np.array((*design.a, design.b0))
    groups = load_groups(inputs, sizes)
    summaries = summarize(groups, sizes, truth)
    csv_path = RESULTS / f"{stem}_diagnostics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)
    image_path = RESULTS / f"{stem}_qq.png"
    plot_qq(groups, image_path, truth)
    joint_image_path = RESULTS / f"{stem}_joint_qq.png"
    plot_joint_qq(groups, joint_image_path, truth)
    print("Eigenvalues of -W at truth (unit Levy variance):",
          np.round(population_curvature_eigenvalues(truth), 6))
    for row in summaries:
        if row["n"] == 5000:
            print(f"{row['driver']:17s} {row['parameter']:2s}: "
                  f"scaled mean={row['mean_scaled_error']:+.2f}, "
                  f"SD={row['sd_scaled_error']:.2f}, "
                  f"skew={row['skewness']:.2f}, "
                  f"normaltest p={row['normaltest_p']:.3g}")
    print(f"Saved {csv_path}, {image_path}, and {joint_image_path}")


if __name__ == "__main__":
    main()
