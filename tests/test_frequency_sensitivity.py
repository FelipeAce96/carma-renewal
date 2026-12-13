import argparse
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from frequency_sensitivity_carma21 import check_design, fit_replication
from simulations_experiment_carma21 import run_replication


class FrequencySensitivityTests(unittest.TestCase):
    def test_resume_rejects_a_changed_frequency_grid(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(
                output=Path(directory) / "fits.csv", driver="compound_poisson",
                roots="real", n=500, seed=20261209,
                limits=[10.0, 20.0], points=[4097, 16385],
                coprime_margin=0.02,
            )
            check_design(args)
            args.output.touch()
            args.limits = [10.0, 50.0]
            with self.assertRaisesRegex(ValueError, "Design mismatch"):
                check_design(args)

    def test_fixed_grid_reuses_the_existing_simulation_design(self) -> None:
        seed = 20261209 + 100 * 1000
        reference = run_replication((
            "compound_poisson", 100, 0, seed, "fixed", "finufft", 0.02, "real"
        ))
        [candidate] = fit_replication((
            "compound_poisson", "real", 100, 0, seed, ((20.0, 4097),), 0.02
        ))
        for name in ("a1_hat", "a2_hat", "b0_hat", "sigma2_hat", "objective"):
            self.assertAlmostEqual(candidate[name], reference[name], places=8)


if __name__ == "__main__":
    unittest.main()
