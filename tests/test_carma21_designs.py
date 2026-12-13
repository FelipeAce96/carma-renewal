import argparse
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulations_experiment_carma21 import DESIGNS, check_constrained_design, summarize


class Carma21DesignTests(unittest.TestCase):
    def test_real_and_complex_roots_are_stable_and_coprime(self) -> None:
        real = DESIGNS["real"]
        complex_design = DESIGNS["complex"]
        np.testing.assert_allclose(np.sort(real.roots), [-0.5, -0.3])
        np.testing.assert_allclose(
            np.sort_complex(complex_design.roots),
            [-0.4 - 0.4j, -0.4 + 0.4j],
        )
        for design in (real, complex_design):
            self.assertTrue(np.all(design.roots.real < 0))
            self.assertGreater(design.resultant, 0.02)

    def test_complex_summary_uses_its_own_truth(self) -> None:
        row = {
            "driver": "compound_poisson", "n": 1000,
            "a1_hat": 0.8, "a2_hat": 0.32, "b0_hat": 0.08,
            "sigma2_hat": 2.0, "success": True, "at_bound": False,
            "frequency_points": 4097,
        }
        summary = summarize([row], DESIGNS["complex"])
        for name in ("a1", "a2", "b0", "sigma2"):
            self.assertEqual(summary[f"{name}_rmse"], 0.0)

    def test_existing_output_cannot_change_root_design(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(
                output=Path(directory) / "fits.csv", coprime_margin=0.02,
                grid="adaptive", periodogram_backend="finufft", seed=20261209,
            )
            check_constrained_design(args, DESIGNS["real"])
            args.output.touch()
            with self.assertRaisesRegex(ValueError, "Design mismatch"):
                check_constrained_design(args, DESIGNS["complex"])


if __name__ == "__main__":
    unittest.main()
