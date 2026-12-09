import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "carma-renewal"))

import levy_drivers
from carma import CarmaModel, CarmaParameters
from estimation import CarmaEstimator, carma21_resultant
from levy_drivers import CompoundPoissonProcess
from utils import get_renewal_times


class CoprimeConstraintTests(unittest.TestCase):
    def test_resultant_detects_common_root(self) -> None:
        self.assertAlmostEqual(carma21_resultant([0.8, 0.15, 0.3]), 0.0)
        self.assertAlmostEqual(carma21_resultant([0.9, 0.2, 0.4]), 0.0)
        self.assertAlmostEqual(carma21_resultant([0.8, 0.15, 0.08]), 0.0924)

    def test_fit_stays_in_admissible_region(self) -> None:
        seed = 20361215
        times = get_renewal_times(100, beta=1.0, seed=seed)
        levy_drivers.rng = np.random.default_rng(seed + 10_000_000)
        model = CarmaModel(
            CarmaParameters(np.array([0.8, 0.15]), np.array([0.08])),
            CompoundPoissonProcess(_lambda=2.0, mu=0.0, sigma2=1.0),
        )
        values = model.simulate(times, delta=0.01)
        result = CarmaEstimator(2, 1).fit_carma_exponential(
            times, values, beta=1.0, frequency_points=4097,
            bounds=((0.2, 2.0), (0.02, 0.6), (0.01, 0.5)),
            seed=seed + 20_000_000, maxiter=100,
            coprime_margin=0.02,
        )
        coefficients = np.r_[result.params.a, result.params.b_free]
        self.assertGreaterEqual(carma21_resultant(coefficients), 0.02 - 1e-10)

    def test_margin_is_validated(self) -> None:
        times = np.array([0.0, 1.0, 2.0])
        values = np.array([0.0, 1.0, 0.0])
        with self.assertRaisesRegex(ValueError, "positive and finite"):
            CarmaEstimator(2, 1).fit_carma_exponential(
                times, values, beta=1.0, coprime_margin=0.0
            )
        with self.assertRaisesRegex(ValueError, "only for CARMA"):
            CarmaEstimator(1, 0).fit_carma_exponential(
                times, values, beta=1.0, coprime_margin=0.02
            )


if __name__ == "__main__":
    unittest.main()
