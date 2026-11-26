import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "carma-renewal"))

from estimation import CarmaEstimator
from periodogram import irregular_periodogram


class CenteringTests(unittest.TestCase):
    def test_periodogram_centering_matches_manual_subtraction(self) -> None:
        times = np.array([0.1, 0.5, 1.4, 2.0])
        values = np.array([3.0, 4.0, 2.0, 5.0])
        original = values.copy()
        frequencies = np.linspace(-2.0, 2.0, 9)

        actual = irregular_periodogram(times, values, frequencies, center=True)
        expected = irregular_periodogram(times, values - values.mean(), frequencies)
        np.testing.assert_allclose(actual, expected)
        np.testing.assert_array_equal(
            irregular_periodogram(times, values, frequencies),
            irregular_periodogram(times, values, frequencies, center=False),
        )
        np.testing.assert_array_equal(values, original)

    def test_estimate_centering_is_invariant_to_constant_offset(self) -> None:
        rng = np.random.default_rng(2026)
        times = np.cumsum(rng.exponential(size=60))
        values = np.sin(times) + rng.normal(scale=0.2, size=len(times))
        estimator = CarmaEstimator(1, 0)

        for use_ou_method in (True, False):
            with self.subTest(use_ou_method=use_ou_method):
                options = dict(beta=1.0, frequency_points=257, seed=7, maxiter=3,
                               use_ou_method=use_ou_method)
                actual = estimator.estimate(times, values + 3.0, center=True, **options)
                expected = estimator.estimate(
                    times, values - values.mean(), center=False, **options
                )

                np.testing.assert_allclose(actual.params.a, expected.params.a)
                np.testing.assert_allclose(actual.sigma2_l1, expected.sigma2_l1)
                np.testing.assert_allclose(actual.objective, expected.objective)


if __name__ == "__main__":
    unittest.main()
