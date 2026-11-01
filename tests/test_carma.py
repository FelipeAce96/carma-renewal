import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "carma-renewal"))

from carma import CarmaModel, CarmaParameters


class UnitDrift:
    """Deterministic Levy driver with L(t) = t."""

    def __init__(self):
        self.intervals = []

    def get_increments(self, times: np.ndarray):
        self.intervals.append(times.copy())
        increments = np.diff(times, prepend=0.0)
        return increments, np.cumsum(increments)


class CarmaSimulationTests(unittest.TestCase):
    def make_model(self, rate=1.0):
        driver = UnitDrift()
        params = CarmaParameters(a=np.array([rate]), b_free=np.array([]))
        return CarmaModel(params, driver), driver

    def test_burn_in_uses_exact_endpoint_and_euler_steps(self):
        model, driver = self.make_model()
        times, values = model.simulate(n=1, delta=0.4, burn_in=1.0)

        np.testing.assert_array_equal(times, [0.0])
        np.testing.assert_allclose(driver.intervals[0], [1 / 3, 2 / 3, 1])
        np.testing.assert_allclose(values, [1 - (2 / 3) ** 3])

    def test_each_renewal_gap_ends_at_an_observation(self):
        model, driver = self.make_model()
        times, values = model.simulate(n=5, beta_samp=2.0, delta=0.5, burn_in=0.0)

        self.assertEqual(len(times), 5)
        self.assertEqual(times[0], 0.0)
        self.assertTrue(np.all(np.diff(times) > 0))
        self.assertEqual(len(driver.intervals), 4)
        expected = [0.0]
        for gap, step_times in zip(np.diff(times), driver.intervals):
            steps = int(np.ceil(gap / 0.5))
            self.assertEqual(len(step_times), steps)
            self.assertAlmostEqual(step_times[-1], gap)
            h = gap / steps
            expected.append(1 - (1 - expected[-1]) * (1 - h) ** steps)
        np.testing.assert_allclose(values, expected)

    def test_default_burn_in_and_strict_stability_bound(self):
        model, driver = self.make_model(rate=2.0)
        model.simulate(n=1, delta=0.5)
        self.assertAlmostEqual(driver.intervals[0][-1], 10.0)
        with self.assertRaisesRegex(ValueError, "Euler stability"):
            model.simulate(n=1, delta=1.0, burn_in=0.0)

    def test_b_vector_uses_parameter_coefficients(self):
        params = CarmaParameters(a=np.array([3.0, 2.0]), b_free=np.array([0.5]))
        model = CarmaModel(params, UnitDrift())
        np.testing.assert_array_equal(model.b_vector, [0.5, 1.0])


if __name__ == "__main__":
    unittest.main()
