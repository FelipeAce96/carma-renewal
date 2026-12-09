import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "carma-renewal"))

from carma import CarmaModel, CarmaParameters
from utils import get_renewal_times


class UnitDrift:
    """Deterministic Levy driver with L(t) = t."""

    def __init__(self):
        self.intervals = []

    @property
    def sigma2_l1(self) -> float:
        return 0.0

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
        times = np.array([0.0])
        values = model.simulate(times=times, delta=0.4)

        np.testing.assert_array_equal(times, [0.0])
        np.testing.assert_allclose(driver.intervals[0], np.linspace(0.4, 20.0, 50))
        np.testing.assert_allclose(values, [1 - 0.6**50])

    def test_each_renewal_gap_ends_at_an_observation(self):
        model, driver = self.make_model()
        times = get_renewal_times(n=5, beta=2.0)
        values = model.simulate(times=times, delta=0.5)

        self.assertEqual(len(times), 5)
        self.assertGreater(times[0], 0.0)
        self.assertTrue(np.all(np.diff(times) > 0))
        self.assertEqual(len(driver.intervals), 5)
        expected = [1 - 0.5**40]
        for gap, step_times in zip(np.diff(times), driver.intervals[1:]):
            steps = int(np.ceil(gap / 0.5))
            self.assertEqual(len(step_times), steps)
            self.assertAlmostEqual(step_times[-1], gap)
            h = gap / steps
            expected.append(1 - (1 - expected[-1]) * (1 - h) ** steps)
        np.testing.assert_allclose(values, expected)

    def test_default_burn_in_and_strict_stability_bound(self):
        model, driver = self.make_model(rate=2.0)
        model.simulate(times=np.array([0.0]), delta=0.5)
        self.assertAlmostEqual(driver.intervals[0][-1], 10.0)
        with self.assertRaisesRegex(ValueError, "Euler stability"):
            model.simulate(times=np.array([0.0]), delta=1.0)

    def test_b_vector_uses_parameter_coefficients(self):
        params = CarmaParameters(a=np.array([3.0, 2.0]), b_free=np.array([0.5]))
        model = CarmaModel(params, UnitDrift())
        np.testing.assert_array_equal(model.b_vector, [0.5, 1.0])

    def test_two_state_euler_matches_matrix_update(self):
        params = CarmaParameters(a=np.array([0.8, 0.15]), b_free=np.array([0.08]))
        driver = UnitDrift()
        model = CarmaModel(params, driver)
        actual = model.simulate(np.array([0.0, 0.3, 1.0]), delta=0.1)

        state = np.zeros(2)
        expected = []
        for step_times in driver.intervals:
            h = step_times[-1] / len(step_times)
            for increment in np.diff(step_times, prepend=0.0):
                state[:] = (state + h * (model.companion_matrix @ state)
                            + model.ep * increment)
            expected.append(model.b_vector @ state)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_carma21_closed_spectrum_matches_state_space(self):
        frequencies = np.linspace(-20.0, 20.0, 513)
        u2 = frequencies**2
        for a1, a2, b0 in ((0.8, 0.15, 0.08), (1.5, 0.5, 0.4)):
            params = CarmaParameters(np.array([a1, a2]), np.array([b0]))
            closed = (1.0 + b0**2 / a2) / (2.0 * a1)
            closed += (b0**2 + u2) / ((a2 - u2) ** 2 + a1**2 * u2)
            closed /= 2.0 * np.pi
            np.testing.assert_allclose(
                closed, params.exponential_renewal_spectrum(frequencies, beta=1.0),
                rtol=1e-12, atol=1e-12,
            )


if __name__ == "__main__":
    unittest.main()
