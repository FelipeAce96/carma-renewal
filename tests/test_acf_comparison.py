import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "carma-renewal"))

from acf import renewal_acf, sample_acf
from carma import CarmaModel, CarmaParameters
from levy_drivers import PoissonProcess


class AcfComparisonTests(unittest.TestCase):
    def test_renewal_acf_for_carma_1_0(self):
        model = CarmaModel(
            CarmaParameters(a=np.array([2.0]), b_free=np.array([])),
            PoissonProcess(_lambda=1.0),
        )
        expected = (0.5 / (0.5 + 2.0)) ** np.arange(5)
        np.testing.assert_allclose(renewal_acf(model, beta=0.5, max_lag=4), expected)

    def test_sample_acf_is_normalized_at_zero(self):
        acf = sample_acf(np.array([1.0, 2.0, 3.0]), max_lag=2)
        np.testing.assert_allclose(acf, [1.0, 0.0, -0.5])


if __name__ == "__main__":
    unittest.main()
