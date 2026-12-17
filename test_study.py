import unittest
from study import forecast


class TestStudy(unittest.TestCase):
    def test_forecast(self):
        a = forecast()
        self.assertEqual(len(a['folds']), 5)
        self.assertLess(a['model_mae'], a['baseline_mae'])

    def test_reproducibility(self):
        self.assertEqual(forecast(), forecast())
        self.assertNotEqual(forecast(), forecast(1701))
