import unittest
from datetime import date
import numpy as np
from run import features


class LagTests(unittest.TestCase):
    def test_lags_end_yesterday(self):
        row = features(date(2024, 1, 1), np.arange(1, 29))
        self.assertEqual(row[:7], [0, 1, 28, 22, 15, 25, 14.5])

    def test_weekly_baseline(self):
        history = np.tile(np.arange(7), 4)
        self.assertEqual(features(date(2024, 1, 1), history)[3], 0)
