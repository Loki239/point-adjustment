from itertools import product
from unittest import TestCase

import numpy as np
from sklearn.metrics import f1_score

from pa.metrics import adjust, area_k, episodes, f1_curve, score, threshold_scan
from pa.optimum import expected_equal, proxy_max


class PointAdjustmentTest(TestCase):
    def test_strict_threshold(self):
        labels = np.array([0] + [1] * 10 + [0], dtype=bool)
        alarms = np.zeros(12, dtype=bool)
        alarms[[0, 5]] = True
        corrected = adjust(labels, alarms)
        self.assertEqual(alarms.sum(), 2)
        self.assertEqual(corrected.sum(), 11)
        self.assertAlmostEqual(score(labels, alarms), 2 / 12)
        self.assertAlmostEqual(score(labels, corrected), 20 / 21)
        np.testing.assert_array_equal(adjust(labels, alarms, 10), alarms)
        self.assertAlmostEqual(area_k(labels, alarms), 0.1 * 20 / 21 + 0.9 * 2 / 12)

    def test_edges(self):
        start, end = episodes([1, 1, 0, 1])
        np.testing.assert_array_equal(start, [0, 3])
        np.testing.assert_array_equal(end, [2, 4])
        self.assertEqual(score([0], [0]), 0)
        np.testing.assert_array_equal(f1_curve([0, 0], [1, 0], [0, 100]), [0, 0])
        with self.assertRaises(ValueError):
            adjust([1], [True], -1)
        with self.assertRaises(ValueError):
            adjust([0], [], 0)

    def test_curve_matches_direct_scoring(self):
        rng = np.random.default_rng(42)
        grid = np.arange(101)
        for _ in range(30):
            y = rng.random(80) < 0.45
            alarms = rng.random(80) < 0.2
            curve = f1_curve(y, alarms, grid)
            direct = [score(y, adjust(y, alarms, k)) for k in grid]
            np.testing.assert_allclose(curve, direct)
            self.assertTrue(np.all(np.diff(curve) <= 0))
            np.testing.assert_array_equal(adjust(y, alarms, 100), alarms)
            np.testing.assert_array_equal(adjust(y, alarms)[~y], alarms[~y])

    def test_threshold_scan(self):
        for seed in range(50):
            rng = np.random.default_rng(seed)
            y = rng.random(120) > 0.6
            values = rng.random(120)
            raw, pa = threshold_scan(y, values)
            for i in [0, 5, 39, 89, 119]:
                alarms = values >= np.sort(values)[::-1][i]
                self.assertAlmostEqual(raw[i], f1_score(y, alarms))
                self.assertAlmostEqual(pa[i], f1_score(y, adjust(y, alarms)))
        with self.assertRaises(ValueError):
            threshold_scan([0, 1], [0.5, 0.5])

    def test_expectation_by_enumeration(self):
        # Два эпизода длины 2. Всего 64 возможных последовательности тревог.
        labels = [1, 1, 0, 1, 1, 0]
        for p in (0.0, 0.01, 0.25, 0.5, 1.0):
            expected = 0.0
            for alarms in product((False, True), repeat=6):
                hits = sum(alarms)
                probability = p**hits * (1 - p) ** (6 - hits)
                expected += probability * score(labels, adjust(labels, alarms))
            self.assertAlmostEqual(expected, expected_equal(p, 6, 2, 4))
        self.assertEqual(proxy_max(1, 0.1), 1.0)
        self.assertAlmostEqual(proxy_max(500, 0.1), 0.00819274, places=7)
