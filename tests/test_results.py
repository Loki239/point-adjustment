"""Проверка итоговых таблиц по отдельным запускам и контрольным примерам."""

from pathlib import Path
from unittest import TestCase

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

from pa.data import load_nab, msl_labels
from pa.metrics import adjust, episodes, score
from pa.nab import IF, RAND, Z, calibrated, scores_for_test


def read(name, index=0):
    path = Path(__file__).resolve().parents[1] / "results" / f"{name}.csv"
    return pd.read_csv(path, index_col=index)


class ResultsTest(TestCase):
    def test_msl(self):
        self.assertEqual(len(msl_labels()), 73729)
        msl = read("msl")
        self.assertEqual(len(msl), 5)
        assert_allclose(msl[["max PA", "F1", "PA"]].mean(), [0.9097, 0.0172, 0.8933], atol=5e-5)

    def test_late_alarms(self):
        series = load_nab()["Интервал"]
        scores = scores_for_test(series.values, series.train_end, series.test_start)
        pred = calibrated(scores)[IF]
        y = series.labels[series.test_start :]
        data = read("interval", None)
        np.testing.assert_array_equal(data.alarm, pred)
        np.testing.assert_array_equal(data.label, y)
        self.assertEqual(pred.sum(), 26)
        self.assertEqual((pred & y).sum(), 2)
        offsets = np.flatnonzero(pred & y) - episodes(y)[0]
        np.testing.assert_array_equal(offsets, [223, 224])
        row = read("nab_individual", [0, 1]).loc[("Интервал", IF)]
        assert_allclose([score(y, pred), score(y, adjust(y, pred))], row[["F1", "PA"]], atol=1e-8)

    def test_averages(self):
        keys = ["100", "0", "10"]
        by_series = read("nab_runs").groupby(["Ряд", "Метод"])[keys].mean()
        scores = by_series.groupby("Метод").mean()
        averages = read("nab_averages")
        assert_allclose(scores.loc[averages.index], averages[["F1", "PA", "K=10"]], atol=1e-8)
        curve = read("nab_k")
        assert_allclose(curve.loc[0], averages.loc[curve.columns, "PA"])
        assert_allclose(curve.loc[100], averages.loc[curve.columns, "F1"])
        self.assertTrue((np.diff(curve, axis=0) <= 0).all())
        shifts = read("nab_control_runs").groupby("Метод")[keys].mean()
        assert_allclose(
            shifts, read("nab_control", [0, 1]).loc["Сдвиг"].loc[shifts.index, keys], atol=1e-8
        )

    def test_quotas(self):
        split = read("nab_split").set_index("Ряд")
        self.assertEqual(split.Тест.sum(), 59109)
        self.assertEqual(split.Окна.sum(), 18)
        runs = read("matched_runs")
        self.assertEqual(len(runs), 8400)
        groups = runs.groupby(["Ряд", "Квота", "Метод"])
        self.assertTrue(groups.seed.nunique().eq(100).all())
        expected = np.floor(runs.Ряд.map(split.Тест) * runs.Квота / 100 + 0.5)
        np.testing.assert_array_equal(runs.Число, expected)
        counts = runs.groupby(["Ряд", "Квота"]).Число.first().unstack()
        self.assertEqual(counts.sum().tolist(), [296, 591, 1182, 2365])
        cols = ["F1", "PA", "K=10"]
        avg = groups[cols].mean().groupby(["Квота", "Метод"]).mean()
        assert_allclose(avg, read("matched", [0, 1]).loc[avg.index, cols], atol=1e-8)
        self.assertTrue(avg.PA.unstack().idxmax(axis=1).eq(Z).all())
        self.assertEqual(read("nab_averages").PA.idxmax(), RAND)

    def test_optimum(self):
        optimum = read("optimum", None)
        self.assertEqual(
            optimum.pivot(index="gamma", columns="L", values="p_star").count().sum(), 25
        )
        self.assertTrue((optimum.intervals_checked > 0).all())
        self.assertTrue((optimum.best_PA >= optimum.PA_1pct).all())
        subset = optimum[optimum.gamma == 0.1].set_index("L")
        mc = read("optimum_mc", None)
        self.assertTrue((abs(mc.theory - mc.empirical) < 5 * mc.SE).all())
        star = mc[mc.point == "star"].set_index("L")
        assert_allclose(star.p, subset.p_star)
        assert_allclose(star.theory, subset.best_PA)
        self.assertAlmostEqual(star.loc[500, "p"], 0.0084505)
        transfer = read("optimum_transfer")
        self.assertEqual((transfer.gain > 0).sum(), 4)
        assert_allclose(transfer.PA_test - transfer.PA_1pct, transfer.gain, atol=1e-9)
        self.assertLess(abs(transfer.PA_test.mean() - transfer.PA_mc.mean()), 0.003)
        self.assertLess(abs(transfer.PA_1pct.mean() - transfer.PA_1pct_mc.mean()), 0.003)
