"""Случайные тревоги на синтетической разметке и на каналах марсохода."""

import numpy as np
import pandas as pd
from scipy.stats import binom

from .data import msl_labels
from .metrics import adjust, f1_curve, score, threshold_scan

LENGTHS = (10, 50, 100, 200, 500)
REPEATS = 100


def simulate(length, prob=0.01):
    y = np.arange(20_000) % (10 * length) >= 9 * length
    assert y.sum() == 2_000
    samples = []
    for seed in range(REPEATS):
        p = np.random.default_rng(seed).random(len(y)) > 1 - prob
        samples.append(f1_curve(y, p, [100, 0, 10]))
    return np.array(samples)


def exact_pa(length, p=0.01):
    """Математическое ожидание F1 после PA для непересекающихся равных эпизодов."""
    m, n0 = 2000 // length, 18_000
    assert m * length == 2000
    q = 1 - (1 - p) ** length
    d = np.arange(m + 1)
    f = np.arange(n0 + 1)
    # D и F зависят от непересекающихся наборов независимых испытаний.
    mass_d, mass_f = binom.pmf(d, m, q), binom.pmf(f, n0, p)
    assert np.isclose(mass_d.sum(), 1) and np.isclose(mass_f.sum(), 1)
    tp = d[:, None] * length
    values = 2 * tp / (2000 + tp + f[None, :])
    return np.sum(mass_d * (values @ mass_f))


def synthetic():
    sims = {length: simulate(length) for length in LENGTHS}
    synth = pd.DataFrame(
        [
            [
                L,
                2000 // L,
                1 - 0.99**L,
                v[:, 0].mean(),
                v[:, 1].mean(),
                v[:, 1].std(ddof=1),
                v[:, 2].mean(),
            ]
            for L, v in sims.items()
        ],
        columns=["L", "Эпизоды", "P(попадание)", "F1", "PA", "SD(PA)", "K=10"],
    )
    theory = synth[["L", "PA", "SD(PA)"]].copy()
    theory["Точное среднее"] = [exact_pa(L) for L in LENGTHS]
    theory["Разница"] = theory.PA - theory["Точное среднее"]
    theory["SE"] = theory["SD(PA)"] / np.sqrt(REPEATS)
    return {"synthetic": synth, "expectation": theory}


def msl():
    """Пороги, подобранные по тестовым меткам, и фиксированный порог 0,99."""
    y = msl_labels()
    trials, rates = [], []
    for seed in range(5):
        scores = np.random.default_rng(seed).random(len(y))
        raw, pa = threshold_scan(y, scores)
        fixed = scores > 0.99
        fixed_raw = score(y, fixed)
        fixed_pa = score(y, adjust(y, fixed))
        if fixed.any():
            np.testing.assert_allclose(
                [fixed_raw, fixed_pa], [raw[fixed.sum() - 1], pa[fixed.sum() - 1]]
            )
        raw_rate = (raw.argmax() + 1) / len(y)
        pa_rate = (pa.argmax() + 1) / len(y)
        trials.append(
            [seed, raw.max(), pa.max(), fixed_raw, fixed_pa, f1_curve(y, fixed, [10])[0], pa_rate]
        )
        rates.append([seed, raw_rate, pa_rate])
    runs = pd.DataFrame(
        trials, columns=["seed", "max F1", "max PA", "F1", "PA", "K=10", "Доля тревог при max PA"]
    )
    return {"msl": runs, "msl_rates": pd.DataFrame(rates, columns=["seed", "F1", "PA"])}
