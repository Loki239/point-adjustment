"""Выбор общей вероятности на шести рядах и проверка на седьмом."""

from functools import lru_cache
from itertools import product

import numpy as np
import pandas as pd

from .metrics import episodes
from .nab import IF, Z
from .optimum import P_GRID, bin_mass, find_peak, hit_prob, mean_ratio


def profile(series):
    truth = series.labels[series.test_start :]
    left, right = episodes(truth)
    lengths = right - left
    # В каждом тестовом ряду максимум пять окон, отсюда не более 32 подмножеств.
    subsets = np.array(list(product([0, 1], repeat=len(lengths))), dtype=bool)
    return len(truth), lengths, subsets, subsets @ lengths


def nab_pa(profile, p):
    """По всем наборам задетых окон, в том числе разной длины."""
    n, lengths, subsets, tp = profile
    q = np.array([hit_prob(p, int(x)) for x in lengths])
    probabilities = np.prod(np.where(subsets, q, 1 - q), axis=1)
    fp, fp_mass = bin_mass(n - lengths.sum(), p)
    return mean_ratio(lengths.sum(), tp, probabilities, fp, fp_mass)


def nab_raw(profile, p):
    # При S тревогах ожидаем S*A/n попаданий, знаменатель A+S фиксирован.
    n, lengths, *_ = profile
    A = lengths.sum()
    s, weights = bin_mass(n, p)
    return float(weights @ (2 * s * A / n / (A + s)))


def mc_heldout(profile, p, series_id, stream=0):
    n, lengths, *_ = profile
    rng = np.random.default_rng([9824, series_id, stream])
    positive = rng.binomial(lengths, p, size=(50_000, len(lengths)))
    fp = rng.binomial(n - lengths.sum(), p, size=len(positive))
    raw = positive.sum(axis=1)
    corrected = (positive > 0) @ lengths
    return np.mean(2 * raw / (lengths.sum() + raw + fp)), np.mean(
        2 * corrected / (lengths.sum() + corrected + fp)
    )


def evaluate(series, averages):
    profiles = {name: profile(s) for name, s in series.items()}

    @lru_cache(maxsize=6000)
    def expected(name, p):
        return nab_pa(profiles[name], p)

    transfers = []
    for i, (name, heldout) in enumerate(profiles.items()):
        training_names = tuple(other for other in profiles if other != name)

        def objective(p, names=training_names):
            return np.mean([expected(other, p) for other in names])

        p_hat, train_pa = find_peak(objective, P_GRID)
        raw_sim, pa_sim = mc_heldout(heldout, p_hat, i)
        _, fixed_sim = mc_heldout(heldout, 0.01, i, 1)
        transfers.append(
            [
                name,
                p_hat,
                train_pa,
                nab_raw(heldout, 0.01),
                expected(name, 0.01),
                nab_raw(heldout, p_hat),
                expected(name, p_hat),
                raw_sim,
                pa_sim,
                fixed_sim,
            ]
        )
    transfer = pd.DataFrame(
        transfers,
        columns=[
            "Ряд",
            "p_train6",
            "PA_train6",
            "raw_1pct",
            "PA_1pct",
            "raw_test",
            "PA_test",
            "raw_mc",
            "PA_mc",
            "PA_1pct_mc",
        ],
    ).set_index("Ряд")
    transfer["gain"] = transfer.PA_test - transfer.PA_1pct
    compare_p = pd.DataFrame(
        [
            ["Случайный, 1%", 0.01, transfer.raw_1pct.mean(), transfer.PA_1pct.mean()],
            [
                "Случайный, по шести",
                transfer.p_train6.mean(),
                transfer.raw_test.mean(),
                transfer.PA_test.mean(),
            ],
            *[[m, *averages.loc[m, ["Частота", "F1", "PA"]].tolist()] for m in [Z, IF]],
        ],
        columns=["Метод", "alarm_rate", "F1", "PA"],
    ).set_index("Метод")
    return {"optimum_transfer": transfer, "optimum_compare": compare_p}
