"""Порог по калибровке, сдвиг тревог, сужение разметки и одинаковые квоты."""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .baselines import REPEATS
from .data import split_summary
from .metrics import area_k, episodes, f1_curve

RAND, Z, IF = "Случайный", "Z-score", "Isolation Forest"
GRID = np.arange(101)
MEASURES = ["F1", "PA", "K=10", "AUC_K"]
BUDGETS = (0.5, 1.0, 2.0, 4.0)


def scores_for_test(x, train, test):
    """Обучаем один раз, сохраняем оценки для калибровки и теста."""
    z = ((x - x.iloc[:train].mean()) / max(x.iloc[:train].std(), 1e-12)).abs()
    roll = x.rolling(12, min_periods=1)
    features = np.column_stack([x, x.diff().abs().fillna(0), roll.mean(), roll.std(ddof=0)])
    model = IsolationForest(n_estimators=100, random_state=42, n_jobs=1).fit(features[:train])
    outputs = {Z: z.to_numpy(), IF: -model.score_samples(features)}
    return {m: (v[train:test], v[test:]) for m, v in outputs.items()}


def calibrated(scores):
    return {method: values > np.quantile(cal, 0.99) for method, (cal, values) in scores.items()}


def assess(y, p):
    a, b = episodes(y)
    detected = np.mean([p[i:j].any() for i, j in zip(a, b)])
    return np.r_[f1_curve(y, p, GRID), p.mean(), detected, 1000 * p[~y].mean()]


def select_metrics(df):
    return df[[100, 0, 10, 50, "Частота", "Доля окон", "FP на 1000"]].rename(
        columns={100: "F1", 0: "PA", 10: "K=10", 50: "K=50"}
    )


def average_by_series(df, keys, cols):
    per_series = df.groupby(["Ряд", *keys])[cols].mean()
    return per_series.groupby(keys).mean()


def centered_mask(y, part):
    z = np.zeros_like(y)
    for a, b in zip(*episodes(y)):
        width = max(1, int(np.floor((b - a) * part + 0.5)))
        i = a + (b - a - width) // 2
        z[i : i + width] = True
    return z


def initial_alarms(i, predictions, n):
    for method, p in predictions.items():
        yield method, 0, p
    for seed in range(REPEATS):
        p = np.random.default_rng([seed, i, 589]).random(n) > 0.99
        yield RAND, seed, p


def top_order(s, seed, i):
    # Случайный порядок при равенстве оценок не зависит от истинных меток.
    ties = np.random.default_rng([i, seed, 320]).random(len(s))
    return np.lexsort((ties, -s))


def thresholds(series, alarms):
    records = []
    for i, (name, (_, y, _, test)) in enumerate(series.items()):
        truth = y[test:]
        for method, seed, p in initial_alarms(i, alarms[name], len(truth)):
            records.append([name, method, seed, *assess(truth, p)])
    metrics = [*GRID, "Частота", "Доля окон", "FP на 1000"]
    raw = pd.DataFrame(records, columns=["Ряд", "Метод", "seed", *metrics])
    by_series = raw.groupby(["Ряд", "Метод"])[metrics].mean()
    macro = by_series.groupby("Метод").mean().loc[[RAND, Z, IF]]
    # У одного ряда «Станок» 567 размеченных точек в первых 15%.
    clean = by_series.drop("Станок", level="Ряд").groupby("Метод").mean().loc[[RAND, Z, IF]]
    # При исключении каждого ряда находим лидера по каждой метрике.
    leaders = pd.DataFrame(
        {
            name: by_series.drop(name, level="Ряд").groupby("Метод").mean()[[100, 0, 10]].idxmax()
            for name in series
        }
    ).T
    x, y, _, t = series["Интервал"]
    example_frame = pd.DataFrame(
        {
            "timestamp": x.index[t:],
            "value": x.iloc[t:].to_numpy(),
            "label": y[t:].astype(int),
            "alarm": alarms["Интервал"][IF].astype(int),
        }
    )

    return {
        "nab_split": split_summary(series),
        "nab_averages": select_metrics(macro),
        "nab_individual": select_metrics(by_series),
        "nab_k": macro[GRID].T,
        "nab_clean": select_metrics(clean),
        "nab_leave_one_out": leaders,
        "nab_runs": raw,
        "interval": example_frame,
    }


def window_widths(series, alarms):
    narrow_rows = []
    for i, (name, (_, y, _, t)) in enumerate(series.items()):
        truth = y[t:]
        for percent in [100, 75, 50, 25, 10]:
            z = centered_mask(truth, percent / 100)
            assert len(episodes(z)[0]) == len(episodes(truth)[0])
            if percent == 100:
                np.testing.assert_array_equal(z, truth)
            for method, seed, p in initial_alarms(i, alarms[name], len(z)):
                narrow_rows.append(
                    [
                        name,
                        percent,
                        method,
                        seed,
                        z.sum(),
                        *f1_curve(z, p, [100, 0, 10]),
                        area_k(z, p),
                    ]
                )
    width_runs = pd.DataFrame(
        narrow_rows, columns=["Ряд", "Ширина", "Метод", "seed", "Положительные", *MEASURES]
    )
    widths = average_by_series(width_runs, ["Ширина", "Метод"], MEASURES)
    return {"window_width": widths, "window_width_runs": width_runs}


def quotas(series, scores):
    """Отбираем лучшие k оценок за весь тест. При увеличении квоты порядок сохраняется."""
    rank_rows = []
    for i, (name, (x, y, train_end, t)) in enumerate(series.items()):
        n = len(x) - t
        values = scores[name]
        truth = y[t:]
        a, b = episodes(truth)
        for seed in range(REPEATS):
            orders = {m: top_order(v[1], seed, i) for m, v in values.items()}
            orders[RAND] = np.random.default_rng([i, seed, 712]).permutation(n)
            for percent in BUDGETS:
                k = max(1, int(np.floor(n * percent / 100 + 0.5)))
                for method, order in orders.items():
                    p = np.zeros(n, dtype=bool)
                    p[order[:k]] = True
                    assert p.sum() == k
                    recall = np.mean([p[left:right].any() for left, right in zip(a, b)])
                    rank_rows.append(
                        [
                            name,
                            percent,
                            method,
                            seed,
                            k,
                            *f1_curve(truth, p, [100, 0, 10]),
                            area_k(truth, p),
                            recall,
                            1000 * p[~truth].mean(),
                        ]
                    )
    addcols = [*MEASURES, "Доля окон", "FP на 1000"]
    matched_runs = pd.DataFrame(
        rank_rows, columns=["Ряд", "Квота", "Метод", "seed", "Число", *addcols]
    )
    matched = average_by_series(matched_runs, ["Квота", "Метод"], addcols)
    assert matched_runs.groupby(["Ряд", "Квота"]).Число.nunique().max() == 1
    # Стандартная ошибка контраста учитывает только случайность генератора и разрешения совпадений
    draws = matched_runs.groupby(["Квота", "seed", "Метод"]).PA.mean().unstack()
    gap = (draws[Z] - draws[RAND]).groupby(level="Квота").agg(["mean", "std", "count"])
    gap["MCSE"] = gap["std"] / np.sqrt(gap["count"])
    return {"matched": matched, "matched_runs": matched_runs, "matched_gap": gap}


def time_controls(series, alarms, averages, individual):
    # Циклический сдвиг сохраняет число тревог и расположение серий по кругу.
    shifts = []
    for i, (name, (_, y, _, test)) in enumerate(series.items()):
        truth = y[test:]
        for method, p in alarms[name].items():
            r = np.random.default_rng([i, 813])
            for seed in range(REPEATS):
                shifted = np.roll(p, r.integers(1, len(p)))
                assert shifted.sum() == p.sum()
                shifts.append([name, method, seed, *f1_curve(truth, shifted, [100, 0, 10])])
    shifts = pd.DataFrame(shifts, columns=["Ряд", "Метод", "seed", 100, 0, 10])
    shifted_means = shifts.groupby("Метод")[[100, 0, 10]].mean()
    cols = ["F1", "PA", "K=10"]
    original = averages.loc[[Z, IF], cols]
    comparison = pd.concat(
        {"Исходные": original.loc[[IF, Z]].set_axis([100, 0, 10], axis=1), "Сдвиг": shifted_means}
    )
    # Сопоставление без изменения исходных порогов у Z-score и Isolation Forest
    permuted_rows = []
    for i, (name, (_, y, _, t)) in enumerate(series.items()):
        truth = y[t:]
        for method, p in alarms[name].items():
            for seed in range(REPEATS):
                rng = np.random.default_rng([i, seed, 6827])
                perm = rng.permutation(p)
                assert perm.sum() == p.sum()
                permuted_rows.append([name, method, seed, *f1_curve(truth, perm, [100, 0, 10])])
    shuffled = pd.DataFrame(permuted_rows, columns=["Ряд", "Метод", "seed", "F1", "PA", "K=10"])
    shifted_avg = shifted_means.rename(columns={100: "F1", 0: "PA", 10: "K=10"})
    shuffle_avg = average_by_series(shuffled, ["Метод"], ["F1", "PA", "K=10"])
    summary_null = pd.concat(
        {"Исходный": original, "Сдвиг": shifted_avg, "Перестановка": shuffle_avg}
    )
    baseline_if = individual.xs(IF, level="Метод").PA
    permuted_if = shuffled.loc[shuffled.Метод == IF].groupby("Ряд").PA.mean()
    decomposition = pd.DataFrame({"Исходный": baseline_if, "Перестановка": permuted_if})
    decomposition["Разность"] = decomposition["Перестановка"] - decomposition["Исходный"]
    np.testing.assert_allclose(
        decomposition["Разность"].mean(), shuffle_avg.loc[IF, "PA"] - original.loc[IF, "PA"]
    )

    return {
        "nab_control": comparison,
        "nab_control_runs": shifts,
        "alarm_controls": summary_null,
        "shuffle_runs": shuffled,
        "shuffle_if_by_series": decomposition,
    }


def evaluate(series):
    scores = {name: scores_for_test(x, train, test) for name, (x, _, train, test) in series.items()}
    alarms = {name: calibrated(values) for name, values in scores.items()}
    results = thresholds(series, alarms)
    results.update(
        time_controls(series, alarms, results["nab_averages"], results["nab_individual"])
    )
    results.update(window_widths(series, alarms))
    results.update(quotas(series, scores))
    return results
