"""Данные таблиц отчёта. Основные показатели округляются только на выводе."""

import json
from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parent


def read(n, idx=0):
    return pd.read_csv(root.parent / "results" / (n + ".csv"), index_col=idx)


def number(x, k=3):
    return f"{x:.{k}f}".replace(".", ",")


def percent(x, k=2):
    return number(100 * x, k) + "%"


def integer(x):
    return f"{int(x):,}".replace(",", "\u202f")


RANDOM, ZSCORE, FOREST = names = ["Случайный", "Z-score", "Isolation Forest"]


def build():
    synthetic = read("synthetic")
    expectation = read("expectation")
    msl = read("msl")
    rates = read("msl_rates")
    split = read("nab_split")
    averages = read("nab_averages")
    curve = read("nab_k")
    matched = read("matched", [0, 1])
    runs = read("matched_runs")
    calls = runs.groupby(["Квота", "Ряд"]).Число.first().groupby("Квота").sum()
    width = read("window_width", [0, 1])
    positives = (
        read("window_width_runs")
        .groupby(["Ширина", "Ряд"])
        .Положительные.first()
        .groupby("Ширина")
        .sum()
    )
    control = read("alarm_controls", [0, 1])
    changes = read("shuffle_if_by_series")
    per_series = read("nab_individual", [0, 1])
    clean = read("nab_clean")
    tables = {}
    tables["synth"] = [
        [
            integer(v.L),
            integer(v.Эпизоды),
            percent(v["P(попадание)"]),
            number(v.F1, 4),
            number(v.PA, 4),
            number(expectation.loc[j, "Точное среднее"], 4),
            number(expectation.loc[j, "SE"], 4),
        ]
        for j, v in synthetic.iterrows()
    ]
    tables["msl"] = [
        [
            integer(v.seed),
            number(v["max F1"], 5),
            percent(rates.loc[j, "F1"], 3),
            number(v["max PA"], 4),
            percent(rates.loc[j, "PA"], 3),
            number(v.PA, 4),
        ]
        for j, v in msl.iterrows()
    ]
    tables["split"] = [
        [
            v.Ряд,
            *[integer(v[n]) for n in ["Обучение", "Калибровка", "Тест", "Метки в тесте", "Окна"]],
            integer(v["Мин. L"])
            + ("–" + integer(v["Макс. L"]) if v["Макс. L"] != v["Мин. L"] else ""),
        ]
        for j, v in split.iterrows()
    ]
    tables["split"].append(
        [
            "Всего",
            *[
                integer(split[n].sum())
                for n in ["Обучение", "Калибровка", "Тест", "Метки в тесте", "Окна"]
            ],
            integer(split["Мин. L"].min()) + "–" + integer(split["Макс. L"].max()),
        ]
    )
    tables["base"] = [
        [
            n,
            percent(v.Частота),
            number(v["FP на 1000"], 2),
            percent(v["Доля окон"], 1),
            number(v.F1, 4),
            number(v.PA, 4),
            number(v["K=10"], 4),
        ]
        for n, v in averages.iterrows()
    ]
    tables["k"] = [
        [
            n,
            *[number(curve.loc[x, n], 4) for x in [0, 1, 2, 10, 50, 100]],
            number(width.loc[(100, n), "AUC_K"], 4),
        ]
        for n in names
    ]
    tables["q"] = [
        [
            number(x, 1) + "%",
            integer(calls.loc[x]),
            *[number(matched.loc[(x, n), c], 4) for c in ["F1", "PA"] for n in names],
        ]
        for x in calls.index
    ]
    tables["q1"] = [
        [
            n,
            *[number(matched.loc[(1, n), c], 4) for c in ["F1", "PA", "K=10", "AUC_K"]],
            percent(matched.loc[(1, n), "Доля окон"], 1),
            number(matched.loc[(1, n), "FP на 1000"], 2),
        ]
        for n in names
    ]
    tables["ctrl"] = [
        [n, y, *[number(control.loc[(y, n), c], 4) for c in ["F1", "PA", "K=10"]]]
        for n in [ZSCORE, FOREST]
        for y in ["Исходный", "Сдвиг", "Перестановка"]
    ]
    tables["dif"] = [
        [
            n,
            number(v.Исходный, 4),
            number(v.Перестановка, 4),
            ("+" if v.Разность >= 0 else "−") + number(abs(v.Разность), 4),
        ]
        for n, v in changes.iterrows()
    ]
    tables["width"] = [
        [
            integer(x) + "%",
            integer(positives.loc[x]),
            *[number(width.loc[(x, n), "PA"], 4) for n in names],
            number(width.loc[(x, RANDOM), "F1"], 4),
        ]
        for x in positives.index[::-1]
    ]
    tables["rows"] = [
        [n, *[number(per_series.loc[(n, model), c], 3) for c in ["F1", "PA"] for model in names]]
        for n in split.Ряд
    ]
    tables["rows"].append(
        ["Среднее", *[number(averages.loc[model, c], 3) for c in ["F1", "PA"] for model in names]]
    )
    tables["leave"] = [
        [n, *[number(row.loc[n, c], 4) for c in ["F1", "PA", "K=10"] for row in [averages, clean]]]
        for n in names
    ]
    opt = read("optimum", None)
    mc = read("optimum_mc", None)
    t = opt[opt.gamma == 0.1].merge(mc[mc.point == "star"], on="L")
    tables["optmc"] = [
        [
            str(r.L),
            number(r.PA_1pct, 4),
            percent(r.p_star, 3),
            number(r.best_PA, 4),
            number(r.empirical, 4),
            number(r.SE, 5),
        ]
        for r in t.itertuples()
    ]
    transfer = read("optimum_transfer")
    transfer.loc["Среднее"] = transfer.mean()
    tables["transfer"] = [
        [
            j,
            percent(r.p_train6),
            number(r.PA_1pct, 4),
            number(r.PA_test, 4),
            ("+" if r.gain > 0 else "−") + number(abs(r.gain), 4),
        ]
        for j, r in transfer.iterrows()
    ]
    tables["comp_opt"] = [
        [j, percent(r.alarm_rate), number(r.F1, 4), number(r.PA, 4)]
        for j, r in read("optimum_compare").iterrows()
    ]
    (root / "tables.json").write_text(json.dumps(tables, ensure_ascii=False, indent=1))
