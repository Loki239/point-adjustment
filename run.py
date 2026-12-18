"""Полный пересчёт таблиц. Исходные данные входят в репозиторий."""

from pathlib import Path

from pa import baselines, nab, optimum, transfer
from pa.data import load_nab

RESULTS = Path(__file__).resolve().parent / "results"


def run():
    tables = baselines.synthetic()
    tables.update(baselines.msl())
    series = load_nab()
    tables.update(nab.evaluate(series))
    tables.update(optimum.optimize())
    tables.update(transfer.evaluate(series, tables["nab_averages"]))
    return tables


def save(tables, directory=RESULTS):
    directory.mkdir(exist_ok=True, parents=True)
    for name, frame in tables.items():
        if name == "interval":
            frame.to_csv(directory / "interval.csv", index=False)
            continue
        precision = 8
        if name.startswith("optimum"):
            precision = 11
        elif name in {
            "expectation",
            "matched",
            "matched_runs",
            "msl_rates",
            "shuffle_if_by_series",
            "window_width",
            "window_width_runs",
        }:
            precision = 9
        index = not name.startswith("optimum") or frame.index.name is not None
        frame.to_csv(directory / f"{name}.csv", index=index, float_format=f"%.{precision}f")


if __name__ == "__main__":
    results = run()
    save(results)
    print("NAB, пороги по калибровке")
    print(results["nab_averages"].round(4).to_string())
    print("\nКвота 1%")
    print(results["matched"].loc[1.0].round(4).to_string())
