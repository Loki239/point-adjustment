"""Локальные метки MSL и семь рядов NAB из realKnownCause."""

import ast
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from .metrics import episodes

DATA = Path(__file__).resolve().parents[1] / "data"


class Series(NamedTuple):
    values: pd.Series
    labels: np.ndarray
    train_end: int
    test_start: int


NAMES = {
    "ambient_temperature_system_failure": "Офис",
    "cpu_utilization_asg_misconfiguration": "CPU",
    "ec2_request_latency_system_failure": "EC2",
    "machine_temperature_system_failure": "Станок",
    "nyc_taxi": "Такси",
    "rogue_agent_key_hold": "Удержание",
    "rogue_agent_key_updown": "Интервал",
}


def msl_labels():
    meta = pd.read_csv(DATA / "nasa.csv")
    channels = meta[meta.spacecraft == "MSL"].sort_values("chan_id")
    masks = []
    for r in channels.itertuples():
        mask = np.zeros(r.num_values, dtype=bool)
        for a, b in ast.literal_eval(r.anomaly_sequences):
            assert 0 <= a <= b < len(mask)
            mask[a : b + 1] = True  # правая граница в Telemanom включена
        masks.append(mask)
    msl_y = np.concatenate(masks)
    starts, _ = episodes(msl_y)
    assert len(msl_y) == 73729 and len(channels) == 27
    assert len(starts) == sum(len(episodes(y)[0]) for y in masks)
    return msl_y


def load_series(stem, windows):
    key = f"realKnownCause/{stem}.csv"
    df = pd.read_csv(DATA / f"{stem}.csv", parse_dates=["timestamp"])
    # Одинаковые метки времени объединяем, затем упорядочиваем все измерения.
    x = df.groupby("timestamp", sort=True).value.mean()
    assert x.index.is_monotonic_increasing and np.isfinite(x).all()
    y = np.zeros(len(x), dtype=bool)
    for left, right in windows[key]:
        y |= (x.index >= pd.Timestamp(left)) & (x.index <= pd.Timestamp(right))
    train, test = int(0.10 * len(x)), int(0.15 * len(x))
    return Series(x, y, train, test)


def load_nab():
    windows = json.loads((DATA / "combined_windows.json").read_text())
    return {name: load_series(stem, windows) for stem, name in NAMES.items()}


def split_summary(series):
    info = []
    for name, (x, y, train, test) in series.items():
        a, b = episodes(y[test:])
        info.append(
            [
                name,
                train,
                test - train,
                len(x) - test,
                y[:test].sum(),
                y[test:].sum(),
                len(a),
                (b - a).min(),
                (b - a).max(),
            ]
        )
    info = pd.DataFrame(
        info,
        columns=[
            "Ряд",
            "Обучение",
            "Калибровка",
            "Тест",
            "Метки до теста",
            "Метки в тесте",
            "Окна",
            "Мин. L",
            "Макс. L",
        ],
    )
    return info
