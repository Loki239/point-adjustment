"""Сборка отчёта из таблиц, сохранённых командой python run.py."""

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")


def build():
    import optimum
    import plots
    import tables
    import typst

    folder = Path(__file__).resolve().parent
    tables.build()
    plots.build()
    optimum.build()
    typst.compile(str(folder / "report.typ"), output=str(folder.parent / "docs" / "report.pdf"))


if __name__ == "__main__":
    build()
