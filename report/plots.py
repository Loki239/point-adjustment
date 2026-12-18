"""Иллюстрации для отчёта. Все графики строятся по сохранённым CSV."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

root = Path(__file__).resolve().parent


def read(n, idx=0):
    return pd.read_csv(root.parent / "results" / (n + ".csv"), index_col=idx)


def fmt(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


ink = "#132F48"
green = "#00776D"
red = "#BC4D22"
blue = "#3065AD"
grey = "#526579"
light = "#D6E0E2"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.bottom": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "text.color": ink,
        "xtick.color": grey,
        "ytick.color": grey,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "svg.hashsalt": "pa-2026",
        "svg.fonttype": "path",
        "axes.labelpad": 7,
    }
)
names = ["Случайный", "Z-score", "Isolation Forest"]
colors = [red, green, blue]
marks = ["o", "s", "^"]


def save(f, n):
    f.savefig(root / (n + ".svg"), bbox_inches="tight", pad_inches=0.05, metadata={"Date": None})
    if n == "front":
        f.savefig(
            root.parent / "docs" / "comparison.png", dpi=180, bbox_inches="tight", pad_inches=0.05
        )
    plt.close(f)


def prep(ax, axis="y"):
    ax.grid(axis=axis, lw=0.7, color=light)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}".replace(".", ",")))
    ax.tick_params(pad=5)


def legend(f, top=1.16):
    f.legend(
        [Line2D([0], [0], marker=m, color=c, lw=2, ms=6) for m, c in zip(marks, colors)],
        names,
        loc="upper center",
        bbox_to_anchor=(0.5, top),
        ncol=3,
        handlelength=1.8,
        columnspacing=2,
        fontsize=10,
    )


def build():
    base = read("nab_averages").loc[names]
    quotas = read("matched", [0, 1])
    # На обложке оба сравнения имеют одну и ту же шкалу.
    f, ax = plt.subplots(figsize=(8, 2.4))
    for j, (lab, row) in enumerate(
        zip(["Исходная калибровка", "Равная квота в 1%"], [base, quotas.loc[1].loc[names]])
    ):
        for i, (val, c, name) in enumerate(zip(row.PA, colors, names)):
            h = j * 4 + i
            ax.barh(h, val, color=c, height=0.56)
            ax.text(val + 0.017, h, fmt(val), va="center", color=c, weight="bold", size=11)
            ax.text(-0.02, h, name, va="center", ha="right", size=10.4)
        ax.text(-0.29, j * 4 - 0.92, lab, ha="left", size=11, weight="bold")
    ax.set_xlim(-0.29, 1.04)
    ax.set_ylim(6.6, -1.47)
    ax.set_axis_off()
    save(f, "front")
    # Двенадцать точек и два исходных сигнала.
    f, ax = plt.subplots(figsize=(8, 1.63))
    for j, lab in enumerate(["Истинные метки", "Тревоги", "После PA", "При K = 10"]):
        ax.text(-0.75, j, lab, ha="right", va="center", size=10.7)
        for i in range(12):
            pos = i in range(1, 11)
            hit = [pos, i in (0, 5), pos or i == 0, i in (0, 5)][j]
            c = (
                (red if i == 0 else (green if j != 2 or i == 5 else "#9CCFC6"))
                if hit
                else "#E9EFF2"
            )
            ax.add_patch(Rectangle((i - 0.445, j - 0.385), 0.89, 0.77, color=c, lw=0))
            ax.text(
                i,
                j,
                str(int(hit)),
                ha="center",
                va="center",
                color=("white" if c in [red, green] else grey if not hit else ink),
                size=10,
            )
    for i in range(12):
        ax.text(i, -0.93, str(i + 1), ha="center", va="center", size=9.6, color=grey)
    ax.set_xlim(-4.2, 11.5)
    ax.set_ylim(3.55, -1.28)
    ax.axis("off")
    save(f, "toy")
    # Расчётный график и вертикальные отрезки в одну стандартную ошибку.
    s = read("synthetic")
    t = read("expectation")
    f, ax = plt.subplots(figsize=(8, 2.64))
    prep(ax)
    xs = np.arange(len(t))
    ax.set_xticks(xs, t.L)
    ax.set_ylim(-0.03, 1.05)
    ax.set_yticks(np.arange(6) / 5)
    ax.set_ylabel("F1")
    ax.set_xlabel("Длина эпизода, точек")
    ax.plot(xs, t["Точное среднее"], color=green, lw=2.3, label="PA по формуле")
    ax.errorbar(
        xs,
        t.PA,
        yerr=t.SE,
        fmt="o",
        ms=6,
        mec="white",
        mew=0.7,
        color=red,
        capsize=4,
        label="PA в симуляции ± SE",
    )
    ax.plot(xs, s.F1, lw=1.8, color=blue, marker="^", ms=6, label="F1 по точкам")
    h, l = ax.get_legend_handles_labels()
    ax.legend(
        [h[j] for j in [0, 2, 1]],
        [l[j] for j in [0, 2, 1]],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
    )
    save(f, "synth")
    e = read("interval", None)
    yy = e.label.to_numpy()
    pp = e.alarm.to_numpy()
    xx = np.arange(len(e))
    a, b = (
        np.where(np.diff(yy, prepend=0, append=0) == 1)[0],
        np.where(np.diff(yy, prepend=0, append=0) == -1)[0],
    )
    f, ax = plt.subplots(figsize=(8, 2.65))
    prep(ax)
    ax.plot(xx, e.value, color=ink, lw=0.68)
    for j, (u, v) in enumerate(zip(a, b)):
        ax.axvspan(
            u - 0.5, v - 0.5, color="#D0EDE7", zorder=-1, label="Окно NAB" if not j else None
        )
    for i, c, label, mark in [(1, green, "Внутри окна", "o"), (0, red, "Вне окна", "^")]:
        mask = (pp == 1) & (yy == i)
        ax.scatter(
            xx[mask],
            e.value[mask],
            s=56 if i else 35,
            marker=mark,
            color=c,
            edgecolor="white",
            lw=0.6,
            zorder=4,
            label=label,
        )
    ax.set_xlim(0, len(e))
    ax.set_xlabel("Номер точки тестового отрезка, начиная с нуля")
    ax.set_ylabel("Значение ряда")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    save(f, "interval")
    curves = read("nab_k")
    f, axes = plt.subplots(1, 2, figsize=(8, 2.48), gridspec_kw={"wspace": 0.23})
    for ax, lim in zip(axes, [10, 100]):
        prep(ax)
        for j, (method, c, m) in enumerate(zip(names, colors, marks)):
            z = curves[method][: lim + 1]
            ax.plot(
                z.index,
                z,
                marker=m,
                ms=4.4 if lim == 10 else 3.8,
                markevery=max(1, lim // 10),
                color=c,
                lw=2,
                label=method,
            )
        ax.set_xticks(np.arange(6) * lim / 5)
        ax.set_xlim(-lim * 0.018, lim * 1.018)
        ax.set_ylim(-0.015, 0.923)
        ax.set_xlabel("Порог зачёта K, %")
    axes[0].set_ylabel("Средний F1")
    legend(f, 1.1)
    save(f, "k")
    f, axes = plt.subplots(1, 2, figsize=(8.9, 2.95), gridspec_kw={"wspace": 0.26})
    for ax, col, title, lims in zip(
        axes, ["F1", "PA"], ["F1 по точкам", "F1 после PA"], [(0, 0.20), (0.74, 0.93)]
    ):
        prep(ax)
        for method, c, m in zip(names, colors, marks):
            sub = quotas.xs(method, level="Метод")
            ax.plot(range(4), sub[col], color=c, lw=2.3, marker=m, ms=6.5)
        ax.set_title(title, pad=11, fontsize=12, loc="left")
        ax.set_xticks(range(4), ["0,5%", "1%", "2%", "4%"])
        ax.set_xlabel("Доля точек с тревогой")
        ax.set_ylim(*lims)
        ax.set_xlim(-0.13, 3.13)
    legend(f, 1.2)
    save(f, "quotas")
    width = read("window_width", [0, 1])
    f, ax = plt.subplots(figsize=(8, 2.7))
    prep(ax)
    for method, c, m in zip(names, colors, marks):
        sub = width.xs(method, level="Метод")
        ax.plot(sub.index, sub.PA, color=c, lw=2.1, marker=m, ms=6)
    ax.set_xticks(sub.index)
    ax.set_ylabel("F1 после PA")
    ax.set_xlabel("Сохранённая доля исходного окна, %")
    ax.set_ylim(0, 1)
    legend(f, 1.09)
    save(f, "width")
