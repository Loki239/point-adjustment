"""Графики оптимальной частоты по данным из results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_optimum(opt, sweep):
    """Ожидаемый F1 в зависимости от вероятности тревоги."""
    fig, ax = plt.subplots(figsize=(10.8, 4.35), layout="constrained")
    colors_opt = ["#995437", "#C48223", "#3065AD", "#086F64", "#132F48"]
    for L, col in zip(sorted(opt.L.unique()), colors_opt):
        line = sweep[(sweep.L == L) & (sweep.p >= 0.0005) & (sweep.p <= 0.51)]
        r = opt[(opt.gamma == 0.1) & (opt.L == L)].iloc[0]
        ax.plot(100 * line.p, line.mean_PA, lw=2.2, label=f"L = {L}", color=col)
        ax.scatter(100 * r.p_star, r.best_PA, s=64, color=col, edgecolor="white", zorder=4)
    ax.axvline(1, color="#536874", ls="--", lw=1.1)
    ax.set_xscale("log")
    ticks = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]
    ax.set_xticks(ticks, [str(v).replace(".", ",") for v in ticks])
    ax.set(
        xlabel="Вероятность тревоги на шаге, % (логарифмическая шкала)",
        ylabel="Ожидаемый F1 после PA",
        ylim=(0, 1.02),
        xlim=(0.05, 50),
    )
    ax.set_title("Максимумы при разной длине эпизода и доле аномалий 10%", loc="left", pad=12)
    ax.legend(ncol=1, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#d6e0e2", lw=0.7)
    return fig


def plot_heat(opt):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, met, ttl in zip(
        axs,
        ["p_star", "best_PA"],
        ["Оптимальная вероятность тревоги, %", "Ожидаемый F1 после PA при оптимуме"],
    ):
        z = opt.pivot(index="gamma", columns="L", values=met).sort_index()
        mat = z.to_numpy() * (100 if met == "p_star" else 1)
        art = ax.imshow(
            mat,
            cmap="GnBu",
            vmin=0 if met == "p_star" else 0.25,
            vmax=20 if met == "p_star" else 1,
            aspect="auto",
            interpolation="nearest",
        )
        ax.set_xticks(range(len(z.columns)), z.columns)
        ax.set_yticks(range(len(z)), [f"{100 * x:.0f}%" for x in z.index])
        ax.set_xlabel("Длина эпизода L, точек")
        ax.set_title(ttl, pad=12, fontsize=12, loc="left")
        ax.set_ylabel("Доля аномальных точек")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        for (i, j), v in np.ndenumerate(mat):
            label = (f"{v:.2f}" if met == "p_star" else f"{v:.3f}").replace(".", ",")
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                weight="bold",
                fontsize=11.2,
                color="white" if art.norm(v) > 0.69 else "#102e40",
            )
    return fig


def build():
    root = Path(__file__).resolve().parent
    data = root.parent / "results"
    opt = pd.read_csv(data / "optimum.csv")
    sweep = pd.read_csv(data / "optimum_curve.csv")
    plot_optimum(opt, sweep).savefig(root / "optimum.png", dpi=150, bbox_inches="tight")
    plot_heat(opt).savefig(root / "heatmap.png", dpi=150, bbox_inches="tight")
