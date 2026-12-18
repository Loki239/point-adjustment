"""Вероятность случайной тревоги, максимизирующая средний F1 после PA."""

from functools import lru_cache, partial

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import binom

from .baselines import LENGTHS, exact_pa


def hit_prob(p, length):
    """Вероятность хотя бы одной тревоги в эпизоде."""
    return 1.0 if p == 1 else -np.expm1(length * np.log1p(-p))


def proxy(p, L, gamma):
    q = hit_prob(p, L)
    return 2 * gamma * q / (gamma * (1 + q) + (1 - gamma) * p)


def proxy_max(L, gamma):
    if L == 1:
        return 1.0

    def slope(p):
        return L * (1 - p) ** (L - 1) * (gamma + (1 - gamma) * p) - (1 - gamma) * hit_prob(p, L)

    return brentq(slope, 0.0, 1.0)


def bin_mass(n, p):
    """Сохраняем вероятности с общей отброшенной массой меньше 1e-12."""
    if p == 0 or p == 1:
        return np.array([int(n * p)]), np.ones(1)
    # Неравенство Бернштейна, двусторонняя граница 2 exp(-32).
    radius = np.sqrt(64 * n * p * (1 - p)) + 64 / 3
    x = np.arange(max(0, int(n * p - radius)), min(n, int(n * p + radius)) + 1)
    mass = binom.pmf(x, n, p)
    assert abs(mass.sum() - 1.0) < 2e-12
    return x, mass


def mean_ratio(A, tp, wt, fp, wf):
    # Усредняем дробь. TP и FP зависят от независимых групп испытаний.
    return float((2 * tp * wt) @ ((1.0 / (A + tp[:, None] + fp)) @ wf))


def expected_equal(p, N, L, A, p_normal=None):
    """Среднее F1 после PA. A кратно L, M=N-A нормальных точек."""
    assert 0 < A < N and A % L == 0 and A // L - 1 <= N - A
    d, wd = bin_mass(A // L, hit_prob(p, L))
    b, wb = bin_mass(N - A, p if p_normal is None else p_normal)
    return mean_ratio(A, L * d, wd, b, wb)


def find_peak(fn, grid):
    """Проверяем границы и уточняем лучшие локальные пики после обзора сетки."""
    vals = np.array([fn(x) for x in grid])
    best = int(vals.argmax())
    candidates = [(float(grid[best]), float(vals[best]))]
    for j in range(1, len(grid) - 1):
        if vals[j - 1] <= vals[j] >= vals[j + 1] and vals[j] > vals[best] - 1e-3:
            ans = minimize_scalar(
                lambda p: -fn(p),
                bounds=(grid[j - 1], grid[j + 1]),
                method="bounded",
                options={"xatol": 1e-11},
            )
            assert ans.success
            candidates.append((float(ans.x), -float(ans.fun)))
    best_p = round(max(candidates, key=lambda x: x[1])[0], 7)
    return best_p, float(fn(best_p))


P_GRID = np.unique(
    np.round(
        np.r_[
            0.0, np.geomspace(0.0001, 1, 101), np.arange(0.001, 0.0401, 0.001), 0.04, 0.1, 0.2, 0.5
        ],
        12,
    )
)
N_OPT = 20_000
GAMMAS = [0.05, 0.10, 0.15, 0.20, 0.30]


def certify_peak(fn_bound, best_value, eps=1e-5):
    """Делим [a, b], пока граница по TP(b) и FP(a) допускает выигрыш больше eps."""
    todo = [(0.0, 1.0)]
    checks = 0
    while todo:
        a, b = todo.pop()
        checks += 1
        if fn_bound(b, a) <= best_value + eps:
            continue
        mid = (a + b) / 2
        if mid in (a, b):
            raise ArithmeticError("Оптимум не подтверждён")
        todo.extend([(a, mid), (mid, b)])
    return checks


# Граница относится к значению целевой функции, не к координате оптимума.
def check_row(r):
    A = round(N_OPT * r.gamma)
    return certify_peak(lambda hi, lo: expected_equal(hi, N_OPT, int(r.L), A, lo), r.best_PA)


def mc_by_points(L, p_star, n_runs=3000):
    """Для разных p используем одни и те же случайные числа для каждой позиции."""
    y = np.arange(N_OPT) % (10 * L) >= 9 * L
    rng = np.random.default_rng([20261218, L])
    ps = [p_star / 2, p_star, min(2 * p_star, 1.0), 0.01]
    samples = [[] for _ in ps]
    for j in range(0, n_runs, 50):
        u = rng.random((min(50, n_runs - j), N_OPT))
        for vals, p in zip(samples, ps):
            alarm = u < p
            detected = alarm[:, y].reshape(len(u), -1, L).any(axis=2).sum(axis=1)
            fp = alarm.sum(axis=1) - alarm[:, y].sum(axis=1)
            vals.extend(2 * L * detected / (2000 + L * detected + fp))
    values = np.asarray(samples)
    rows = []
    for lab, p, arr in zip(["half", "star", "double", "1pct"], ps, values):
        delta = arr - values[-1]
        rows.append(
            [
                L,
                lab,
                p,
                n_runs,
                expected_equal(p, N_OPT, L, 2000),
                arr.mean(),
                arr.std(ddof=1) / np.sqrt(n_runs),
                delta.mean(),
                delta.std(ddof=1) / np.sqrt(n_runs),
            ]
        )
    return rows


def optimize():
    peaks = []
    traces = []
    for gamma in GAMMAS:
        A = round(N_OPT * gamma)
        for L in LENGTHS:
            curve = lru_cache(maxsize=256)(partial(expected_equal, N=N_OPT, L=L, A=A))
            p_star, f_star = find_peak(curve, P_GRID)
            p_proxy = proxy_max(L, gamma)
            assert f_star >= curve(0.01) - 1e-10
            assert np.isclose(curve(1.0), 2 * gamma / (1 + gamma)) and curve(0.0) == 0
            peaks.append(
                [
                    gamma,
                    L,
                    A // L,
                    p_star,
                    f_star,
                    curve(0.01),
                    p_proxy,
                    proxy(p_proxy, L, gamma),
                    f_star - curve(p_proxy),
                ]
            )
            if gamma == 0.10:
                np.testing.assert_allclose(curve(0.01), exact_pa(L), atol=2e-12, rtol=0.0)
                for p in P_GRID:
                    traces.append([L, p, curve(p), proxy(p, L, gamma)])
    opt = pd.DataFrame(
        peaks,
        columns=[
            "gamma",
            "L",
            "episodes",
            "p_star",
            "best_PA",
            "PA_1pct",
            "p_proxy",
            "proxy_PA",
            "loss_at_proxy",
        ],
    )
    sweep = pd.DataFrame(traces, columns=["L", "p", "mean_PA", "proxy_PA"])
    opt["intervals_checked"] = [check_row(r) for r in opt.itertuples()]
    mc_pa = pd.DataFrame(
        [v for r in opt.loc[opt.gamma == 0.10].itertuples() for v in mc_by_points(r.L, r.p_star)],
        columns=["L", "point", "p", "runs", "theory", "empirical", "SE", "gain_vs_1pct", "gain_SE"],
    )
    return {"optimum": opt, "optimum_curve": sweep, "optimum_mc": mc_pa}
