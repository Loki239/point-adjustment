"""Point Adjustment и обобщение PA%K из статьи Kim et al. (2022)."""

import numpy as np


def episodes(y):
    """Левая граница эпизода включена, правая указывает на первую нормальную точку."""
    changes = np.diff(np.asarray(y, dtype=int), prepend=0, append=0)
    return np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)


def adjust(y, p, k=0):
    """PA%K. Границы [a, b), уровень k в процентах. Исходный массив не меняется."""
    if not 0 <= k <= 100 or len(y) != len(p):
        raise ValueError("Нужны маски одной длины и порог K от 0 до 100")
    out = np.asarray(p, dtype=bool).copy()
    for a, b in zip(*episodes(y)):
        if 100 * out[a:b].sum() > k * (b - a):
            out[a:b] = True
    return out


def f1(tp, fp, n_true):
    # 2 TP + FP + FN = TP + FP + число истинных положительных точек
    den = tp + fp + n_true
    return np.divide(2.0 * tp, den, out=np.zeros_like(den, dtype=float), where=den > 0)


def f1_curve(y, p, ks):
    """F1 для всех порогов K за один проход по эпизодам."""
    y = np.asarray(y, dtype=bool)
    p = np.asarray(p, dtype=bool)
    ks = np.asarray(ks)
    if y.shape != p.shape or np.any((ks < 0) | (ks > 100)):
        raise ValueError("Нужны маски одной длины и пороги K от 0 до 100")
    start, end = episodes(y)
    length = end - start
    hits = np.array([p[a:b].sum() for a, b in zip(start, end)])
    cover = 100 * hits > ks[:, None] * length
    tp = hits.sum() + cover @ (length - hits)
    fp = p.sum() - hits.sum()
    return f1(tp, fp, y.sum())


def score(y, p):
    y, p = np.asarray(y, dtype=bool), np.asarray(p, dtype=bool)
    if y.shape != p.shape:
        raise ValueError("Размеры масок не совпадают")
    tp = np.count_nonzero(y & p)
    return float(f1(tp, p.sum() - tp, y.sum()))


def area_k(y, p):
    """Площадь под F1 как функцией k=K/100. Точки скачков имеют нулевую меру."""
    p = np.asarray(p, dtype=bool)
    a, b = episodes(y)
    fractions = [p[i:j].mean() for i, j in zip(a, b)]
    edges = np.unique([0.0, *fractions, 1.0])
    mids = 0.5 * (edges[:-1] + edges[1:])
    return np.dot(np.diff(edges), f1_curve(y, p, mids * 100))


def threshold_scan(y, scores):
    # Случайные оценки непрерывны. После сортировки добавляем по одной тревоге.
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y, dtype=bool)
    if scores.shape != y.shape:
        raise ValueError("Число оценок и меток различается")
    order = np.argsort(-scores)
    if not np.all(np.diff(scores[order]) < 0):
        raise ValueError("Перебор порогов предполагает разные оценки")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    tp = np.cumsum(y[order])
    fp = np.arange(1, len(y) + 1) - tp
    # Для PA при первом попадании засчитывается сразу весь эпизод.
    gains = np.zeros_like(order)
    for a, b in zip(*episodes(y)):
        gains[rank[a:b].min()] += b - a
    return f1(tp, fp, y.sum()), f1(gains.cumsum(), fp, y.sum())
