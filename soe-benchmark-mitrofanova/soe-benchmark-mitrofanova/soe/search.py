"""Для каждого способа и alpha: кривая «лучшая ошибка от M» и минимальное M при заданном eps."""
import itertools

import numpy as np

from .kernel import EPS_LIST, check_grid, kernel, log_grid, max_rel_error, soe_eval
from . import methods

METHODS = ("jiang", "fit", "geom", "aaa")
LABELS = {
    "jiang": "Jiang et al. (квадратуры)",
    "fit": "прямая подгонка (least_squares)",
    "geom": "геом. узлы + lstsq",
    "aaa": "AAA (Лаплас-область)",
}
M_MAX = 40            # для способов, где M растёт по одному
INF = np.inf


# ---- Jiang: перебор параметров квадратуры --------------------------------
JIANG_RATIOS = (2.0, 4.0, 8.0)
JIANG_NLEG = tuple(range(1, 15))
JIANG_NJAC = tuple(range(1, 11))
JIANG_TAILS = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9)


def jiang_search(alpha, delta, T, eps_list=EPS_LIST):
    """Перебираем (ratio, n_leg, n_jac, tail), берём минимальное M с ошибкой < eps.

    Возвращает ({eps: M or None}, {M: лучшая ошибка по перебранным наборам})."""
    t = log_grid(delta, T, 400)
    k = kernel(t, alpha)
    cands = []
    for ratio, nl, nj, tail in itertools.product(JIANG_RATIOS, JIANG_NLEG, JIANG_NJAC, JIANG_TAILS):
        w, s = methods.jiang_nodes(alpha, delta, T, nj, nl, ratio, 1.0, tail)
        err = np.max(np.abs(soe_eval(t, w, s) - k) / k)
        cands.append((len(w), err, (nj, nl, ratio, tail)))
    cands.sort(key=lambda c: c[0])

    best_M = {}
    for eps in eps_list:
        best_M[eps] = None
        for M, err, par in cands:
            if err < 3 * eps:                                 # кандидат; проверим на густой сетке
                nj, nl, ratio, tail = par
                w, s = methods.jiang_nodes(alpha, delta, T, nj, nl, ratio, 1.0, tail)
                if max_rel_error(w, s, alpha, delta, T) < eps:
                    best_M[eps] = (M, (w, s))
                    break
    curve = {}
    running = INF
    for M, err, _ in cands:
        running = min(running, err)
        curve[M] = running
    # кривая «лучшая ошибка при <= M узлов» (по грубой сетке)
    Ms = sorted(curve)
    return best_M, {M: curve[M] for M in Ms}


# ---- Остальные: M растёт по одному ----------------------------------------

def _grow(alpha, delta, T, builder, eps_list=EPS_LIST, m_max=M_MAX):
    """builder(M, prev) -> (w, s) или None. Идём по M, пока не достигнем минимальной eps."""
    best_M = {eps: None for eps in eps_list}
    errs = {}
    prev = None
    for M in range(1, m_max + 1):
        res = builder(M, prev)
        if res is None:
            continue
        w, s = res
        prev = (w, s)
        err = max_rel_error(w, s, alpha, delta, T)
        m_eff = len(s)                                         # AAA может вернуть меньше M
        if m_eff not in errs or err < errs[m_eff]:
            errs[m_eff] = err
        for eps in eps_list:
            if best_M[eps] is None and err < eps:
                best_M[eps] = (m_eff, (w, s))
        if all(v is not None for v in best_M.values()):
            break
    return best_M, errs


def search(method, alpha, delta, T, eps_list=EPS_LIST):
    """Возвращает (best_M: {eps: (M, (w, s)) | None}, err_curve: {M: ошибка})."""
    if method == "jiang":
        return jiang_search(alpha, delta, T, eps_list)
    if method == "geom":
        return _grow(alpha, delta, T, lambda M, prev: methods.geometric_fit(alpha, M, delta, T), eps_list, 60)
    if method == "fit":
        return _grow(alpha, delta, T, lambda M, prev: methods.direct_fit(alpha, M, delta, T, init=prev if prev is not None and len(prev[1]) == M else None), eps_list, M_MAX)
    if method == "aaa":
        return _grow(alpha, delta, T, lambda M, prev: methods.aaa_fit(alpha, M, delta, T), eps_list, 60)
    raise ValueError(method)
