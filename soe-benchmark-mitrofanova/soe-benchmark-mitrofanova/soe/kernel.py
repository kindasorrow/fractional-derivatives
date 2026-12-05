"""Ядро, сетки и мера ошибки."""
import numpy as np

DELTA = 1e-3          # левый конец интервала
T = 1.0               # правый конец интервала
ALPHAS = [round(0.1 * i, 1) for i in range(1, 10)]   # 0.1 ... 0.9
EPS_LIST = (1e-2, 1e-4, 1e-6)


def kernel(t, alpha):
    """k(t) = t^(-1-alpha)."""
    return np.asarray(t, dtype=float) ** (-1.0 - alpha)


def log_grid(delta=DELTA, T=T, n=300):
    """Логарифмическая сетка: на ней подбираем параметры."""
    return np.geomspace(delta, T, n)


def check_grid(delta=DELTA, T=T, n=4000):
    """Густая логарифмическая сетка: на ней проверяем итоговую ошибку."""
    return np.geomspace(delta, T, n)


def soe_eval(t, w, s):
    """sum_k w_k exp(-s_k t); w, s могут быть комплексными (тогда берём Re)."""
    t = np.asarray(t, dtype=float)
    val = np.exp(-np.outer(t, s)) @ w
    return val.real if np.iscomplexobj(val) else val


def rel_error_curve(t, w, s, alpha):
    """|approx(t) - k(t)| / k(t) в точках t."""
    k = kernel(t, alpha)
    return np.abs(soe_eval(t, w, s) - k) / k


def max_rel_error(w, s, alpha, delta=DELTA, T=T, n=4000):
    """Максимум относительной ошибки на густой логарифмической сетке."""
    err = rel_error_curve(check_grid(delta, T, n), w, s, alpha)
    return float(np.max(err)) if np.all(np.isfinite(err)) else np.inf
