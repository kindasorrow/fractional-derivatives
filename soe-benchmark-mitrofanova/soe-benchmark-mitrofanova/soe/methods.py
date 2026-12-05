"""Четыре способа приблизить t^(-1-alpha) на [delta, T] суммой экспонент.

Все функции возвращают пару (w, s): веса и показатели, k(t) ~ sum w_k exp(-s_k t).
"""
import warnings

import numpy as np
from scipy.optimize import least_squares
from scipy.special import gamma, gammainccinv, roots_jacobi, roots_legendre

from .kernel import kernel, log_grid, max_rel_error, soe_eval

# --------------------------------------------------------------------------
# 1. Jiang et al. (2017): квадратура интеграла Лапласа
#    t^(-1-a) = 1/Gamma(1+a) * int_0^inf s^a exp(-s t) ds
#    [0, A]            -> Гаусс-Якоби с весом s^a (n_jac узлов)
#    [A, S] по частям  -> Гаусс-Лежандр на интервалах [A r^j, A r^(j+1)]
#    хвост s > S отбрасываем (S выбрана по tail)
# --------------------------------------------------------------------------

def jiang_nodes(alpha, delta, T, n_jac, n_leg, ratio=2.0, c=1.0, tail=1e-8):
    A = c / T
    # относительный вклад хвоста при t = delta: gammaincc(1+a, S*delta) <= tail
    S = float(gammainccinv(1.0 + alpha, tail)) / delta
    n_int = max(1, int(np.ceil(np.log(S / A) / np.log(ratio))))
    edges = A * ratio ** np.arange(n_int + 1)
    edges[-1] = S

    # Гаусс-Якоби на [0, A]: int_0^A s^a f(s) ds = (A/2)^(1+a) int_{-1}^{1} (1+x)^a f dx
    x, wj = roots_jacobi(n_jac, 0.0, alpha)
    s_j = A * (x + 1.0) / 2.0
    w_j = (A / 2.0) ** (1.0 + alpha) * wj

    # Гаусс-Лежандр на остальных интервалах
    x, wl = roots_legendre(n_leg)
    lo, hi = edges[:-1, None], edges[1:, None]
    s_l = (lo + (hi - lo) * (x[None, :] + 1.0) / 2.0).ravel()
    w_l = ((hi - lo) / 2.0 * wl[None, :]).ravel() * s_l ** alpha

    # w_j уже содержит s^a через якобиевский вес, w_l домножен на s^a выше
    s = np.concatenate([s_j, s_l])
    w = np.concatenate([w_j, w_l])
    return w / gamma(1.0 + alpha), s


# --------------------------------------------------------------------------
# 3. Фиксированные узлы в геометрической прогрессии, веса -- линейная задача
# --------------------------------------------------------------------------

def geometric_nodes(M, s_lo, s_hi):
    if M == 1:
        return np.array([np.sqrt(s_lo * s_hi)])
    return np.geomspace(s_lo, s_hi, M)


def lstsq_weights(t, s, alpha):
    """Веса по МНК для относительной ошибки: min || (A w - k) / k ||_2."""
    k = kernel(t, alpha)
    A = np.exp(-np.outer(t, s)) / k[:, None]
    scale = np.linalg.norm(A, axis=0)
    scale[scale == 0] = 1.0
    coef, *_ = np.linalg.lstsq(A / scale, np.ones_like(t), rcond=None)
    return coef / scale


# сетка (s_lo*T, s_hi*delta), по которой перебираем границы геометрической прогрессии
GEOM_C1 = (0.03, 0.1, 0.3, 1.0, 3.0)
GEOM_C2 = (1.0, 3.0, 10.0, 30.0, 100.0)


def geometric_fit(alpha, M, delta, T, n_grid=300):
    """Лучший (по max отн. ошибке на сетке) вариант границ s_lo, s_hi при данном M."""
    t = log_grid(delta, T, n_grid)
    k = kernel(t, alpha)
    best = (np.inf, None, None)
    for c1 in GEOM_C1:
        for c2 in GEOM_C2:
            s = geometric_nodes(M, c1 / T, c2 / delta)
            w = lstsq_weights(t, s, alpha)
            err = np.max(np.abs(soe_eval(t, w, s) - k) / k)
            if err < best[0]:
                best = (err, w, s)
    return best[1], best[2]


# --------------------------------------------------------------------------
# 2. Прямая подгонка w_k и s_k (scipy.optimize.least_squares)
#    параметры: (w_k, u_k = log s_k); остаток: относительная ошибка на сетке
# --------------------------------------------------------------------------

def direct_fit(alpha, M, delta, T, n_grid=300, init=None, max_nfev=300):
    t = log_grid(delta, T, n_grid)
    k = kernel(t, alpha)

    def resid(p):
        w, u = p[:M], p[M:]
        E = np.exp(-np.outer(t, np.exp(u)))
        return (E @ w) / k - 1.0

    def jac(p):
        w, u = p[:M], p[M:]
        s = np.exp(u)
        E = np.exp(-np.outer(t, s))
        Jw = E / k[:, None]
        Ju = -(E * (t[:, None] * s[None, :])) * w[None, :] / k[:, None]
        return np.hstack([Jw, Ju])

    starts = []
    if init is not None:
        starts.append(init)
    w0, s0 = geometric_fit(alpha, M, delta, T, n_grid)
    starts.append((w0, s0))

    best = (np.inf, None, None)
    for w_init, s_init in starts:
        p0 = np.concatenate([w_init, np.log(s_init)])
        try:
            sol = least_squares(resid, p0, jac=jac, method="trf", x_scale="jac",
                                xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=max_nfev)
        except Exception:
            continue
        w, s = sol.x[:M], np.exp(sol.x[M:])
        err = np.max(np.abs(resid(sol.x)))
        if np.isfinite(err) and err < best[0]:
            best = (err, w, s)
    if best[1] is None:
        return starts[-1]
    return best[1], best[2]


# --------------------------------------------------------------------------
# 4. (бонус) AAA в области преобразования Лапласа.
#    L{t^(-1-a)} = Gamma(-a) z^a. Приближаем z^a рациональной функцией
#    r(z) = d + sum_k r_k / (z + s_k)  =>  k(t) ~ Gamma(-a) sum_k r_k exp(-s_k t).
# --------------------------------------------------------------------------

AAA_P = (0.1, 0.3, 1.0)       # z_lo = p / T
AAA_Q = (1.0, 3.0, 10.0)      # z_hi = q / delta


def aaa_fit(alpha, M, delta, T, n_z=400):
    """Возвращает (w, s) с M показателями (s может быть комплексным), либо None."""
    from scipy.interpolate import AAA
    warnings.filterwarnings("ignore", message="AAA failed to converge")
    warnings.filterwarnings("ignore", message=".*Froissart.*")
    t = log_grid(delta, T, 300)
    k = kernel(t, alpha)
    best = (np.inf, None, None)
    for p in AAA_P:
        for q in AAA_Q:
            z = np.geomspace(p / T, q / delta, n_z)
            try:
                r = AAA(z, z ** alpha, max_terms=M + 1, rtol=1e-15)
                poles = r.poles()
                res = r.residues()
            except Exception:
                continue
            if len(poles) == 0:
                continue
            s = -poles
            w = gamma(-alpha) * res
            keep = s.real > 0                 # полюса справа от нуля -- паразитные, выбрасываем
            s, w = s[keep], w[keep]
            if len(s) == 0:
                continue
            val = np.exp(-np.outer(t, s)) @ w
            err = np.max(np.abs(val.real - k) / k)
            if np.isfinite(err) and err < best[0]:
                best = (err, w, s)
    if best[1] is None:
        return None
    return best[1], best[2]
