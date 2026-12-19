"""Сколько экспонент нужно, чтобы заменить память -- всё в одном файле.

Приближение ядра k(t) = t^(-1-alpha) на [delta, T] суммой экспонент sum w_k exp(-s_k t)
четырьмя способами (Jiang et al., прямая подгонка, геометрические узлы + lstsq, AAA),
поиск минимального M для eps = 1e-2, 1e-4, 1e-6 и проверка на D^alpha y = -y (схема L1).

Запуск (результаты пишутся в results/ рядом со скриптом, из любой текущей папки):
    python soe_benchmark.py test            # быстрая проверка
    python soe_benchmark.py bench           # таблица и графики (--quick: alpha = 0.1, 0.5, 0.9)
    python soe_benchmark.py fde             # D^alpha y = -y: полная история против суммы экспонент (--small: N до 1e4)
    python soe_benchmark.py all             # test + bench + fde

Нужно: numpy, scipy >= 1.15 (scipy.interpolate.AAA), matplotlib.
"""
import argparse
import csv
import itertools
import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import AAA
from scipy.optimize import least_squares
from scipy.special import gamma, gammainccinv, roots_jacobi, roots_legendre

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent / "results"   # results/ лежит рядом со скриптом
OUT.mkdir(exist_ok=True)

# ==========================================================================
# Ядро, сетки, ошибка
# ==========================================================================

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

# ==========================================================================
# Четыре способа приближения
# ==========================================================================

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

# ==========================================================================
# Поиск минимального M
# ==========================================================================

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
        w, s = jiang_nodes(alpha, delta, T, nj, nl, ratio, 1.0, tail)
        err = np.max(np.abs(soe_eval(t, w, s) - k) / k)
        cands.append((len(w), err, (nj, nl, ratio, tail)))
    cands.sort(key=lambda c: c[0])

    best_M = {}
    for eps in eps_list:
        best_M[eps] = None
        for M, err, par in cands:
            if err < 3 * eps:                                 # кандидат; проверим на густой сетке
                nj, nl, ratio, tail = par
                w, s = jiang_nodes(alpha, delta, T, nj, nl, ratio, 1.0, tail)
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
        return _grow(alpha, delta, T, lambda M, prev: geometric_fit(alpha, M, delta, T), eps_list, 60)
    if method == "fit":
        return _grow(alpha, delta, T, lambda M, prev: direct_fit(alpha, M, delta, T, init=prev if prev is not None and len(prev[1]) == M else None), eps_list, M_MAX)
    if method == "aaa":
        return _grow(alpha, delta, T, lambda M, prev: aaa_fit(alpha, M, delta, T), eps_list, 60)
    raise ValueError(method)

# ==========================================================================
# Схема L1: полная история и сумма экспонент
# ==========================================================================

def mittag_leffler_decay(alpha, t, lam=-1.0, terms=80):
    """Точное решение y = E_alpha(lam t^alpha) рядом (хорошо при |lam t^alpha| <~ 5)."""
    z = lam * np.asarray(t, dtype=float) ** alpha
    k = np.arange(terms)
    return np.sum(z[..., None] ** k / gamma(alpha * k + 1.0), axis=-1)


def l1_full(alpha, N, T=1.0, lam=-1.0, y0=1.0):
    tau = T / N
    k = np.arange(N + 2, dtype=float)
    b = np.zeros(N + 2)
    b[1:] = k[1:] ** (1 - alpha) - (k[1:] - 1) ** (1 - alpha)      # b_k, k >= 1
    c0 = 1.0 / (gamma(2 - alpha) * tau ** alpha)
    y = np.empty(N + 1)
    y[0] = y0
    dy = np.zeros(N + 1)
    for n in range(1, N + 1):
        hist = np.dot(b[2:n + 1], dy[n - 1:0:-1]) if n >= 2 else 0.0
        y[n] = c0 * (y[n - 1] - hist) / (c0 - lam)
        dy[n] = y[n] - y[n - 1]
    return y


def _soe_cell_coeffs(s, tau):
    """Коэффициенты для вклада ячейки [t_{n-2}, t_{n-1}] в H_k(t_n):
    cell = a0 * y_{n-2} + a1 * (y_{n-1} - y_{n-2}),  decay = exp(-s tau)."""
    x = s * tau
    em = np.exp(-x)
    phi = np.where(x > 1e-6, -np.expm1(-x) / np.where(x > 0, x, 1.0), 1.0 - x / 2 + x * x / 6)   # e^{-x}(e^x-1)/x
    # e^{-2x} psi(x), psi = int_0^1 u e^{x u} du
    big = x >= 0.05
    xb = np.where(big, x, 1.0)
    psi_big = (em * (xb - 1.0) + em * em) / xb ** 2
    series = np.zeros_like(x)
    term = np.ones_like(x)
    fact = 1.0
    for j in range(0, 14):          # sum_j x^j / (j! (j+2))
        if j > 0:
            fact *= j
        series = series + x ** j / (fact * (j + 2))
    psi_small = series * np.exp(-2 * x)
    psi = np.where(big, psi_big, psi_small)
    a0 = tau * phi * em
    a1 = tau * psi
    return em, a0, a1


def l1_soe(alpha, N, w, s, T=1.0, lam=-1.0, y0=1.0):
    tau = T / N
    s = np.asarray(s, dtype=float)
    w = np.asarray(w, dtype=float)
    decay, a0, a1 = _soe_cell_coeffs(s, tau)
    g1 = gamma(1 - alpha)
    c = tau ** (-alpha) / (1 - alpha)
    denom = c / g1 - lam
    ta = tau ** (-alpha)
    H = np.zeros_like(s)
    y = np.empty(N + 1)
    y[0] = y0
    for n in range(1, N + 1):
        if n >= 2:
            H = decay * H + a0 * y[n - 2] + a1 * (y[n - 1] - y[n - 2])
            J = w @ H
        else:
            J = 0.0
        tn = n * tau
        rhs = ((c - ta) * y[n - 1] + tn ** (-alpha) * y0 + alpha * J) / g1
        y[n] = rhs / denom
    return y

# ==========================================================================
# Шаг 3-4: таблица и графики
# ==========================================================================

STYLE = {"jiang": ("tab:blue", "o"), "fit": ("tab:red", "s"), "geom": ("tab:green", "^"), "aaa": ("tab:purple", "D")}
EXAMPLE_ALPHA = 0.5


def cmd_bench(quick=False):
    alphas = [0.1, 0.5, 0.9] if quick else ALPHAS

    table = {}          # (method, alpha, eps) -> M | None
    curves = {}         # (method, alpha) -> {M: max error}
    example = {}        # (method, eps) -> (w, s) для alpha = EXAMPLE_ALPHA
    t0 = time.time()
    for alpha in alphas:
        for m in METHODS:
            ts = time.time()
            best, errs = search(m, alpha, DELTA, T)
            curves[(m, alpha)] = errs
            for eps in EPS_LIST:
                table[(m, alpha, eps)] = best[eps][0] if best[eps] else None
                if alpha == EXAMPLE_ALPHA and best[eps]:
                    example[(m, eps)] = best[eps][1]
            print(f"alpha={alpha} {m:5s} " + " ".join(f"{e:g}->{table[(m, alpha, e)]}" for e in EPS_LIST)
                  + f"   ({time.time() - ts:.1f}s)", flush=True)
    print(f"всего {time.time() - t0:.0f} с")

    # ---- таблицы -------------------------------------------------------
    with open(OUT / "table.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["method", "alpha", "eps", "M_min"])
        for (m, a, e), M in table.items():
            wr.writerow([m, a, f"{e:g}", "" if M is None else M])
    with open(OUT / "table.json", "w") as f:
        json.dump({f"{m}|{a}|{e:g}": M for (m, a, e), M in table.items()}, f)

    lines = []
    for eps in EPS_LIST:
        lines.append(f"\n**ε = {eps:g}**\n")
        lines.append("| способ \\ α | " + " | ".join(f"{a:g}" for a in alphas) + " |")
        lines.append("|---|" + "---|" * len(alphas))
        for m in METHODS:
            row = [("—" if table[(m, a, eps)] is None else str(table[(m, a, eps)])) for a in alphas]
            lines.append(f"| {LABELS[m]} | " + " | ".join(row) + " |")
    (OUT / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- график 1: M от alpha при фиксированном eps ------------------------
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3), sharey=False)
    for ax, eps in zip(axs, EPS_LIST):
        for m in METHODS:
            ys = [np.nan if table[(m, a, eps)] is None else table[(m, a, eps)] for a in alphas]
            c, mk = STYLE[m]
            ax.plot(alphas, ys, marker=mk, color=c, label=LABELS[m])
        ax.set_title(f"ε = {eps:g}")
        ax.set_xlabel("α")
        ax.set_ylabel("минимальное M")
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both")
    axs[0].legend(fontsize=8)
    fig.suptitle(f"Минимальное число экспонент, интервал [{DELTA:g}, {T:g}]")
    fig.tight_layout()
    fig.savefig(OUT / "M_vs_alpha.png", dpi=130)
    plt.close(fig)

    # ---- график 2: M от eps при фиксированном alpha ------------------------
    show = [a for a in (0.1, 0.5, 0.9) if a in alphas]
    fig, axs = plt.subplots(1, len(show), figsize=(5 * len(show), 4.3))
    axs = np.atleast_1d(axs)
    for ax, a in zip(axs, show):
        for m in METHODS:
            ys = [np.nan if table[(m, a, e)] is None else table[(m, a, e)] for e in EPS_LIST]
            c, mk = STYLE[m]
            ax.plot(EPS_LIST, ys, marker=mk, color=c, label=LABELS[m])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.invert_xaxis()
        ax.set_title(f"α = {a:g}")
        ax.set_xlabel("ε")
        ax.set_ylabel("минимальное M")
        ax.grid(alpha=0.3, which="both")
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "M_vs_eps.png", dpi=130)
    plt.close(fig)

    # ---- график 3: ошибка по t в log-log для одного примера ---------------
    if EXAMPLE_ALPHA in alphas:
        eps_demo = 1e-4
        t = check_grid(DELTA, T, 3000)
        fig, ax = plt.subplots(figsize=(7, 4.6))
        for m in METHODS:
            if (m, eps_demo) not in example:
                continue
            w, s = example[(m, eps_demo)]
            err = rel_error_curve(t, w, s, EXAMPLE_ALPHA)
            c, _ = STYLE[m]
            ax.loglog(t, np.maximum(err, 1e-16), color=c, label=f"{LABELS[m]}, M={len(s)}")
        ax.axhline(eps_demo, color="k", ls="--", lw=0.8)
        ax.set_xlabel("t")
        ax.set_ylabel("относительная ошибка")
        ax.set_title(f"α = {EXAMPLE_ALPHA:g}, минимальное M для ε = {eps_demo:g}")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "error_vs_t.png", dpi=130)
        plt.close(fig)

        # бонус: лучшая ошибка в зависимости от M
        fig, ax = plt.subplots(figsize=(7, 4.6))
        for m in METHODS:
            e = curves[(m, EXAMPLE_ALPHA)]
            Ms = sorted(e)
            Ms = [M for M in Ms if M <= 70]
            c, mk = STYLE[m]
            ax.semilogy(Ms, [e[M] for M in Ms], marker=mk, ms=3, color=c, label=LABELS[m])
        ax.set_xlabel("M")
        ax.set_ylabel("max относительная ошибка")
        ax.set_title(f"α = {EXAMPLE_ALPHA:g}: ошибка в зависимости от числа экспонент")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "error_vs_M.png", dpi=130)
        plt.close(fig)


# ==========================================================================
# Шаг 5: D^alpha y = -y
# ==========================================================================


def timed(f, *a, **kw):
    t0 = time.perf_counter()
    r = f(*a, **kw)
    return r, time.perf_counter() - t0


def part_a(lines):
    N = 1000
    lines.append("### Часть A: N = 1000, τ = δ = 1e-3\n")
    lines.append("| α | способ | ε | M | max\\|y_SOE − y_L1\\| | max\\|y_L1 − y_точн\\| | max\\|y_SOE − y_точн\\| | t L1, мс | t SOE, мс |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    tt = np.linspace(0, T, N + 1)
    for alpha in (0.3, 0.5, 0.8):
        ex = mittag_leffler_decay(alpha, tt)
        yf, tf = timed(l1_full, alpha, N)
        for method in ("jiang", "geom"):
            best, _ = search(method, alpha, T / N, T)
            for eps in EPS_LIST:
                if best[eps] is None:
                    continue
                M, (w, s) = best[eps]
                ys, ts = timed(l1_soe, alpha, N, w, s)
                lines.append(f"| {alpha} | {method} | {eps:g} | {M} | {np.max(np.abs(ys - yf)):.1e} | "
                             f"{np.max(np.abs(yf - ex)):.1e} | {np.max(np.abs(ys - ex)):.1e} | "
                             f"{tf * 1e3:.0f} | {ts * 1e3:.0f} |")
                print(lines[-1], flush=True)


REPEATS = 5     # число повторов каждого замера в части B


def timed_repeat(f, repeats, *a, **kw):
    """Запускает f несколько раз, возвращает (результат последнего запуска, список времён)."""
    times = []
    r = None
    for _ in range(repeats):
        r, dt = timed(f, *a, **kw)
        times.append(dt)
    return r, times


def part_b(lines, Ns, alpha=0.5, eps=1e-6, repeats=REPEATS):
    """Время при росте N. Для каждого N раздельно меряем (медиана по `repeats` повторов):
      подготовка -- подбор минимального M и весов/узлов (search), решение -- l1_soe с готовыми (w, s),
      сумма = подготовка + решение, и полную L1. Подготовка не зависит от lam и y0, поэтому в серии
      задач (разные lam, y0 при тех же alpha, T, N) её можно сделать один раз."""
    lines.append(f"\n### Часть B: время при росте N (α = {alpha}, ε = {eps:g}, способ «геом. узлы + lstsq»)\n")
    lines.append(f"Медиана по {repeats} повторам; сумма = подготовка + решение (медианы).\n")
    lines.append("| N | δ = T/N | M | подготовка, с | решение, с | сумма, с | t L1, с | ускорение (решение) | ускорение (сумма) | задач до окупаемости | max\\|y_SOE − y_L1\\| |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    rec, raw = [], []
    for N in Ns:
        (best, _), t_setup = timed_repeat(search, repeats, "geom", alpha, T / N, T, eps_list=(eps,))
        M, (w, s) = best[eps]
        yf, t_l1 = timed_repeat(l1_full, repeats, alpha, N)
        ys, t_soe = timed_repeat(l1_soe, repeats, alpha, N, w, s)
        d = np.max(np.abs(ys - yf))
        m_setup, m_soe, m_l1 = (float(np.median(x)) for x in (t_setup, t_soe, t_l1))
        total = m_setup + m_soe
        # окупаемость: K * t_L1 > setup + K * t_SOE  =>  K > setup / (t_L1 - t_SOE)
        k_be = m_setup / (m_l1 - m_soe) if m_l1 > m_soe else float("inf")
        k_txt = f"{int(np.floor(k_be)) + 1}" if np.isfinite(k_be) else "—"
        rec.append((N, m_l1, m_soe, m_setup))
        raw.append((N, M, t_setup, t_soe, t_l1))
        lines.append(f"| {N} | {T / N:.0e} | {M} | {m_setup:.3f} | {m_soe:.3f} | {total:.3f} | {m_l1:.3f} | "
                     f"{m_l1 / m_soe:.1f}× | {m_l1 / total:.2f}× | {k_txt} | {d:.1e} |")
        print(lines[-1], flush=True)

    with open(OUT / "fde_time_raw.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["N", "M", "repeat", "setup_s", "solve_s", "l1_full_s"])
        for N, M, a, b, c in raw:
            for i, (x, y_, z) in enumerate(zip(a, b, c), 1):
                wr.writerow([N, M, i, f"{x:.6f}", f"{y_:.6f}", f"{z:.6f}"])
    lines.append(f"\nРазброс повторов (мин–макс, с) лежит в `fde_time_raw.csv`.")

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    n = [r[0] for r in rec]
    ax.loglog(n, [r[1] for r in rec], "o-", label="L1, полная история  O(N²)")
    ax.loglog(n, [r[2] for r in rec], "s-", label="L1 + сумма экспонент, только решение")
    ax.loglog(n, [r[2] + r[3] for r in rec], "^--", label="L1 + сумма экспонент, подготовка + решение")
    ax.set_xlabel("число шагов N")
    ax.set_ylabel("время, с")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fde_time.png", dpi=130)
    plt.close(fig)


def plot_solution():
    alpha, N = 0.5, 1000
    tt = np.linspace(0, T, N + 1)
    ex = mittag_leffler_decay(alpha, tt)
    yf = l1_full(alpha, N)
    best, _ = search("geom", alpha, T / N, T, eps_list=(1e-4,))
    M, (w, s) = best[1e-4]
    ys = l1_soe(alpha, N, w, s)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    axs[0].plot(tt, ex, "k", label="точное E_α(−t^α)")
    axs[0].plot(tt, yf, "--", label="L1, полная история")
    axs[0].plot(tt, ys, ":", lw=2, label=f"L1 + SOE, M={M}")
    axs[0].set_title("α = 0.5, решение")
    axs[0].legend()
    axs[0].set_xlabel("t")
    axs[1].semilogy(tt[1:], np.abs(ys - yf)[1:], label="|SOE − L1|")
    axs[1].semilogy(tt[1:], np.abs(yf - ex)[1:], label="|L1 − точное|")
    axs[1].set_title("ошибки (ε = 1e-4)")
    axs[1].legend()
    axs[1].set_xlabel("t")
    axs[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "fde_solution.png", dpi=130)
    plt.close(fig)


def cmd_fde(small=False):
    import platform, scipy
    lines = [f"Окружение: Python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, "
             f"{platform.processor() or platform.machine()}, ядер: {__import__('os').cpu_count()}\n"]
    part_a(lines)
    part_b(lines, (1000, 3000, 10000) if small else (1000, 3000, 10000, 30000, 100000))
    plot_solution()
    (OUT / "fde.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ==========================================================================
# Проверки
# ==========================================================================


def test_jiang_accuracy():
    w, s = jiang_nodes(0.5, 1e-3, 1.0, 10, 12, 2.0, 1.0, 1e-10)
    assert max_rel_error(w, s, 0.5) < 2e-10


def test_geometric_and_fit():
    w, s = geometric_fit(0.5, 24, 1e-3, 1.0)
    assert max_rel_error(w, s, 0.5) < 1e-6
    w2, s2 = direct_fit(0.5, 20, 1e-3, 1.0)
    assert max_rel_error(w2, s2, 0.5) < 1e-5


def test_fast_l1_matches_full_l1():
    # с очень точной суммой экспонент быстрая схема совпадает с L1 до ~1e-9
    N, a = 500, 0.6
    w, s = jiang_nodes(a, 1.0 / N, 1.0, 10, 12, 2.0, 1.0, 1e-12)
    d = np.max(np.abs(l1_soe(a, N, w, s) - l1_full(a, N)))
    assert d < 1e-9, d


def cmd_test():
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)


# ============================================================================
# Командная строка
# ============================================================================

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["test", "bench", "fde", "all"])
    ap.add_argument("--quick", action="store_true", help="bench: только alpha = 0.1, 0.5, 0.9")
    ap.add_argument("--small", action="store_true", help="fde: N до 1e4 вместо 1e5")
    a = ap.parse_args()
    if a.command in ("test", "all"):
        cmd_test()
    if a.command in ("bench", "all"):
        cmd_bench(a.quick)
    if a.command in ("fde", "all"):
        cmd_fde(a.small)
