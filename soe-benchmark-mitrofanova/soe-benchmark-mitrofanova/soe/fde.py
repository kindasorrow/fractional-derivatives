"""Уравнение D^alpha y = lam * y (производная Капуто, y(0)=1), схема L1.

* l1_full -- классическая L1 с полной историей, O(N^2);
* l1_soe  -- та же схема, но вклад истории считается через сумму экспонент, O(N*M).

Связь: после интегрирования по частям
    int_0^{t_{n-1}} (t_n-s)^(-a) y'(s) ds = tau^(-a) y_{n-1} - t_n^(-a) y_0
                                            - a * int_0^{t_{n-1}} (t_n-s)^(-1-a) y(s) ds,
а в последнем интеграле t_n - s >= tau, то есть ядро t^(-1-a) нужно только на [tau, T].
Если y кусочно-линейна, это ровно L1; заменяя ядро суммой экспонент, получаем рекуррентные
формулы для H_k(t_n) = int_0^{t_{n-1}} exp(-s_k (t_n - s)) y(s) ds.
"""
import numpy as np
from scipy.special import gamma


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
