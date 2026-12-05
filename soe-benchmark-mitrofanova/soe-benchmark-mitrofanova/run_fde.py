"""Шаг 5: D^alpha y = -y, y(0)=1, схема L1: полная история против суммы экспонент.

Часть A: N = 1000 шагов (tau = delta = 1e-3, T = 1) -- тот же интервал [delta, T], что в таблице.
Часть B: рост N (delta = T/N), сравнение времени.
Запуск:  python run_fde.py            (N до 1e5)
         python run_fde.py --small    (N до 1e4)
"""
import argparse
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from soe.fde import l1_full, l1_soe, mittag_leffler_decay
from soe.kernel import EPS_LIST, T
from soe.search import search

warnings.filterwarnings("ignore")
OUT = Path("results")
OUT.mkdir(exist_ok=True)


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


def part_b(lines, Ns, alpha=0.5, eps=1e-6):
    lines.append(f"\n### Часть B: время при росте N (α = {alpha}, ε = {eps:g}, способ «геом. узлы + lstsq»)\n")
    lines.append("| N | δ = T/N | M | t L1, с | t SOE, с | ускорение | max\\|y_SOE − y_L1\\| |")
    lines.append("|---|---|---|---|---|---|---|")
    rec = []
    for N in Ns:
        best, _ = search("geom", alpha, T / N, T, eps_list=(eps,))
        M, (w, s) = best[eps]
        yf, tf = timed(l1_full, alpha, N)
        ys, ts = timed(l1_soe, alpha, N, w, s)
        d = np.max(np.abs(ys - yf))
        rec.append((N, tf, ts))
        lines.append(f"| {N} | {T / N:.0e} | {M} | {tf:.3f} | {ts:.3f} | {tf / ts:.1f}× | {d:.1e} |")
        print(lines[-1], flush=True)

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    n = [r[0] for r in rec]
    ax.loglog(n, [r[1] for r in rec], "o-", label="L1, полная история  O(N²)")
    ax.loglog(n, [r[2] for r in rec], "s-", label="L1 + сумма экспонент  O(N·M)")
    ax.set_xlabel("число шагов N")
    ax.set_ylabel("время, с")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", action="store_true")
    args = ap.parse_args()
    lines = []
    part_a(lines)
    part_b(lines, (1000, 3000, 10000) if args.small else (1000, 3000, 10000, 30000, 100000))
    plot_solution()
    (OUT / "fde.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
