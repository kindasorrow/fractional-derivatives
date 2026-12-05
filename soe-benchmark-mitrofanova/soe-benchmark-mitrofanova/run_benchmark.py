"""Шаги 3-4: таблица «способ x alpha x eps -> M» и графики.

Запуск:  python run_benchmark.py            (все alpha, около 2-3 минут)
         python run_benchmark.py --quick    (alpha = 0.1, 0.5, 0.9)
"""
import argparse
import csv
import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from soe.kernel import ALPHAS, DELTA, EPS_LIST, T, check_grid, rel_error_curve
from soe.search import LABELS, METHODS, search

warnings.filterwarnings("ignore")
OUT = Path("results")
OUT.mkdir(exist_ok=True)
STYLE = {"jiang": ("tab:blue", "o"), "fit": ("tab:red", "s"), "geom": ("tab:green", "^"), "aaa": ("tab:purple", "D")}
EXAMPLE_ALPHA = 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    alphas = [0.1, 0.5, 0.9] if args.quick else ALPHAS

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


if __name__ == "__main__":
    main()
