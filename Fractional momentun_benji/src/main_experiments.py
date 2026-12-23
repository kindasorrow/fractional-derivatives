import argparse
import copy
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim

from src.models import SimpleCNN
from src.data import get_data_loaders
from src.train import train_and_evaluate
from src.optimizers import (
    HonestFractionalMomentum,
    FastFractionalMomentum,
    fit_fast_to_honest,
)


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_in_channels(dataset_name: str) -> int:
    return 3 if dataset_name.upper() == "CIFAR10" else 1


def check_model_shapes():
    print("\n=== MODEL SHAPE CHECK ===")
    for name, ch, size in [("MNIST", 1, 28), ("CIFAR10", 3, 32)]:
        model = SimpleCNN(in_channels=ch)
        x = torch.randn(4, ch, size, size)
        out = model(x)
        print(f"[CHECK] {name}: output shape = {tuple(out.shape)} (expected [4, 10])")
        assert out.shape == (4, 10), f"Wrong output shape for {name}: {out.shape}"
    print("Shape check passed.\n")


def analyze_and_plot_kernels(
    alpha=0.5,
    N=20,
    K=4,
    max_lag_fit=100,
    max_lag_plot=200,
    save_path="results/kernels_tail.png",
):
    print("\n=== KERNEL TAIL ANALYSIS ===")

    w_honest = [1.0]
    for k in range(1, N + 1):
        w_honest.append(w_honest[-1] * (k - 1 + alpha) / k)
    w_honest = np.array(w_honest, dtype=np.float64)
    w_honest = w_honest / w_honest.sum()

    betas, coeffs = fit_fast_to_honest(alpha, N, K, max_lag=max_lag_fit)
    betas = np.array(betas, dtype=np.float64)
    coeffs = np.array(coeffs, dtype=np.float64)

    lags = np.arange(0, max_lag_plot + 1)
    w_fast = np.zeros_like(lags, dtype=np.float64)
    for b, c in zip(betas, coeffs):
        w_fast += c * (1.0 - b) * (b ** lags)

    sum_0_N = float(w_fast[: N + 1].sum())
    sum_to_100 = float(w_fast[:101].sum())
    sum_total_inf = float(coeffs.sum())
    tail_after_N = sum_total_inf - sum_0_N

    print(f"alpha={alpha}, N={N}, K={K}")
    print(f"Sum of fast weights on lags 0..{N} : {sum_0_N:.4f}")
    print(f"Tail after lag {N} (to infinity)   : {tail_after_N:.4f}")
    print(f"Total sum (to infinity)            : {sum_total_inf:.4f}")
    print(f"Sum truncated at lag 100           : {sum_to_100:.4f}")
    print(
        f"Steady-state step ratio (Fast / Honest) = {sum_total_inf:.4f} "
        f"({(sum_total_inf - 1.0) * 100:.2f}% larger)"
    )

    os.makedirs("results", exist_ok=True)

    plt.figure(figsize=(13, 5))

    plt.subplot(1, 2, 1)
    plt.plot(np.arange(N + 1), w_honest, "o--", label="Honest kernel (0..N)")
    plt.plot(lags, w_fast, "-", label=f"Fast kernel (K={K})")
    plt.axvline(N, color="gray", linestyle=":", label=f"N={N}")
    plt.title("Impulse response (unit gradient)")
    plt.xlabel("Lag k")
    plt.ylabel("Weight")
    plt.legend()
    plt.grid(True)

    cum_honest = np.ones_like(lags, dtype=np.float64)
    cum_fast = np.cumsum(w_fast)

    plt.subplot(1, 2, 2)
    plt.plot(lags, cum_honest, "--", label="Honest limit = 1.0")
    plt.plot(lags, cum_fast, "-", label="Fast cumulative sum")
    plt.axhline(1.0, color="blue", linestyle=":", label="Limit 1.0")
    plt.axhline(
        sum_total_inf, color="red", linestyle=":", label=f"Limit {sum_total_inf:.4f}"
    )
    plt.title("Response to constant unit gradient")
    plt.xlabel("Step / lag")
    plt.ylabel("Cumulative weight")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Saved kernel plot to: {save_path}\n")


def phase1_lr_search(trainset, valset, in_channels, epochs_search=2):
    print("\n=== PHASE 1: LR SEARCH ON VALIDATION SET ===")
    lrs_to_test = [0.001, 0.005, 0.01, 0.05, 0.075, 0.1, 0.2, 0.5]

    best_lrs = {"SGD": 0.01, "Honest": 0.01, "Fast": 0.01}
    best_acc = {"SGD": -1.0, "Honest": -1.0, "Fast": -1.0}
    val_table = {lr: {} for lr in lrs_to_test}

    for lr in lrs_to_test:
        print(f"\nTesting LR = {lr}")

        set_seed(42)
        m_sgd = SimpleCNN(in_channels=in_channels)
        opt_sgd = optim.SGD(m_sgd.parameters(), lr=lr, momentum=0.9)
        try:
            hist, _, _ = train_and_evaluate(
                "SGD", opt_sgd, m_sgd, trainset, valset, seed=42, epochs=epochs_search
            )
            acc = float(hist["acc"][-1])
            if np.isnan(acc) or acc < 10.0:
                val_table[lr]["SGD"] = None
            else:
                val_table[lr]["SGD"] = acc
                if acc > best_acc["SGD"]:
                    best_acc["SGD"] = acc
                    best_lrs["SGD"] = lr
        except Exception:
            val_table[lr]["SGD"] = None

        set_seed(42)
        m_honest = SimpleCNN(in_channels=in_channels)
        opt_honest = HonestFractionalMomentum(
            m_honest.parameters(), lr=lr, alpha=0.5, history_size=20
        )
        try:
            hist, _, _ = train_and_evaluate(
                "Honest",
                opt_honest,
                m_honest,
                trainset,
                valset,
                seed=42,
                epochs=epochs_search,
            )
            acc = float(hist["acc"][-1])
            if np.isnan(acc) or acc < 10.0:
                val_table[lr]["Honest"] = None
            else:
                val_table[lr]["Honest"] = acc
                if acc > best_acc["Honest"]:
                    best_acc["Honest"] = acc
                    best_lrs["Honest"] = lr
        except Exception:
            val_table[lr]["Honest"] = None

        set_seed(42)
        m_fast = SimpleCNN(in_channels=in_channels)
        betas, coeffs = fit_fast_to_honest(
            alpha=0.5, history_size=20, K=4, max_lag=100
        )
        opt_fast = FastFractionalMomentum(
            m_fast.parameters(), lr=lr, betas=betas, coeffs=coeffs
        )
        try:
            hist, _, _ = train_and_evaluate(
                "Fast", opt_fast, m_fast, trainset, valset, seed=42, epochs=epochs_search
            )
            acc = float(hist["acc"][-1])
            if np.isnan(acc) or acc < 10.0:
                val_table[lr]["Fast"] = None
            else:
                val_table[lr]["Fast"] = acc
                if acc > best_acc["Fast"]:
                    best_acc["Fast"] = acc
                    best_lrs["Fast"] = lr
        except Exception:
            val_table[lr]["Fast"] = None

    print("\n=== VALIDATION ACCURACY TABLE ===")
    print(f"{'LR':<8} | {'SGD':<12} | {'Honest':<12} | {'Fast':<12}")
    print("-" * 55)
    for lr in lrs_to_test:
        def fmt(v):
            return "DIVERGED" if v is None else f"{v:.2f}"

        print(
            f"{lr:<8} | {fmt(val_table[lr]['SGD']):<12} | "
            f"{fmt(val_table[lr]['Honest']):<12} | {fmt(val_table[lr]['Fast']):<12}"
        )

    print(f"\nSelected best LRs: {best_lrs}")
    return best_lrs, val_table


def phase2_sensitivity(trainset, valset, in_channels):
    print("\n=== PHASE 2: SENSITIVITY ANALYSIS ===")

    print("\nAccuracy vs alpha (Honest, N=20, LR=0.01, 2 epochs):")
    for alpha in [0.2, 0.5, 0.8]:
        set_seed(42)
        model = SimpleCNN(in_channels=in_channels)
        opt = HonestFractionalMomentum(
            model.parameters(), lr=0.01, alpha=alpha, history_size=20
        )
        hist, _, _ = train_and_evaluate(
            "Honest", opt, model, trainset, valset, seed=42, epochs=2
        )
        print(f"  alpha={alpha}: val_acc={hist['acc'][-1]:.2f}%")

    print("\nAccuracy vs K (Fast, alpha=0.5, N=20, LR=0.01, 2 epochs):")
    for K in [2, 4, 8]:
        set_seed(42)
        model = SimpleCNN(in_channels=in_channels)
        betas, coeffs = fit_fast_to_honest(
            alpha=0.5, history_size=20, K=K, max_lag=100
        )
        opt = FastFractionalMomentum(
            model.parameters(), lr=0.01, betas=betas, coeffs=coeffs
        )
        hist, _, _ = train_and_evaluate(
            "Fast", opt, model, trainset, valset, seed=42, epochs=2
        )
        print(f"  K={K}: val_acc={hist['acc'][-1]:.2f}%")

    print("\nTime(step) and memory vs N (Honest, alpha=0.5, LR=0.01, 1 epoch):")
    for N in [10, 20, 50]:
        set_seed(42)
        model = SimpleCNN(in_channels=in_channels)
        opt = HonestFractionalMomentum(
            model.parameters(), lr=0.01, alpha=0.5, history_size=N
        )
        _, mem, step_time = train_and_evaluate(
            "Honest", opt, model, trainset, valset, seed=42, epochs=1
        )
        print(f"  N={N}: step_time={step_time:.3f}s, optimizer_memory={mem:.3f}MB")


def phase3_final_test(trainset, testset, in_channels, best_lrs, epochs_final=3):
    print("\n=== PHASE 3: FINAL EVALUATION ON TEST SET (3 SEEDS) ===")

    seeds = [42, 43, 44]
    detailed_rows = []
    summary = {
        m: {"acc": [], "mem": [], "step_time": []}
        for m in ["SGD", "Honest", "Fast"]
    }

    betas_fast, coeffs_fast = fit_fast_to_honest(
        alpha=0.5, history_size=20, K=4, max_lag=100
    )

    for run_idx, current_seed in enumerate(seeds, start=1):
        print(f"\n--- Run {run_idx}/3 (seed={current_seed}) ---")
        set_seed(current_seed)
        base_model = SimpleCNN(in_channels=in_channels)

        for method in ["SGD", "Honest", "Fast"]:
            model = copy.deepcopy(base_model)

            if method == "SGD":
                opt = optim.SGD(model.parameters(), lr=best_lrs["SGD"], momentum=0.9)
            elif method == "Honest":
                opt = HonestFractionalMomentum(
                    model.parameters(),
                    lr=best_lrs["Honest"],
                    alpha=0.5,
                    history_size=20,
                )
            else:
                opt = FastFractionalMomentum(
                    model.parameters(),
                    lr=best_lrs["Fast"],
                    betas=betas_fast,
                    coeffs=coeffs_fast,
                )

            hist, mem, step_time = train_and_evaluate(
                method,
                opt,
                model,
                trainset,
                testset,
                seed=current_seed,
                epochs=epochs_final,
            )
            acc = float(hist["acc"][-1])

            summary[method]["acc"].append(acc)
            summary[method]["mem"].append(mem)
            summary[method]["step_time"].append(step_time)

            detailed_rows.append(
                {
                    "run": run_idx,
                    "method": method,
                    "seed": current_seed,
                    "lr": best_lrs[method],
                    "acc": acc,
                    "mem": mem,
                    "step_time": step_time,
                }
            )

    print("\n=== DETAILED TABLE PER RUN ===")
    print(
        f"{'Run':<4} | {'Method':<8} | {'Seed':<5} | {'LR':<8} | "
        f"{'Acc (%)':<8} | {'Mem (MB)':<9} | {'StepTime (s)':<12}"
    )
    print("-" * 75)
    for r in detailed_rows:
        print(
            f"{r['run']:<4} | {r['method']:<8} | {r['seed']:<5} | {r['lr']:<8} | "
            f"{r['acc']:<8.2f} | {r['mem']:<9.3f} | {r['step_time']:<12.3f}"
        )

    print("\n=== SUMMARY (mean +/- std over 3 seeds, TEST SET) ===")
    print(
        f"{'Method':<8} | {'Best LR':<8} | {'Accuracy (%)':<16} | "
        f"{'Memory (MB)':<12} | {'StepTime (s)':<12}"
    )
    print("-" * 75)
    for method, data in summary.items():
        acc_mean = np.mean(data["acc"])
        acc_std = np.std(data["acc"])
        mem_mean = np.mean(data["mem"])
        st_mean = np.mean(data["step_time"])
        print(
            f"{method:<8} | {best_lrs[method]:<8} | "
            f"{acc_mean:.2f} +/- {acc_std:.2f}     | "
            f"{mem_mean:<12.3f} | {st_mean:<12.3f}"
        )

    plt.figure(figsize=(7, 4))
    methods = list(summary.keys())
    mean_accs = [np.mean(summary[m]["acc"]) for m in methods]
    std_accs = [np.std(summary[m]["acc"]) for m in methods]

    plt.bar(methods, mean_accs, yerr=std_accs, capsize=5)
    plt.title("Test accuracy per method (3 seeds, mean +/- std)")
    plt.ylabel("Accuracy (%)")
    plt.grid(axis="y")
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/comparison.png")
    plt.close()
    print("\nSaved comparison plot to: results/comparison.png")

    return detailed_rows, summary


def main():
    parser = argparse.ArgumentParser(
        description="Fractional Momentum experiments (MNIST / CIFAR-10)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="MNIST",
        choices=["MNIST", "CIFAR10"],
        help="Dataset to use: MNIST or CIFAR10",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of epochs for the final test runs",
    )
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)

    check_model_shapes()
    analyze_and_plot_kernels(
        alpha=0.5,
        N=20,
        K=4,
        max_lag_fit=100,
        max_lag_plot=200,
        save_path="results/kernels_tail.png",
    )

    print(f"Loading dataset: {args.dataset}")
    trainset, valset, testset = get_data_loaders(args.dataset)
    in_channels = get_in_channels(args.dataset)
    print(f"Using in_channels = {in_channels}")

    best_lrs, _ = phase1_lr_search(
        trainset, valset, in_channels, epochs_search=2
    )
    phase2_sensitivity(trainset, valset, in_channels)
    phase3_final_test(
        trainset, testset, in_channels, best_lrs, epochs_final=args.epochs
    )

    print("\nAll experiments finished.")


if __name__ == "__main__":
    main()
