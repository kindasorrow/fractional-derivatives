import torch
import torch.optim as optim
import numpy as np
import os
import argparse
import matplotlib.pyplot as plt
from src.models import SimpleCNN
from src.data import get_data_loaders
from src.train import train_and_evaluate
from src.optimizers import HonestFractionalMomentum, FastFractionalMomentum, fit_fast_to_honest
import copy
import time

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

def run_experiment_phase1(trainset, valset):
    # ФИКС: Расширенная сетка LR
    lrs_to_test = [0.001, 0.005, 0.01, 0.05, 0.075, 0.1, 0.2, 0.5]
    best_lrs = {"SGD": 0.01, "Honnête": 0.01, "Rapide": 0.01}
    best_acc = {"SGD": 0, "Honnête": 0, "Rapide": 0}
    
    # Таблица для вывода точности на validation
    val_table = {lr: {} for lr in lrs_to_test}
    
    for lr in lrs_to_test:
        print(f"Тестируем LR = {lr}")
        set_seed(42)
        
        # 1. SGD
        m = SimpleCNN()
        opt = optim.SGD(m.parameters(), lr=lr, momentum=0.9)
        hist, _, _ = train_and_evaluate("SGD", opt, m, trainset, valset, seed=42, epochs=2)
        acc = hist['acc'][-1]
        val_table[lr]["SGD"] = acc
        if acc > best_acc["SGD"]: best_acc["SGD"], best_lrs["SGD"] = acc, lr
            
        # 2. Honnête
        set_seed(42)
        m = SimpleCNN()
        opt = HonestFractionalMomentum(m.parameters(), lr=lr, alpha=0.5, history_size=20)
        hist, _, _ = train_and_evaluate("Honnête", opt, m, trainset, valset, seed=42, epochs=2)
        acc = hist['acc'][-1]
        val_table[lr]["Honnête"] = acc
        if acc > best_acc["Honnête"]: best_acc["Honnête"], best_lrs["Honnête"] = acc, lr
            
        # 3. Rapide
        set_seed(42)
        m = SimpleCNN()
        betas, coeffs = fit_fast_to_honest(alpha=0.5, history_size=20, K=4)
        opt = FastFractionalMomentum(m.parameters(), lr=lr, betas=betas, coeffs=coeffs)
        hist, _, _ = train_and_evaluate("Rapide", opt, m, trainset, valset, seed=42, epochs=2)
        acc = hist['acc'][-1]
        val_table[lr]["Rapide"] = acc
        if acc > best_acc["Rapide"]: best_acc["Rapide"], best_lrs["Rapide"] = acc, lr

    print("\n=== ТАБЛИЦА ТОЧНОСТИ НА VALIDATION ===")
    print(f"{'LR':<8} | {'SGD':<10} | {'Honnête':<10} | {'Rapide':<10}")
    for lr in lrs_to_test:
        sgd_str = f"{val_table[lr]['SGD']:.2f}" if val_table[lr]['SGD'] > 10 else "Diverged"
        hon_str = f"{val_table[lr]['Honnête']:.2f}" if val_table[lr]['Honnête'] > 10 else "Diverged"
        rap_str = f"{val_table[lr]['Rapide']:.2f}" if val_table[lr]['Rapide'] > 10 else "Diverged"
        print(f"{lr:<8} | {sgd_str:<10} | {hon_str:<10} | {rap_str:<10}")

    return best_lrs

def run_sensitivity_analysis(trainset, valset):
    print("\n=== ТЕСТЫ ЧУВСТВИТЕЛЬНОСТИ ===")
    
    # 1. Зависимость от Alpha
    alphas = [0.2, 0.5, 0.8]
    print("\nТочность от Alpha (N=20, K=4, LR=0.01):")
    for a in alphas:
        set_seed(42)
        m = SimpleCNN()
        opt = HonestFractionalMomentum(m.parameters(), lr=0.01, alpha=a, history_size=20)
        hist, _, _ = train_and_evaluate("Hon", opt, m, trainset, valset, seed=42, epochs=2)
        print(f"Alpha={a}: {hist['acc'][-1]:.2f}%")

    # 2. Зависимость от K (для быстрого)
    ks = [2, 4, 8]
    print("\nТочность от K (alpha=0.5, N=20, LR=0.01):")
    for k in ks:
        set_seed(42)
        m = SimpleCNN()
        betas, coeffs = fit_fast_to_honest(alpha=0.5, history_size=20, K=k)
        opt = FastFractionalMomentum(m.parameters(), lr=0.01, betas=betas, coeffs=coeffs)
        hist, _, _ = train_and_evaluate("Fast", opt, m, trainset, valset, seed=42, epochs=2)
        print(f"K={k}: {hist['acc'][-1]:.2f}%")

    # 3. Время и память от N (для эталона)
    ns = [10, 20, 50]
    print("\nВремя и память от N (alpha=0.5, LR=0.01):")
    for n in ns:
        set_seed(42)
        m = SimpleCNN()
        opt = HonestFractionalMomentum(m.parameters(), lr=0.01, alpha=0.5, history_size=n)
        _, mem, step_time = train_and_evaluate("Hon", opt, m, trainset, valset, seed=42, epochs=1)
        print(f"N={n}: Время step()={step_time:.3f}s | Память={mem:.2f}MB")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='MNIST', help='MNIST or CIFAR10')
    parser.add_argument('--epochs', type=int, default=3, help='Epochs for final runs')
    args = parser.parse_args()

    if not os.path.exists('results'):
        os.makedirs('results')

    trainset, valset, testset = get_data_loaders(args.dataset)
    
    # 1. Подбор LR и таблица
    best_lrs = run_experiment_phase1(trainset, valset)
    print(f"\nЛучшие LR: {best_lrs}")

    # 2. Тесты чувствительности
    run_sensitivity_analysis(trainset, valset)

    # 3. Финальные прогоны на Test Set (Таблица по каждому сиду)
    print("\n=== ФИНАЛЬНЫЕ ПРОГОНЫ (Детальная таблица) ===")
    print(f"{'Run':<5} | {'Method':<10} | {'Seed':<6} | {'LR':<8} | {'Acc (%)':<10} | {'Memory (MB)'}")
    print("-" * 65)
    
    comparison_data = {k: [] for k in best_lrs.keys()}
    
    for run in range(3):
        current_seed = 42 + run
        set_seed(current_seed)
        base_model = SimpleCNN()
        
        for name in ["SGD", "Honnête", "Rapide"]:
            m = copy.deepcopy(base_model)
            
            if name == "SGD":
                opt = optim.SGD(m.parameters(), lr=best_lrs[name], momentum=0.9)
            elif name == "Honnête":
                opt = HonestFractionalMomentum(m.parameters(), lr=best_lrs[name], alpha=0.5, history_size=20)
            else:
                betas, coeffs = fit_fast_to_honest(alpha=0.5, history_size=20, K=4)
                opt = FastFractionalMomentum(m.parameters(), lr=best_lrs[name], betas=betas, coeffs=coeffs)
                
            hist, mem, step_time = train_and_evaluate(name, opt, m, trainset, testset, seed=current_seed, epochs=args.epochs)
            acc = hist['acc'][-1]
            comparison_data[name].append(acc)
            print(f"{run+1:<5} | {name:<10} | {current_seed:<6} | {best_lrs[name]:<8} | {acc:.2f}       | {mem:.2f}")

    # 4. Сохранение графиков
    plot_kernels_with_tail(alpha=0.5, N=20, K=4, save_path='results/kernels.png')
    
    # Сохраняем comparison.png
    plt.figure()
    for name, accs in comparison_data.items():
        plt.plot(range(1, 4), accs, marker='o', label=name)
    plt.title("Test Accuracy per Seed")
    plt.xlabel("Run")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.savefig('results/comparison.png')
    plt.close()
    print("\nГрафики сохранены в results/")

def plot_kernels_with_tail(alpha, N, K, save_path='results/kernels.png'):
    """График ядра с учетом хвоста (до lag=100)"""
    max_lag = 100
    w_honest = [1.0]
    for k in range(1, N + 1):
        w_honest.append(w_honest[-1] * (k - 1 + alpha) / k)
    w_honest = np.array(w_honest)
    w_honest = w_honest / w_honest.sum()
    
    # Нули после N
    w_honest_padded = np.zeros(max_lag + 1)
    w_honest_padded[:N+1] = w_honest

    betas, coeffs = fit_fast_to_honest(alpha, N, K, max_lag=max_lag)
    w_fast = np.zeros(max_lag + 1)
    for b, c in zip(betas, coeffs):
        for k in range(max_lag + 1):
            w_fast[k] += c * (1 - b) * (b ** k)
            
    plt.figure(figsize=(10, 5))
    plt.plot(w_honest_padded[:max_lag+1], label="Honnête (N=20, обрыв)", marker='o', linestyle='--')
    plt.plot(w_fast[:max_lag+1], label=f"Rapide (K={K}, хвост)", marker='x')
    plt.title(f"Ядра с учетом хвоста (Сумма Rapide: {w_fast.sum():.4f})")
    plt.xlabel("Лаг (k)")
    plt.ylabel("Вес")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()

if __name__ == "__main__":
    main()