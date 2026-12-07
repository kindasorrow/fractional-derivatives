import torch
import torch.optim as optim
import numpy as np
import os
import matplotlib.pyplot as plt
from src.models import SimpleCNN
from src.data import get_data_loaders
from src.train import train_and_evaluate, plot_kernels
from src.optimizers import HonestFractionalMomentum, FastFractionalMomentum, fit_fast_to_honest
import copy

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

if __name__ == "__main__":
    EPOCHS_SEARCH = 2
    EPOCHS_FINAL = 3
    RUNS = 3
    DATASET = 'MNIST'
    ALPHA = 0.5
    N = 20
    K = 4

    os.makedirs('results', exist_ok=True)
    
    print("Загрузка данных...")
    trainset, valset, testset = get_data_loaders(DATASET)
    
    # --- ЭТАП 1: ПОДБОР LEARNING RATE (ТОЛЬКО НА VALSET) ---
    print("\n=== ЭТАП 1: Подбор оптимального LR на validation set ===")
    lrs_to_test = [0.001, 0.005, 0.01, 0.05]
    
    best_lrs = {"SGD": 0.01, "Honnête": 0.01, "Rapide": 0.01}
    best_acc = {"SGD": 0, "Honnête": 0, "Rapide": 0}
    
    for lr in lrs_to_test:
        print(f"Тестируем LR = {lr}")
        
        # ФИКСИРУЕМ SEED ДО СОЗДАНИЯ МОДЕЛИ
        set_seed(42)
        
        # 1. SGD
        m_sgd = SimpleCNN(in_channels=1 if DATASET == 'MNIST' else 3)
        opt_sgd = optim.SGD(m_sgd.parameters(), lr=lr, momentum=0.9)
        hist, _ = train_and_evaluate("SGD", opt_sgd, m_sgd, trainset, valset, seed=42, epochs=EPOCHS_SEARCH)
        if hist['acc'][-1] > best_acc["SGD"]:
            best_acc["SGD"] = hist['acc'][-1]
            best_lrs["SGD"] = lr
            
        # 2. Honnête
        set_seed(42) # Обязательно фиксируем seed перед новой моделью
        m_honest = SimpleCNN(in_channels=1 if DATASET == 'MNIST' else 3)
        opt_honest = HonestFractionalMomentum(m_honest.parameters(), lr=lr, alpha=ALPHA, history_size=N)
        hist, _ = train_and_evaluate("Honnête", opt_honest, m_honest, trainset, valset, seed=42, epochs=EPOCHS_SEARCH)
        if hist['acc'][-1] > best_acc["Honnête"]:
            best_acc["Honnête"] = hist['acc'][-1]
            best_lrs["Honnête"] = lr
            
        # 3. Rapide
        set_seed(42)
        m_fast = SimpleCNN(in_channels=1 if DATASET == 'MNIST' else 3)
        betas, coeffs = fit_fast_to_honest(ALPHA, N, K)
        opt_fast = FastFractionalMomentum(m_fast.parameters(), lr=lr, betas=betas, coeffs=coeffs)
        hist, _ = train_and_evaluate("Rapide", opt_fast, m_fast, trainset, valset, seed=42, epochs=EPOCHS_SEARCH)
        if hist['acc'][-1] > best_acc["Rapide"]:
            best_acc["Rapide"] = hist['acc'][-1]
            best_lrs["Rapide"] = lr

    print(f"\nЛучшие LR для каждого метода: {best_lrs}")

    # --- ЭТАП 2: ФИНАЛЬНОЕ СРАВНЕНИЕ (НА TESTSET) ---
    print("\n=== ЭТАП 2: Финальное сравнение (3 Seed'а, test set) ===")
    results = {k: {"acc": [], "mem": []} for k in best_lrs.keys()}

    for run in range(RUNS):
        current_seed = 42 + run
        print(f"--- Run {run+1}/{RUNS} (Seed: {current_seed}) ---")
        
        # Создаем базовую модель ВНУТРИ цикла ПОСЛЕ set_seed
        set_seed(current_seed)
        base_model = SimpleCNN(in_channels=1 if DATASET == 'MNIST' else 3)
        
        # Копируем с одинаковыми весами для трех методов
        model_sgd = copy.deepcopy(base_model)
        opt_sgd = optim.SGD(model_sgd.parameters(), lr=best_lrs["SGD"], momentum=0.9)
        hist_sgd, mem_sgd = train_and_evaluate("SGD", opt_sgd, model_sgd, trainset, testset, seed=current_seed, epochs=EPOCHS_FINAL)
        results["SGD"]["acc"].append(hist_sgd['acc'][-1])
        results["SGD"]["mem"].append(mem_sgd)
        
        model_honest = copy.deepcopy(base_model)
        opt_honest = HonestFractionalMomentum(model_honest.parameters(), lr=best_lrs["Honnête"], alpha=ALPHA, history_size=N)
        hist_honest, mem_honest = train_and_evaluate("Honnête", opt_honest, model_honest, trainset, testset, seed=current_seed, epochs=EPOCHS_FINAL)
        results["Honnête"]["acc"].append(hist_honest['acc'][-1])
        results["Honnête"]["mem"].append(mem_honest)
        
        model_fast = copy.deepcopy(base_model)
        opt_fast = FastFractionalMomentum(model_fast.parameters(), lr=best_lrs["Rapide"], betas=betas, coeffs=coeffs)
        hist_fast, mem_fast = train_and_evaluate("Rapide", opt_fast, model_fast, trainset, testset, seed=current_seed, epochs=EPOCHS_FINAL)
        results["Rapide"]["acc"].append(hist_fast['acc'][-1])
        results["Rapide"]["mem"].append(mem_fast)

    # --- ВЫВОД РЕЗУЛЬТАТОВ ---
    print("\n" + "="*65)
    print(" ФИНАЛЬНЫЕ РЕЗУЛЬТАТЫ (Среднее ± Разброс на TEST SET)")
    print("="*65)
    print(f"{'Метод':<15} | {'Best LR':<8} | {'Accuracy (%)':<20} | {'Память (MB)'}")
    print("-" * 65)
    for name, data in results.items():
        acc_mean = np.mean(data['acc'])
        acc_std = np.std(data['acc'])
        mem_mean = np.mean(data['mem'])
        print(f"{name:<15} | {best_lrs[name]:<8} | {acc_mean:.2f} ± {acc_std:.2f}       | {mem_mean:.2f} MB")
    print("="*65)
    
    print("\nСохранение графика ядер...")
    plot_kernels(ALPHA, N, K, save_path='results/kernels.png')
    print("График сохранен в results/kernels.png")