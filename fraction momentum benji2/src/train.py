import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import time
import numpy as np
import os
import matplotlib.pyplot as plt

def get_optimizer_memory(optimizer):
    total_bytes = 0
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                total_bytes += v.element_size() * v.nelement()
            elif isinstance(v, list) or isinstance(v, tuple):
                for item in v:
                    if isinstance(item, torch.Tensor):
                        total_bytes += item.element_size() * item.nelement()
            elif type(v).__name__ == 'deque':
                for item in v:
                    if isinstance(item, torch.Tensor):
                        total_bytes += item.element_size() * item.nelement()
    return total_bytes / (1024 ** 2)

def train_and_evaluate(optimizer_name, optimizer, model, trainset, eval_set, seed, epochs=3, batch_size=64):
    criterion = nn.CrossEntropyLoss()
    history = {'loss': [], 'acc': []}
    
    torch.manual_seed(seed)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
    evalloader = DataLoader(eval_set, batch_size=batch_size, shuffle=False)
    
    step_time = 0.0  # ФИКС: замер времени step()
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for inputs, labels in trainloader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Замеряем только шаг оптимизатора
            t0 = time.perf_counter()
            optimizer.step()
            step_time += time.perf_counter() - t0
            
            running_loss += loss.item()
        
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in evalloader:
                outputs = model(images)
                predicted = outputs.argmax(dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        acc = 100 * correct / total
        avg_loss = running_loss / len(trainloader)
        history['loss'].append(avg_loss)
        history['acc'].append(acc)
        
    mem = get_optimizer_memory(optimizer)
    return history, mem, step_time