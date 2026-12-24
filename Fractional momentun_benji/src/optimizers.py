import math
from collections import deque

import numpy as np
import torch
from torch.optim.optimizer import Optimizer


class HonestFractionalMomentum(Optimizer):
    def __init__(self, params, lr=0.01, alpha=0.5, history_size=20):
        defaults = dict(lr=lr, alpha=alpha, history_size=history_size)
        super(HonestFractionalMomentum, self).__init__(params, defaults)

    def _get_fractional_integral_weights(self, alpha, k_max):
        w = [1.0]
        for k in range(1, k_max + 1):
            w.append(w[-1] * (k - 1 + alpha) / k)
        w_tensor = torch.tensor(w, dtype=torch.float32)
        return w_tensor / w_tensor.sum()

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        with torch.no_grad():
            for group in self.param_groups:
                lr = group['lr']
                if 'coeffs' not in group:
                    group['coeffs'] = self._get_fractional_integral_weights(
                        group['alpha'], group['history_size']
                    )

                for p in group['params']:
                    if p.grad is None:
                        continue

                    grad = p.grad
                    state = self.state[p]

                    if len(state) == 0:
                        state['history'] = deque(maxlen=group['history_size'] + 1)

                    state['history'].appendleft(grad.clone())

                    update = torch.zeros_like(p)
                    coeffs = group['coeffs'].to(p.device)

                    for i, g_old in enumerate(state['history']):
                        update.add_(g_old, alpha=coeffs[i])

                    p.add_(update, alpha=-lr)

        return loss


class FastFractionalMomentum(Optimizer):
    def __init__(self, params, lr=0.01, betas=(0.9, 0.99, 0.999), coeffs=(0.5, 0.3, 0.2)):
        defaults = dict(lr=lr, betas=betas, coeffs=coeffs)
        super(FastFractionalMomentum, self).__init__(params, defaults)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        with torch.no_grad():
            for group in self.param_groups:
                lr = group['lr']
                betas = group['betas']
                coeffs = group['coeffs']

                for p in group['params']:
                    if p.grad is None:
                        continue

                    grad = p.grad
                    state = self.state[p]

                    if len(state) == 0:
                        state['buffers'] = [torch.zeros_like(p) for _ in betas]

                    for i, (buf, beta) in enumerate(zip(state['buffers'], betas)):
                        buf.mul_(beta).add_(grad, alpha=1 - beta)

                    update = torch.zeros_like(p)
                    for buf, coeff in zip(state['buffers'], coeffs):
                        update.add_(buf, alpha=coeff)

                    p.add_(update, alpha=-lr)

        return loss


def fit_fast_to_honest(alpha, history_size, K=4, max_lag=100):
    """
    Approximate the fractional integral kernel (truncated at history_size)
    by a sum of K exponential kernels, fitting up to max_lag to include the tail.
    """
    w = [1.0]
    for k in range(1, history_size + 1):
        w.append(w[-1] * (k - 1 + alpha) / k)
    w = np.array(w, dtype=np.float64)
    w = w / w.sum()

    target = np.zeros(max_lag + 1, dtype=np.float64)
    target[:len(w)] = w

    betas = np.linspace(0.5, 0.99, K)
    A = np.zeros((max_lag + 1, K), dtype=np.float64)
    for j, beta in enumerate(betas):
        for k in range(max_lag + 1):
            A[k, j] = (1.0 - beta) * (beta ** k)

    coeffs, _, _, _ = np.linalg.lstsq(A, target, rcond=None)
    return tuple(betas), tuple(coeffs)
