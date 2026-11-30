"""Minimal NumPy MLP + Adam for the DQN (PyTorch has no wheels for Python 3.13 on
Intel macOS). Architecture per methodology §07: Dense 128 → 64, ReLU, linear head
with one output per action. Gradients are verified against finite differences in
tests/test_agents.py.
"""

from __future__ import annotations

import numpy as np


class MLP:
    def __init__(self, sizes: list[int], seed: int = 0):
        rng = np.random.default_rng(seed)
        self.params = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            W = rng.normal(0.0, np.sqrt(2.0 / fan_in), (fan_in, fan_out))   # He init for ReLU
            self.params += [W, np.zeros(fan_out)]

    @property
    def n_layers(self) -> int:
        return len(self.params) // 2

    def forward(self, x: np.ndarray, keep: bool = False):
        acts = [x]
        h = x
        for i in range(self.n_layers):
            W, b = self.params[2 * i], self.params[2 * i + 1]
            z = h @ W + b
            h = np.maximum(z, 0.0) if i < self.n_layers - 1 else z
            acts.append(h)
        return (h, acts) if keep else h

    def backward(self, acts: list[np.ndarray], grad_out: np.ndarray) -> list[np.ndarray]:
        grads = [None] * len(self.params)
        g = grad_out
        for i in reversed(range(self.n_layers)):
            W = self.params[2 * i]
            h_in = acts[i]
            grads[2 * i] = h_in.T @ g
            grads[2 * i + 1] = g.sum(axis=0)
            if i > 0:
                g = (g @ W.T) * (acts[i] > 0)
        return grads

    def copy_from(self, other: "MLP") -> None:
        self.params = [p.copy() for p in other.params]

    def state(self) -> dict:
        return {f"p{i}": p for i, p in enumerate(self.params)}

    def load(self, state: dict) -> None:
        self.params = [state[f"p{i}"] for i in range(len(state))]


class Adam:
    def __init__(self, params: list[np.ndarray], lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8,
                 clip_norm: float | None = 10.0):
        self.lr, self.b1, self.b2, self.eps, self.clip = lr, betas[0], betas[1], eps, clip_norm
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params: list[np.ndarray], grads: list[np.ndarray]) -> None:
        if self.clip is not None:
            norm = np.sqrt(sum(float((g * g).sum()) for g in grads))
            if norm > self.clip:
                grads = [g * (self.clip / norm) for g in grads]
        self.t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)


def huber_grad(err: np.ndarray, delta: float = 1.0) -> tuple[float, np.ndarray]:
    """Mean Huber loss and its gradient w.r.t. the prediction (err = pred − target)."""
    a = np.abs(err)
    loss = np.where(a <= delta, 0.5 * err ** 2, delta * (a - 0.5 * delta)).mean()
    grad = np.clip(err, -delta, delta) / err.size
    return float(loss), grad
