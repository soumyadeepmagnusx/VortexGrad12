"""Optimizers for VortexGrad: SGD, AdamW, Lion, and Muon (Newton-Schulz orthogonalized)."""

from __future__ import annotations

from typing import Iterable
import numpy as np

from .tensor import Tensor


def zeropower_via_newtonschulz5(G: np.ndarray, steps: int = 5) -> np.ndarray:
    """Orthogonalize a 2D gradient matrix via 5 quintic Newton-Schulz iterations.

    Approximates the polar factor U @ V.T of G = U @ S @ V.T without computing an SVD.
    """
    if G.ndim != 2:
        raise ValueError(f"Expected 2D matrix for Newton-Schulz, got shape {G.shape}.")

    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.astype(np.float64, copy=True)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T

    norm = float(np.linalg.norm(X))
    if norm < 1e-12:
        return np.zeros_like(G)
    X /= norm

    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.T
    return X.astype(G.dtype, copy=False)


class Optimizer:
    """Base optimizer tracking trainable Tensors."""

    def __init__(self, params: Iterable[Tensor]) -> None:
        self.params: list[Tensor] = [p for p in params if p.requires_grad]

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()

    def step(self) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastic Gradient Descent with optional classical/Nesterov momentum and weight decay."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-2,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
    ) -> None:
        super().__init__(params)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.nesterov = nesterov
        self._buf: dict[int, np.ndarray] = {}

    def step(self) -> None:
        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad
            if self.weight_decay != 0.0:
                g = g + self.weight_decay * p.data
            if self.momentum != 0.0:
                pid = id(p)
                buf = self._buf.get(pid)
                if buf is None:
                    buf = np.array(g, copy=True)
                else:
                    buf = self.momentum * buf + g
                self._buf[pid] = buf
                update = g + self.momentum * buf if self.nesterov else buf
            else:
                update = g
            p.data -= self.lr * update


class AdamW(Optimizer):
    """Adam with decoupled weight decay."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        super().__init__(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self._t = 0
        self._m: dict[int, np.ndarray] = {}
        self._v: dict[int, np.ndarray] = {}

    def step(self) -> None:
        self._t += 1
        bc1 = 1.0 - self.beta1 ** self._t
        bc2 = 1.0 - self.beta2 ** self._t

        for p in self.params:
            if p.grad is None:
                continue
            if self.weight_decay != 0.0:
                p.data *= 1.0 - self.lr * self.weight_decay
            pid = id(p)
            g = p.grad
            m = self._m.get(pid)
            v = self._v.get(pid)
            if m is None:
                m = np.zeros_like(p.data)
                v = np.zeros_like(p.data)
            m = self.beta1 * m + (1.0 - self.beta1) * g
            v = self.beta2 * v + (1.0 - self.beta2) * (g * g)
            self._m[pid] = m
            self._v[pid] = v

            m_hat = m / bc1
            v_hat = v / bc2
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class Lion(Optimizer):
    """EvoLved Sign Momentum optimizer (Chen et al., 2023)."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 1e-2,
    ) -> None:
        super().__init__(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.weight_decay = weight_decay
        self._m: dict[int, np.ndarray] = {}

    def step(self) -> None:
        for p in self.params:
            if p.grad is None:
                continue
            if self.weight_decay != 0.0:
                p.data *= 1.0 - self.lr * self.weight_decay
            pid = id(p)
            g = p.grad
            m = self._m.get(pid)
            if m is None:
                m = np.zeros_like(p.data)
            update = self.beta1 * m + (1.0 - self.beta1) * g
            p.data -= self.lr * np.sign(update)
            self._m[pid] = self.beta2 * m + (1.0 - self.beta2) * g


class Muon(Optimizer):
    """MomentUm Orthogonalized by Newton-schulz (Jordan et al., 2024/2025).

    Applies orthogonalized Nesterov momentum to 2D weight matrices and falls back
    to an auxiliary AdamW step for 1D biases and vector parameters.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 2e-2,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
        adamw_lr: float = 3e-3,
        adamw_betas: tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
    ) -> None:
        all_params = [p for p in params if p.requires_grad]
        super().__init__(all_params)
        self.matrix_params = [p for p in all_params if p.ndim == 2]
        self.vector_params = [p for p in all_params if p.ndim != 2]
        self.lr = lr
        self.momentum = momentum
        self.nesterov = nesterov
        self.ns_steps = ns_steps
        self.weight_decay = weight_decay
        self._buf: dict[int, np.ndarray] = {}
        self._aux_adamw = (
            AdamW(
                self.vector_params,
                lr=adamw_lr,
                betas=adamw_betas,
                eps=adamw_eps,
                weight_decay=weight_decay,
            )
            if self.vector_params
            else None
        )

    def step(self) -> None:
        for p in self.matrix_params:
            if p.grad is None:
                continue
            if self.weight_decay != 0.0:
                p.data *= 1.0 - self.lr * self.weight_decay
            pid = id(p)
            g = p.grad
            buf = self._buf.get(pid)
            if buf is None:
                buf = np.array(g, copy=True)
            else:
                buf = self.momentum * buf + g
            self._buf[pid] = buf

            update = g + self.momentum * buf if self.nesterov else buf
            ortho = zeropower_via_newtonschulz5(update, steps=self.ns_steps)
            rms_scale = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
            p.data -= self.lr * rms_scale * ortho

        if self._aux_adamw is not None:
            self._aux_adamw.step()


class RMSprop(Optimizer):
    """RMSprop optimizer with optional momentum and decoupled weight decay."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-2,
        alpha: float = 0.99,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum: float = 0.0,
    ) -> None:
        super().__init__(params)
        self.lr = lr
        self.alpha = alpha
        self.eps = eps
        self.weight_decay = weight_decay
        self.momentum = momentum
        self._sq: dict[int, np.ndarray] = {}
        self._buf: dict[int, np.ndarray] = {}

    def step(self) -> None:
        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad
            if self.weight_decay != 0.0:
                g = g + self.weight_decay * p.data
            pid = id(p)
            sq = self._sq.get(pid)
            sq = (1.0 - self.alpha) * (g * g) if sq is None else self.alpha * sq + (1.0 - self.alpha) * (g * g)
            self._sq[pid] = sq

            scaled = g / (np.sqrt(sq) + self.eps)
            if self.momentum > 0.0:
                buf = self._buf.get(pid)
                buf = scaled if buf is None else self.momentum * buf + scaled
                self._buf[pid] = buf
                p.data -= self.lr * buf
            else:
                p.data -= self.lr * scaled


class AdaGrad(Optimizer):
    """Adaptive Subgradient (AdaGrad) optimizer accumulating squared gradients."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-2,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params)
        self.lr = lr
        self.eps = eps
        self.weight_decay = weight_decay
        self._accum: dict[int, np.ndarray] = {}

    def step(self) -> None:
        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad
            if self.weight_decay != 0.0:
                g = g + self.weight_decay * p.data
            pid = id(p)
            acc = self._accum.get(pid)
            acc = (g * g) if acc is None else (acc + g * g)
            self._accum[pid] = acc
            p.data -= self.lr * g / (np.sqrt(acc) + self.eps)


def clip_grad_norm_(params: Iterable[Tensor], max_norm: float) -> float:
    """Clip global gradient L2 norm across `params` in-place; returns original norm."""
    if max_norm <= 0:
        raise ValueError("max_norm must be positive.")
    grads = [p.grad for p in params if p.requires_grad and p.grad is not None]
    if not grads:
        return 0.0
    total_norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads)))
    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-12)
        for g in grads:
            g *= scale
    return total_norm


class _BaseLRScheduler:
    """Shared LR scheduler plumbing supporting standard optimizers and Muon auxiliary AdamW."""

    def __init__(self, optimizer: Optimizer) -> None:
        self.optimizer = optimizer
        self.base_lr = float(getattr(optimizer, "lr"))
        self.aux_base_lr = (
            float(optimizer._aux_adamw.lr)
            if isinstance(optimizer, Muon) and optimizer._aux_adamw is not None
            else None
        )
        self.current_step = 0

    def _apply_factor(self, factor: float) -> float:
        new_lr = self.base_lr * factor
        setattr(self.optimizer, "lr", new_lr)
        if isinstance(self.optimizer, Muon) and self.optimizer._aux_adamw is not None and self.aux_base_lr is not None:
            self.optimizer._aux_adamw.lr = self.aux_base_lr * factor
        return new_lr


class CosineAnnealingLR(_BaseLRScheduler):
    """Cosine learning rate schedule."""

    def __init__(self, optimizer: Optimizer, total_steps: int, min_lr_ratio: float = 0.08) -> None:
        if total_steps < 1:
            raise ValueError("total_steps must be >= 1.")
        super().__init__(optimizer)
        self.total_steps = total_steps
        self.min_lr_ratio = min_lr_ratio

    def step(self) -> float:
        self.current_step = min(self.current_step + 1, self.total_steps)
        cos = 0.5 * (1.0 + float(np.cos(np.pi * self.current_step / self.total_steps)))
        factor = self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cos
        return self._apply_factor(factor)


class StepLR(_BaseLRScheduler):
    """Decay learning rate by `gamma` every `step_size` steps."""

    def __init__(self, optimizer: Optimizer, step_size: int, gamma: float = 0.5) -> None:
        if step_size < 1:
            raise ValueError("step_size must be >= 1.")
        super().__init__(optimizer)
        self.step_size = step_size
        self.gamma = gamma

    def step(self) -> float:
        self.current_step += 1
        exponent = self.current_step // self.step_size
        return self._apply_factor(self.gamma ** exponent)


class WarmupCosineLR(_BaseLRScheduler):
    """Linear warmup followed by cosine decay down to `min_lr_ratio * base_lr`."""

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr_ratio: float = 0.05,
    ) -> None:
        if total_steps < 1 or not (0 <= warmup_steps < total_steps):
            raise ValueError("Require 0 <= warmup_steps < total_steps and total_steps >= 1.")
        super().__init__(optimizer)
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr_ratio = min_lr_ratio

    def step(self) -> float:
        self.current_step = min(self.current_step + 1, self.total_steps)
        if self.warmup_steps > 0 and self.current_step <= self.warmup_steps:
            factor = float(self.current_step) / float(self.warmup_steps)
        else:
            progress = float(self.current_step - self.warmup_steps) / float(self.total_steps - self.warmup_steps)
            cos = 0.5 * (1.0 + float(np.cos(np.pi * progress)))
            factor = self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cos
        return self._apply_factor(factor)
