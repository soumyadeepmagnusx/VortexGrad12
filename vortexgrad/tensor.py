"""Minimal, readable reverse-mode Tensor autograd engine built on NumPy."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterable, Iterator, Sequence
import numpy as np

ArrayLike = np.ndarray | float | int | Sequence[float] | Sequence[Sequence[float]]

_grad_enabled: bool = True


@contextmanager
def no_grad() -> Iterator[None]:
    """Disable gradient graph construction inside the wrapped block."""
    global _grad_enabled
    prev = _grad_enabled
    _grad_enabled = False
    try:
        yield
    finally:
        _grad_enabled = prev


def is_grad_enabled() -> bool:
    """Return True if autograd graph tracking is currently active."""
    return _grad_enabled


def _unbroadcast(grad: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    """Sum out broadcasted axes so `grad` matches `target_shape`."""
    if grad.shape == target_shape:
        return grad
    while grad.ndim > len(target_shape):
        grad = grad.sum(axis=0)
    for axis, dim in enumerate(target_shape):
        if dim == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


def _ensure_tensor(val: Tensor | ArrayLike, dtype: np.dtype = np.dtype(np.float64)) -> Tensor:
    if isinstance(val, Tensor):
        return val
    return Tensor(val, requires_grad=False, dtype=dtype)


class Tensor:
    """N-dimensional array supporting reverse-mode automatic differentiation."""

    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        *,
        dtype: np.dtype | type = np.float64,
        _children: tuple[Tensor, ...] = (),
        _op: str = "leaf",
        label: str = "",
    ) -> None:
        arr = data if isinstance(data, np.ndarray) else np.asarray(data, dtype=dtype)
        if arr.dtype != np.dtype(dtype) and np.issubdtype(arr.dtype, np.number):
            arr = arr.astype(dtype, copy=False)
        self.data: np.ndarray = arr
        self.requires_grad: bool = bool(requires_grad and _grad_enabled)
        self.grad: np.ndarray | None = None
        self._backward = lambda: None
        self._prev: tuple[Tensor, ...] = _children if self.requires_grad else ()
        self._op: str = _op
        self.label: str = label

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    @property
    def T(self) -> Tensor:
        return self.transpose()

    def __repr__(self) -> str:
        name = f" '{self.label}'" if self.label else ""
        return f"Tensor(shape={self.shape}, op={self._op}{name}, requires_grad={self.requires_grad})"

    def item(self) -> float:
        return float(self.data.item())

    def numpy(self) -> np.ndarray:
        return self.data.copy()

    def detach(self) -> Tensor:
        return Tensor(self.data.copy(), requires_grad=False, dtype=self.data.dtype, label=self.label)

    def zero_grad(self) -> None:
        self.grad = None

    def _accumulate_grad(self, grad: np.ndarray) -> None:
        if not self.requires_grad:
            return
        if self.grad is None:
            self.grad = np.array(grad, dtype=self.data.dtype, copy=True)
        else:
            self.grad += grad

    def backward(self, grad: ArrayLike | None = None) -> None:
        """Run reverse-mode autodiff from this tensor back to all leaf parameters."""
        if not self.requires_grad:
            raise RuntimeError("Cannot call backward() on a Tensor with requires_grad=False.")
        if grad is None:
            if self.size != 1:
                raise RuntimeError("grad must be explicitly provided for non-scalar Tensors.")
            init_grad = np.ones_like(self.data)
        else:
            init_grad = np.asarray(grad, dtype=self.data.dtype)
            if init_grad.shape != self.shape:
                raise ValueError(f"Expected grad shape {self.shape}, got {init_grad.shape}.")

        topo: list[Tensor] = []
        visited: set[int] = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            nid = id(node)
            if nid in visited:
                continue
            if expanded:
                visited.add(nid)
                topo.append(node)
            else:
                stack.append((node, True))
                for child in node._prev:
                    if id(child) not in visited:
                        stack.append((child, False))

        self._accumulate_grad(init_grad)
        for node in reversed(topo):
            if node.grad is not None:
                node._backward()

    # --- Binary Arithmetic ---

    def __add__(self, other: Tensor | ArrayLike) -> Tensor:
        rhs = _ensure_tensor(other, self.data.dtype)
        out = Tensor(self.data + rhs.data, self.requires_grad or rhs.requires_grad, dtype=self.data.dtype, _children=(self, rhs), _op="add")

        def _backward() -> None:
            assert out.grad is not None
            self._accumulate_grad(_unbroadcast(out.grad, self.shape))
            rhs._accumulate_grad(_unbroadcast(out.grad, rhs.shape))

        out._backward = _backward
        return out

    def __radd__(self, other: ArrayLike) -> Tensor:
        return _ensure_tensor(other, self.data.dtype) + self

    def __sub__(self, other: Tensor | ArrayLike) -> Tensor:
        rhs = _ensure_tensor(other, self.data.dtype)
        out = Tensor(self.data - rhs.data, self.requires_grad or rhs.requires_grad, dtype=self.data.dtype, _children=(self, rhs), _op="sub")

        def _backward() -> None:
            assert out.grad is not None
            self._accumulate_grad(_unbroadcast(out.grad, self.shape))
            rhs._accumulate_grad(_unbroadcast(-out.grad, rhs.shape))

        out._backward = _backward
        return out

    def __rsub__(self, other: ArrayLike) -> Tensor:
        return _ensure_tensor(other, self.data.dtype) - self

    def __neg__(self) -> Tensor:
        out = Tensor(-self.data, self.requires_grad, dtype=self.data.dtype, _children=(self,), _op="neg")

        def _backward() -> None:
            assert out.grad is not None
            self._accumulate_grad(-out.grad)

        out._backward = _backward
        return out

    def __mul__(self, other: Tensor | ArrayLike) -> Tensor:
        rhs = _ensure_tensor(other, self.data.dtype)
        out = Tensor(self.data * rhs.data, self.requires_grad or rhs.requires_grad, dtype=self.data.dtype, _children=(self, rhs), _op="mul")

        def _backward() -> None:
            assert out.grad is not None
            self._accumulate_grad(_unbroadcast(out.grad * rhs.data, self.shape))
            rhs._accumulate_grad(_unbroadcast(out.grad * self.data, rhs.shape))

        out._backward = _backward
        return out

    def __rmul__(self, other: ArrayLike) -> Tensor:
        return _ensure_tensor(other, self.data.dtype) * self

    def __truediv__(self, other: Tensor | ArrayLike) -> Tensor:
        rhs = _ensure_tensor(other, self.data.dtype)
        out = Tensor(self.data / rhs.data, self.requires_grad or rhs.requires_grad, dtype=self.data.dtype, _children=(self, rhs), _op="div")

        def _backward() -> None:
            assert out.grad is not None
            self._accumulate_grad(_unbroadcast(out.grad / rhs.data, self.shape))
            rhs._accumulate_grad(_unbroadcast(-out.grad * self.data / (rhs.data * rhs.data), rhs.shape))

        out._backward = _backward
        return out

    def __rtruediv__(self, other: ArrayLike) -> Tensor:
        return _ensure_tensor(other, self.data.dtype) / self

    def __pow__(self, power: int | float | Tensor) -> Tensor:
        if isinstance(power, Tensor):
            out = Tensor(self.data ** power.data, self.requires_grad or power.requires_grad, dtype=self.data.dtype, _children=(self, power), _op="pow")

            def _backward() -> None:
                assert out.grad is not None
                if self.requires_grad:
                    grad_base = power.data * (self.data ** (power.data - 1.0))
                    self._accumulate_grad(_unbroadcast(out.grad * grad_base, self.shape))
                if power.requires_grad:
                    safe_base = np.where(self.data > 0, self.data, 1.0)
                    grad_exp = np.where(self.data > 0, out.data * np.log(safe_base), 0.0)
                    power._accumulate_grad(_unbroadcast(out.grad * grad_exp, power.shape))

            out._backward = _backward
            return out

        p = float(power)
        out = Tensor(self.data ** p, self.requires_grad, dtype=self.data.dtype, _children=(self,), _op="pow")

        def _backward() -> None:
            assert out.grad is not None
            if p == 0.0:
                self._accumulate_grad(np.zeros_like(self.data))
            else:
                self._accumulate_grad(out.grad * (p * (self.data ** (p - 1.0))))

        out._backward = _backward
        return out

    # --- Matrix Multiplication ---

    def __matmul__(self, other: Tensor | ArrayLike) -> Tensor:
        rhs = _ensure_tensor(other, self.data.dtype)
        out = Tensor(self.data @ rhs.data, self.requires_grad or rhs.requires_grad, dtype=self.data.dtype, _children=(self, rhs), _op="matmul")

        def _backward() -> None:
            assert out.grad is not None
            a, b, g = self.data, rhs.data, out.grad
            if a.ndim == 1 and b.ndim == 1:
                self._accumulate_grad(g * b)
                rhs._accumulate_grad(g * a)
            elif a.ndim == 1:
                g2 = np.expand_dims(g, axis=-2)
                self._accumulate_grad(_unbroadcast((g2 @ np.swapaxes(b, -1, -2)).squeeze(-2), self.shape))
                rhs._accumulate_grad(_unbroadcast(a[None, :].T @ g2, rhs.shape))
            elif b.ndim == 1:
                g2 = np.expand_dims(g, axis=-1)
                self._accumulate_grad(_unbroadcast(g2 @ b[None, :], self.shape))
                rhs._accumulate_grad(_unbroadcast((np.swapaxes(a, -1, -2) @ g2).squeeze(-1), rhs.shape))
            else:
                self._accumulate_grad(_unbroadcast(g @ np.swapaxes(b, -1, -2), self.shape))
                rhs._accumulate_grad(_unbroadcast(np.swapaxes(a, -1, -2) @ g, rhs.shape))

        out._backward = _backward
        return out

    def __rmatmul__(self, other: ArrayLike) -> Tensor:
        return _ensure_tensor(other, self.data.dtype) @ self

    # --- Shape & Indexing ---

    def reshape(self, *shape: int | tuple[int, ...]) -> Tensor:
        target = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        out = Tensor(self.data.reshape(target), self.requires_grad, dtype=self.data.dtype, _children=(self,), _op="reshape")

        def _backward() -> None:
            assert out.grad is not None
            self._accumulate_grad(out.grad.reshape(self.shape))

        out._backward = _backward
        return out

    def transpose(self, *axes: int | tuple[int, ...]) -> Tensor:
        if not axes:
            perm: tuple[int, ...] | None = None
            data = self.data.T
        else:
            raw = axes[0] if len(axes) == 1 and isinstance(axes[0], (tuple, list)) else axes
            perm = tuple(int(a) for a in raw)
            data = self.data.transpose(perm)
        out = Tensor(data, self.requires_grad, dtype=self.data.dtype, _children=(self,), _op="transpose")

        def _backward() -> None:
            assert out.grad is not None
            if perm is None:
                self._accumulate_grad(out.grad.T)
            else:
                inv = tuple(int(x) for x in np.argsort(perm))
                self._accumulate_grad(out.grad.transpose(inv))

        out._backward = _backward
        return out

    def __getitem__(self, idx) -> Tensor:
        out = Tensor(self.data[idx], self.requires_grad, dtype=self.data.dtype, _children=(self,), _op="slice")

        def _backward() -> None:
            assert out.grad is not None
            grad = np.zeros_like(self.data)
            np.add.at(grad, idx, out.grad)
            self._accumulate_grad(grad)

        out._backward = _backward
        return out

    # --- Reductions ---

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), self.requires_grad, dtype=self.data.dtype, _children=(self,), _op="sum")

        def _backward() -> None:
            assert out.grad is not None
            g = out.grad
            if axis is not None and not keepdims:
                axes = (axis,) if isinstance(axis, int) else tuple(axis)
                axes = tuple(a % self.ndim for a in axes)
                g = np.expand_dims(g, axis=axes)
            self._accumulate_grad(np.broadcast_to(g, self.shape).copy())

        out._backward = _backward
        return out

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        if axis is None:
            denom = float(self.size)
        else:
            axes = (axis,) if isinstance(axis, int) else tuple(axis)
            denom = float(np.prod([self.shape[a % self.ndim] for a in axes]))
        return self.sum(axis=axis, keepdims=keepdims) / denom

    # --- Activations & Elementary Math ---

    def exp(self) -> Tensor:
        out = Tensor(np.exp(self.data), self.requires_grad, dtype=self.data.dtype, _children=(self,), _op="exp")

        def _backward() -> None:
            assert out.grad is not None
            self._accumulate_grad(out.data * out.grad)

        out._backward = _backward
        return out

    def log(self) -> Tensor:
        out = Tensor(np.log(self.data), self.requires_grad, dtype=self.data.dtype, _children=(self,), _op="log")

        def _backward() -> None:
            assert out.grad is not None
            self._accumulate_grad(out.grad / self.data)

        out._backward = _backward
        return out

    def sqrt(self) -> Tensor:
        out = Tensor(np.sqrt(self.data), self.requires_grad, dtype=self.data.dtype, _children=(self,), _op="sqrt")

        def _backward() -> None:
            assert out.grad is not None
            self._accumulate_grad(out.grad / (2.0 * out.data))

        out._backward = _backward
        return out

    def sin(self) -> Tensor:
        out = Tensor(np.sin(self.data), self.requires_grad, dtype=self.data.dtype, _children=(self,), _op="sin")

        def _backward() -> None:
            assert out.grad is not None
            self._accumulate_grad(np.cos(self.data) * out.grad)

        out._backward = _backward
        return out

    def cos(self) -> Tensor:
        out = Tensor(np.cos(self.data), self.requires_grad, dtype=self.data.dtype, _children=(self,), _op="cos")

        def _backward() -> None:
            assert out.grad is not None
            self._accumulate_grad(-np.sin(self.data) * out.grad)

        out._backward = _backward
        return out

    def tanh(self) -> Tensor:
        t = np.tanh(self.data)
        out = Tensor(t, self.requires_grad, dtype=self.data.dtype, _children=(self,), _op="tanh")

        def _backward() -> None:
            assert out.grad is not None
            self._accumulate_grad((1.0 - t * t) * out.grad)

        out._backward = _backward
        return out

    def sigmoid(self) -> Tensor:
        s = np.where(self.data >= 0, 1.0 / (1.0 + np.exp(-self.data)), np.exp(self.data) / (1.0 + np.exp(self.data)))
        out = Tensor(s, self.requires_grad, dtype=self.data.dtype, _children=(self,), _op="sigmoid")

        def _backward() -> None:
            assert out.grad is not None
            self._accumulate_grad(s * (1.0 - s) * out.grad)

        out._backward = _backward
        return out

    def relu(self) -> Tensor:
        out = Tensor(np.maximum(self.data, 0.0), self.requires_grad, dtype=self.data.dtype, _children=(self,), _op="relu")

        def _backward() -> None:
            assert out.grad is not None
            self._accumulate_grad((self.data > 0) * out.grad)

        out._backward = _backward
        return out

    def silu(self) -> Tensor:
        x = self.data
        s = np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))
        out = Tensor(x * s, self.requires_grad, dtype=self.data.dtype, _children=(self,), _op="silu")

        def _backward() -> None:
            assert out.grad is not None
            self._accumulate_grad(s * (1.0 + x * (1.0 - s)) * out.grad)

        out._backward = _backward
        return out

    def gelu(self) -> Tensor:
        x = self.data
        k = np.sqrt(2.0 / np.pi)
        u = k * (x + 0.044715 * (x ** 3))
        t = np.tanh(u)
        out = Tensor(0.5 * x * (1.0 + t), self.requires_grad, dtype=self.data.dtype, _children=(self,), _op="gelu")

        def _backward() -> None:
            assert out.grad is not None
            du_dx = k * (1.0 + 3.0 * 0.044715 * (x * x))
            grad_local = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du_dx
            self._accumulate_grad(grad_local * out.grad)

        out._backward = _backward
        return out

    def leaky_relu(self, negative_slope: float = 0.01) -> Tensor:
        out = Tensor(
            np.where(self.data > 0, self.data, negative_slope * self.data),
            self.requires_grad,
            dtype=self.data.dtype,
            _children=(self,),
            _op="leaky_relu",
        )

        def _backward() -> None:
            assert out.grad is not None
            self._accumulate_grad(np.where(self.data > 0, 1.0, negative_slope) * out.grad)

        out._backward = _backward
        return out

    def elu(self, alpha: float = 1.0) -> Tensor:
        neg = alpha * (np.exp(np.minimum(self.data, 0.0)) - 1.0)
        out = Tensor(
            np.where(self.data > 0, self.data, neg),
            self.requires_grad,
            dtype=self.data.dtype,
            _children=(self,),
            _op="elu",
        )

        def _backward() -> None:
            assert out.grad is not None
            self._accumulate_grad(np.where(self.data > 0, 1.0, out.data + alpha) * out.grad)

        out._backward = _backward
        return out

    def clamp(self, min_val: float | None = None, max_val: float | None = None) -> Tensor:
        clipped = np.clip(self.data, min_val, max_val)
        out = Tensor(clipped, self.requires_grad, dtype=self.data.dtype, _children=(self,), _op="clamp")

        def _backward() -> None:
            assert out.grad is not None
            mask = np.ones_like(self.data, dtype=bool)
            if min_val is not None:
                mask &= self.data >= min_val
            if max_val is not None:
                mask &= self.data <= max_val
            self._accumulate_grad(mask * out.grad)

        out._backward = _backward
        return out

    def abs(self) -> Tensor:
        out = Tensor(np.abs(self.data), self.requires_grad, dtype=self.data.dtype, _children=(self,), _op="abs")

        def _backward() -> None:
            assert out.grad is not None
            self._accumulate_grad(np.sign(self.data) * out.grad)

        out._backward = _backward
        return out

    def square(self) -> Tensor:
        out = Tensor(self.data * self.data, self.requires_grad, dtype=self.data.dtype, _children=(self,), _op="square")

        def _backward() -> None:
            assert out.grad is not None
            self._accumulate_grad(2.0 * self.data * out.grad)

        out._backward = _backward
        return out

    def norm(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        """L2 / Frobenius norm over the specified axes."""
        return self.square().sum(axis=axis, keepdims=keepdims).sqrt()

    def argmax(self, axis: int | None = None, keepdims: bool = False) -> np.ndarray:
        """Return integer indices of maximum values along `axis`."""
        return np.argmax(self.data, axis=axis, keepdims=keepdims)

    def clip(self, min_val: float | None = None, max_val: float | None = None) -> Tensor:
        """Alias for `clamp(min_val, max_val)`."""
        return self.clamp(min_val=min_val, max_val=max_val)

    def sign(self) -> Tensor:
        """Elementwise sign (-1, 0, +1) with zero gradient almost everywhere."""
        return Tensor(np.sign(self.data), requires_grad=False, dtype=self.data.dtype, _op="sign")

    # --- Neural Functions ---

    def softmax(self, axis: int = -1) -> Tensor:
        shifted = self.data - np.max(self.data, axis=axis, keepdims=True)
        ex = np.exp(shifted)
        probs = ex / np.sum(ex, axis=axis, keepdims=True)
        out = Tensor(probs, self.requires_grad, dtype=self.data.dtype, _children=(self,), _op="softmax")

        def _backward() -> None:
            assert out.grad is not None
            dot = np.sum(out.grad * probs, axis=axis, keepdims=True)
            self._accumulate_grad(probs * (out.grad - dot))

        out._backward = _backward
        return out

    def log_softmax(self, axis: int = -1) -> Tensor:
        shifted = self.data - np.max(self.data, axis=axis, keepdims=True)
        lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
        y = shifted - lse
        out = Tensor(y, self.requires_grad, dtype=self.data.dtype, _children=(self,), _op="log_softmax")

        def _backward() -> None:
            assert out.grad is not None
            sm = np.exp(y)
            self._accumulate_grad(out.grad - sm * np.sum(out.grad, axis=axis, keepdims=True))

        out._backward = _backward
        return out


def concat(tensors: Iterable[Tensor], axis: int = 0) -> Tensor:
    """Concatenate a sequence of Tensors along `axis` with autograd support."""
    items = list(tensors)
    if not items:
        raise ValueError("concat requires at least one Tensor.")
    data = np.concatenate([t.data for t in items], axis=axis)
    req_grad = any(t.requires_grad for t in items)
    out = Tensor(data, req_grad, dtype=items[0].data.dtype, _children=tuple(items), _op="concat")

    sizes = [t.shape[axis] for t in items]
    splits = np.cumsum(sizes[:-1])

    def _backward() -> None:
        assert out.grad is not None
        grads = np.split(out.grad, splits, axis=axis)
        for t, g in zip(items, grads):
            t._accumulate_grad(g)

    out._backward = _backward
    return out


def stack(tensors: Iterable[Tensor], axis: int = 0) -> Tensor:
    """Stack a sequence of same-shaped Tensors along a new `axis`."""
    items = list(tensors)
    if not items:
        raise ValueError("stack requires at least one Tensor.")
    data = np.stack([t.data for t in items], axis=axis)
    req_grad = any(t.requires_grad for t in items)
    out = Tensor(data, req_grad, dtype=items[0].data.dtype, _children=tuple(items), _op="stack")

    def _backward() -> None:
        assert out.grad is not None
        for idx, t in enumerate(items):
            t._accumulate_grad(np.take(out.grad, idx, axis=axis))

    out._backward = _backward
    return out


def mse_loss(pred: Tensor, target: Tensor | ArrayLike) -> Tensor:
    """Mean squared error loss between `pred` and `target`."""
    tgt = _ensure_tensor(target, pred.data.dtype)
    diff = pred - tgt
    return (diff * diff).mean()


def l1_loss(pred: Tensor, target: Tensor | ArrayLike) -> Tensor:
    """Mean absolute error (L1) loss between `pred` and `target`."""
    tgt = _ensure_tensor(target, pred.data.dtype)
    return (pred - tgt).abs().mean()


def cosine_similarity(x1: Tensor, x2: Tensor | ArrayLike, axis: int = -1, eps: float = 1e-8) -> Tensor:
    """Cosine similarity between `x1` and `x2` along `axis`."""
    rhs = _ensure_tensor(x2, x1.data.dtype)
    dot = (x1 * rhs).sum(axis=axis, keepdims=True)
    n1 = (x1.square().sum(axis=axis, keepdims=True) + eps).sqrt()
    n2 = (rhs.square().sum(axis=axis, keepdims=True) + eps).sqrt()
    return (dot / (n1 * n2)).sum(axis=axis)


def cross_entropy(logits: Tensor, targets: np.ndarray | Sequence[int]) -> Tensor:
    """Numerically stable mean cross-entropy loss for integer class indices."""
    idx = np.asarray(targets, dtype=np.int64)
    lsm = logits.log_softmax(axis=-1)
    n = logits.shape[0]
    picked = lsm[np.arange(n), idx]
    return -picked.mean()


def binary_cross_entropy_with_logits(logits: Tensor, targets: Tensor | ArrayLike) -> Tensor:
    """Numerically stable binary cross-entropy loss from raw logits."""
    tgt = _ensure_tensor(targets, logits.data.dtype)
    z = logits.data
    y = tgt.data
    loss_arr = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
    out = Tensor(
        np.mean(loss_arr),
        logits.requires_grad or tgt.requires_grad,
        dtype=logits.data.dtype,
        _children=(logits, tgt),
        _op="bce_with_logits",
    )

    def _backward() -> None:
        assert out.grad is not None
        scale = float(out.grad) / float(logits.size)
        if logits.requires_grad:
            sig = np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))
            logits._accumulate_grad(_unbroadcast((sig - y) * scale, logits.shape))
        if tgt.requires_grad:
            tgt._accumulate_grad(_unbroadcast((-z) * scale, tgt.shape))

    out._backward = _backward
    return out


def huber_loss(pred: Tensor, target: Tensor | ArrayLike, delta: float = 1.0) -> Tensor:
    """Smooth L1 / Huber loss transitioning from quadratic to linear beyond `delta`."""
    if delta <= 0:
        raise ValueError("delta must be positive.")
    tgt = _ensure_tensor(target, pred.data.dtype)
    diff = pred - tgt
    quad = diff.clamp(-delta, delta)
    lin = diff.abs() - quad.abs()
    return (0.5 * quad.square() + delta * lin).mean()


def accuracy(logits: Tensor, targets: np.ndarray | Sequence[int]) -> float:
    """Compute top-1 classification accuracy in [0.0, 1.0]."""
    preds = logits.argmax(axis=-1)
    tgt = np.asarray(targets, dtype=np.int64)
    return float(np.mean(preds == tgt))
