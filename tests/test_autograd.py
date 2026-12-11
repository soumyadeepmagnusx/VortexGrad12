"""Finite-difference numerical gradient verification for every VortexGrad Tensor op."""

from __future__ import annotations

import unittest
from typing import Callable
import numpy as np

from vortexgrad import (
    Tensor,
    binary_cross_entropy_with_logits,
    concat,
    cosine_similarity,
    cross_entropy,
    huber_loss,
    l1_loss,
    mse_loss,
    no_grad,
    stack,
)


def numerical_grad(fn: Callable[[], Tensor], params: list[Tensor], eps: float = 1e-6) -> list[np.ndarray]:
    """Central finite-difference gradient check wrt every element of each Tensor."""
    grads: list[np.ndarray] = []
    with no_grad():
        for p in params:
            num_g = np.zeros_like(p.data, dtype=np.float64)
            it = np.nditer(p.data, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig = float(p.data[idx])
                p.data[idx] = orig + eps
                loss_pos = float(fn().data.sum())
                p.data[idx] = orig - eps
                loss_neg = float(fn().data.sum())
                p.data[idx] = orig
                num_g[idx] = (loss_pos - loss_neg) / (2.0 * eps)
                it.iternext()
            grads.append(num_g)
    return grads


def assert_gradcheck(
    test_case: unittest.TestCase,
    fn: Callable[[], Tensor],
    params: list[Tensor],
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> None:
    for p in params:
        p.zero_grad()
    out = fn()
    weights = np.linspace(0.5, 1.5, out.size).reshape(out.shape) if out.size > 1 else None
    loss_fn = (lambda: (fn() * weights).sum()) if weights is not None else fn
    loss = loss_fn()
    loss.backward()
    analytic = [p.grad.copy() for p in params]
    numeric = numerical_grad(loss_fn, params)
    for idx, (ag, ng) in enumerate(zip(analytic, numeric)):
        np.testing.assert_allclose(ag, ng, rtol=rtol, atol=atol, err_msg=f"Grad mismatch on param {idx}")


class TestAutograd(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(1234)

    def test_arithmetic_and_broadcasting(self) -> None:
        a = Tensor(self.rng.normal(size=(3, 4)), requires_grad=True)
        b = Tensor(self.rng.normal(size=(1, 4)), requires_grad=True)
        c = Tensor(self.rng.uniform(1.0, 2.5, size=(4,)), requires_grad=True)
        s = Tensor(1.75, requires_grad=True)

        def fn() -> Tensor:
            return (((a + b) * c - a / c) ** 2.0 + (-b) + s).sum()

        assert_gradcheck(self, fn, [a, b, c, s])

    def test_tensor_power(self) -> None:
        base = Tensor(self.rng.uniform(0.6, 2.0, size=(2, 3)), requires_grad=True)
        exp = Tensor(self.rng.uniform(0.5, 2.2, size=(1, 3)), requires_grad=True)
        assert_gradcheck(self, lambda: (base ** exp).sum(), [base, exp])

    def test_matmul_variants(self) -> None:
        v1 = Tensor(self.rng.normal(size=(4,)), requires_grad=True)
        v2 = Tensor(self.rng.normal(size=(4,)), requires_grad=True)
        assert_gradcheck(self, lambda: v1 @ v2, [v1, v2])

        m1 = Tensor(self.rng.normal(size=(3, 4)), requires_grad=True)
        m2 = Tensor(self.rng.normal(size=(4, 5)), requires_grad=True)
        assert_gradcheck(self, lambda: (m1 @ m2).sum(), [m1, m2])

        # Vector @ Matrix and Matrix @ Vector
        assert_gradcheck(self, lambda: (v1 @ m2).sum(), [v1, m2])
        assert_gradcheck(self, lambda: (m1 @ v2).sum(), [m1, v2])

        # Batched broadcasted matmul
        b1 = Tensor(self.rng.normal(size=(2, 3, 4)), requires_grad=True)
        b2 = Tensor(self.rng.normal(size=(1, 4, 2)), requires_grad=True)
        assert_gradcheck(self, lambda: (b1 @ b2).sum(), [b1, b2])

    def test_shape_slice_concat_stack(self) -> None:
        x = Tensor(self.rng.normal(size=(2, 3, 4)), requires_grad=True)
        y = Tensor(self.rng.normal(size=(2, 2, 4)), requires_grad=True)

        def fn() -> Tensor:
            t = x.transpose(0, 2, 1).reshape(4, 6)
            sl = x[:, [0, 2, 0], :]  # repeated index exercises np.add.at
            cat = concat([sl, y], axis=1)
            st = stack([x[:, 0, :], y[:, 1, :]], axis=1)
            return t.sum() + cat.mean() + st.sum()

        assert_gradcheck(self, fn, [x, y])

    def test_activations_and_math(self) -> None:
        x = Tensor(self.rng.uniform(0.4, 1.8, size=(3, 5)), requires_grad=True)
        assert_gradcheck(
            self,
            lambda: (x.exp() + x.log() + x.sqrt() + x.sin() + x.cos()).sum(),
            [x],
        )

        z = Tensor(self.rng.normal(scale=1.2, size=(4, 6)), requires_grad=True)
        assert_gradcheck(
            self,
            lambda: (z.tanh() + z.sigmoid() + z.relu() + z.silu() + z.gelu() + z.clamp(-0.8, 0.8)).sum(),
            [z],
        )

        w = Tensor(np.array([[-1.3, 0.7, 2.1], [0.5, -1.8, 1.1]]), requires_grad=True)
        assert_gradcheck(self, lambda: (w.abs() + w.square()).sum() + w.norm(), [w])
        assert_gradcheck(self, lambda: (w.leaky_relu(0.15) + w.elu(1.2) + w.clip(-1.0, 1.5)).sum(), [w])
        np.testing.assert_array_equal(w.sign().data, np.array([[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0]]))

    def test_reductions_and_losses(self) -> None:
        logits = Tensor(self.rng.normal(size=(5, 4)), requires_grad=True)
        targets = np.array([0, 2, 1, 3, 1])
        assert_gradcheck(self, lambda: cross_entropy(logits, targets), [logits])
        assert_gradcheck(self, lambda: logits.softmax(axis=-1), [logits])

        pred = Tensor(self.rng.normal(size=(4, 3)), requires_grad=True)
        ref = self.rng.normal(size=(4, 3))
        assert_gradcheck(self, lambda: mse_loss(pred, ref) + pred.mean(axis=0, keepdims=True).sum(), [pred])
        assert_gradcheck(self, lambda: huber_loss(pred, ref, delta=0.8), [pred])

        bin_logits = Tensor(np.array([[-2.5, 0.0, 1.4, 3.2]]), requires_grad=True)
        bin_targets = np.array([[0.0, 1.0, 0.0, 1.0]])
        assert_gradcheck(self, lambda: binary_cross_entropy_with_logits(bin_logits, bin_targets), [bin_logits])

        a = Tensor(np.array([[1.2, -0.7, 0.9], [-0.4, 1.5, 0.6]]), requires_grad=True)
        b = Tensor(np.array([[0.8, 0.5, -1.1], [1.1, -0.3, 0.9]]), requires_grad=True)
        assert_gradcheck(self, lambda: l1_loss(a, b) + cosine_similarity(a, b, axis=-1).sum(), [a, b])

    def test_diamond_dag_and_no_grad(self) -> None:
        x = Tensor([2.0, -3.0], requires_grad=True)
        a = x * 3.0
        b = x + 1.0
        y = (a * b).sum()
        y.backward()
        # d/dx [3x(x+1)] = 6x + 3 -> [15, -15]
        np.testing.assert_allclose(x.grad, np.array([15.0, -15.0]))

        with no_grad():
            z = x * 5.0
            self.assertFalse(z.requires_grad)


if __name__ == "__main__":
    unittest.main()
