"""Edge-case, state persistence, clipping, and scheduler tests for VortexGrad."""

from __future__ import annotations

import unittest
import numpy as np

from vortexgrad import (
    CosineAnnealingLR,
    LayerNorm,
    Linear,
    Muon,
    SGD,
    Sequential,
    SiLU,
    StepLR,
    Tensor,
    WarmupCosineLR,
    accuracy,
    clip_grad_norm_,
    is_grad_enabled,
    no_grad,
)


class TestEdgeCasesAndUtilities(unittest.TestCase):
    def test_backward_error_guards(self) -> None:
        non_grad = Tensor([1.0, 2.0], requires_grad=False)
        with self.assertRaises(RuntimeError):
            non_grad.backward()

        vec = Tensor([1.0, 2.0], requires_grad=True)
        out = vec * 2.0
        with self.assertRaises(RuntimeError):
            out.backward()

        # Providing explicit upstream gradient works cleanly
        out.backward(np.array([0.5, -1.0]))
        np.testing.assert_allclose(vec.grad, np.array([1.0, -2.0]))

    def test_nested_no_grad_restores_on_exception(self) -> None:
        self.assertTrue(is_grad_enabled())
        with self.assertRaises(ValueError):
            with no_grad():
                self.assertFalse(is_grad_enabled())
                with no_grad():
                    self.assertFalse(is_grad_enabled())
                self.assertFalse(is_grad_enabled())
                raise ValueError("boom")
        self.assertTrue(is_grad_enabled())

    def test_state_dict_round_trip(self) -> None:
        rng = np.random.default_rng(7)
        net1 = Sequential(Linear(3, 5, rng=rng), LayerNorm(5), SiLU(), Linear(5, 2, rng=rng))
        net2 = Sequential(Linear(3, 5, rng=np.random.default_rng(99)), LayerNorm(5), SiLU(), Linear(5, 2, rng=np.random.default_rng(99)))

        x = Tensor(rng.normal(size=(4, 3)))
        self.assertFalse(np.allclose(net1(x).data, net2(x).data))

        net2.load_state_dict(net1.state_dict())
        np.testing.assert_allclose(net1(x).data, net2(x).data)

        with self.assertRaises(ValueError):
            net2.load_state_dict({})

    def test_clip_grad_norm_and_scheduler(self) -> None:
        p1 = Tensor([[3.0, 4.0]], requires_grad=True)  # norm of grad below = 5
        p2 = Tensor([0.0], requires_grad=True)
        p1.grad = np.array([[3.0, 4.0]])
        p2.grad = np.array([12.0])  # total global norm = sqrt(25 + 144) = 13.0

        orig_norm = clip_grad_norm_([p1, p2], max_norm=2.6)
        self.assertAlmostEqual(orig_norm, 13.0, places=6)
        clipped_norm = float(np.sqrt(np.sum(p1.grad ** 2) + np.sum(p2.grad ** 2)))
        self.assertAlmostEqual(clipped_norm, 2.6, places=5)

        opt = Muon([p1, p2], lr=0.05, adamw_lr=0.01)
        sched = CosineAnnealingLR(opt, total_steps=10, min_lr_ratio=0.1)
        for _ in range(10):
            lr = sched.step()
        self.assertAlmostEqual(lr, 0.005, places=6)
        assert opt._aux_adamw is not None
        self.assertAlmostEqual(opt._aux_adamw.lr, 0.001, places=6)

        sgd = SGD([p1], lr=0.4)
        step_sched = StepLR(sgd, step_size=3, gamma=0.5)
        lrs = [step_sched.step() for _ in range(6)]
        self.assertAlmostEqual(lrs[1], 0.4, places=6)
        self.assertAlmostEqual(lrs[2], 0.2, places=6)
        self.assertAlmostEqual(lrs[5], 0.1, places=6)

    def test_argmax_and_accuracy(self) -> None:
        logits = Tensor([[2.0, 0.5, -1.0], [-0.4, 1.8, 0.2], [0.1, 0.2, 3.0], [1.2, 0.9, 0.1]])
        np.testing.assert_array_equal(logits.argmax(axis=-1), np.array([0, 1, 2, 0]))
        self.assertAlmostEqual(accuracy(logits, [0, 1, 2, 1]), 0.75, places=6)

    def test_warmup_cosine_lr(self) -> None:
        p = Tensor([[1.0, 2.0]], requires_grad=True)
        opt = Muon([p], lr=0.1, adamw_lr=0.02)
        sched = WarmupCosineLR(opt, warmup_steps=4, total_steps=14, min_lr_ratio=0.1)
        lrs = [sched.step() for _ in range(14)]
        self.assertAlmostEqual(lrs[0], 0.025, places=6)
        self.assertAlmostEqual(lrs[3], 0.10, places=6)
        self.assertAlmostEqual(lrs[-1], 0.01, places=6)


if __name__ == "__main__":
    unittest.main()
