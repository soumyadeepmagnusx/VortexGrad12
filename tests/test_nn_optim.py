"""Unit tests for nn modules and SGD / AdamW / Lion / Muon optimizers."""

from __future__ import annotations

import unittest
import numpy as np

from vortexgrad import AdamW, Linear, Lion, Muon, SGD, Sequential, SiLU, Tensor, mse_loss, zeropower_via_newtonschulz5


class TestNNAndOptimizers(unittest.TestCase):
    def test_newton_schulz_orthogonalization(self) -> None:
        rng = np.random.default_rng(7)
        # Wide, square, and tall ill-conditioned matrices
        for shape in [(8, 16), (12, 12), (20, 6)]:
            u, _, vt = np.linalg.svd(rng.normal(size=shape), full_matrices=False)
            spec = np.geomspace(1.0, 100.0, num=min(shape))
            ill_cond = (u * spec) @ vt
            ortho = zeropower_via_newtonschulz5(ill_cond, steps=5)
            self.assertEqual(ortho.shape, shape)
            svals = np.linalg.svd(ortho, compute_uv=False)
            # 5th-order Newton-Schulz compresses condition number drastically toward ~1
            cond = svals.max() / max(svals.min(), 1e-8)
            self.assertLess(cond, 2.5)

    def test_xor_convergence_all_optimizers(self) -> None:
        x = Tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        y = np.array([[0.0], [1.0], [1.0], [0.0]])

        configs = [
            ("SGD", lambda p: SGD(p, lr=0.2, momentum=0.9)),
            ("AdamW", lambda p: AdamW(p, lr=0.05, weight_decay=0.0)),
            ("Lion", lambda p: Lion(p, lr=0.02, weight_decay=0.0)),
            ("Muon", lambda p: Muon(p, lr=0.08, adamw_lr=0.03)),
        ]

        for name, make_opt in configs:
            rng = np.random.default_rng(42)
            net = Sequential(
                Linear(2, 16, rng=rng),
                SiLU(),
                Linear(16, 1, rng=rng),
            )
            opt = make_opt(net.parameters())
            init_loss = mse_loss(net(x), y).item()
            final_loss = init_loss
            for _ in range(180):
                opt.zero_grad()
                loss = mse_loss(net(x), y)
                loss.backward()
                opt.step()
                final_loss = loss.item()
            self.assertLess(final_loss, 0.02, msg=f"{name} failed to converge (loss={final_loss:.4f})")
            self.assertLess(final_loss, init_loss * 0.1)


if __name__ == "__main__":
    unittest.main()
