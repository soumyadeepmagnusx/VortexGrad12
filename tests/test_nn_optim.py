"""Unit tests for nn modules and SGD / AdamW / Lion / Muon optimizers."""

from __future__ import annotations

import unittest
import numpy as np

from vortexgrad import (
    AdaGrad,
    AdamW,
    Dropout,
    ELU,
    Embedding,
    LayerNorm,
    LeakyReLU,
    Linear,
    Lion,
    Muon,
    RMSNorm,
    RMSprop,
    SGD,
    ScaledDotProductAttention,
    Sequential,
    SiLU,
    SwiGLU,
    Tensor,
    TransformerBlock,
    kaiming_normal_,
    mse_loss,
    ones_,
    orthogonal_,
    xavier_normal_,
    zeropower_via_newtonschulz5,
    zeros_,
)
from tests.test_autograd import assert_gradcheck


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
            ("AdaGrad", lambda p: AdaGrad(p, lr=0.25)),
            ("RMSprop", lambda p: RMSprop(p, lr=0.015, alpha=0.9)),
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

    def test_norms_and_attention_gradcheck(self) -> None:
        rng = np.random.default_rng(17)
        x = Tensor(rng.normal(size=(2, 4, 6)), requires_grad=True)
        ln = LayerNorm(6)
        rms = RMSNorm(6)
        assert_gradcheck(self, lambda: ln(x).sum(), [x, ln.weight, ln.bias])
        assert_gradcheck(self, lambda: rms(x).sum(), [x, rms.weight])

        q = Tensor(rng.normal(size=(2, 3, 4)), requires_grad=True)
        k = Tensor(rng.normal(size=(2, 3, 4)), requires_grad=True)
        v = Tensor(rng.normal(size=(2, 3, 4)), requires_grad=True)
        attn = ScaledDotProductAttention()
        assert_gradcheck(self, lambda: attn(q, k, v, causal=True).sum(), [q, k, v])

        emb = Embedding(5, 3, rng=rng)
        self.assertEqual(emb.num_parameters(), 15)
        assert_gradcheck(self, lambda: emb([1, 3, 1, 0]).sum(), [emb.weight])

        ffn = SwiGLU(4, hidden_dim=6, rng=rng)
        x_ffn = Tensor(rng.normal(size=(2, 4)), requires_grad=True)
        assert_gradcheck(self, lambda: ffn(x_ffn).sum(), [x_ffn, *ffn.parameters()])

        blk = TransformerBlock(dim=4, num_heads=2, hidden_dim=6, causal=True, rng=rng)
        x_seq = Tensor(rng.normal(size=(1, 3, 4)), requires_grad=True)
        assert_gradcheck(self, lambda: blk(x_seq).sum(), [x_seq, *blk.parameters()])

    def test_dropout_train_and_eval_modes(self) -> None:
        rng = np.random.default_rng(11)
        drop = Dropout(0.5, rng=rng)
        net = Sequential(Linear(4, 4, rng=rng), drop)
        x = Tensor(np.ones((20, 4)), requires_grad=True)

        net.train()
        y_train = net(x)
        self.assertTrue(drop.training)
        # Some entries dropped to 0 during training
        self.assertTrue(np.any(y_train.data == 0.0))

        net.eval()
        self.assertFalse(drop.training)
        y_eval_1 = net(x)
        y_eval_2 = net(x)
        np.testing.assert_allclose(y_eval_1.data, y_eval_2.data)

    def test_initializers_and_activation_modules(self) -> None:
        rng = np.random.default_rng(23)
        w_tall = Tensor(np.zeros((16, 8)), requires_grad=True)
        orthogonal_(w_tall, gain=1.0, rng=rng)
        np.testing.assert_allclose(w_tall.data.T @ w_tall.data, np.eye(8), atol=1e-6)

        w_wide = Tensor(np.zeros((6, 12)), requires_grad=True)
        orthogonal_(w_wide, gain=1.0, rng=rng)
        np.testing.assert_allclose(w_wide.data @ w_wide.data.T, np.eye(6), atol=1e-6)

        w_xav = Tensor(np.zeros((64, 64)), requires_grad=True)
        xavier_normal_(w_xav, gain=1.0, rng=rng)
        self.assertAlmostEqual(float(np.std(w_xav.data)), np.sqrt(2.0 / 128.0), delta=0.02)

        w_kai = Tensor(np.zeros((64, 128)), requires_grad=True)
        kaiming_normal_(w_kai, a=0.2, nonlinearity="leaky_relu", rng=rng)
        expected_std = np.sqrt(2.0 / (1.0 + 0.04)) / np.sqrt(128.0)
        self.assertAlmostEqual(float(np.std(w_kai.data)), expected_std, delta=0.02)
        ones_(w_kai)
        np.testing.assert_allclose(w_kai.data, np.ones((64, 128)))
        zeros_(w_kai)
        np.testing.assert_allclose(w_kai.data, np.zeros((64, 128)))

        x = Tensor(np.array([[-1.0, 2.0]]), requires_grad=True)
        lrelu = LeakyReLU(0.2)
        elu = ELU(1.0)
        assert_gradcheck(self, lambda: (lrelu(x) + elu(x)).sum(), [x])


if __name__ == "__main__":
    unittest.main()
