"""Unit tests for Rectified Flow Matching training and ODE sampling."""

from __future__ import annotations

import unittest
import numpy as np

from vortexgrad import CosineAnnealingLR, FlowMLP, Muon, RectifiedFlow, sample_dataset


class TestRectifiedFlow(unittest.TestCase):
    def test_flow_training_and_sampling(self) -> None:
        rng = np.random.default_rng(101)
        data = sample_dataset("two_moons", 2048, rng=rng)
        model = FlowMLP(data_dim=2, hidden_dim=48, time_dim=16, num_layers=3, seed=101)
        opt = Muon(model.parameters(), lr=0.025, adamw_lr=0.008, momentum=0.9)
        steps = 480
        scheduler = CosineAnnealingLR(opt, total_steps=steps, min_lr_ratio=0.1)

        losses: list[float] = []
        for _ in range(steps):
            idx = rng.integers(0, len(data), size=128)
            opt.zero_grad()
            loss = RectifiedFlow.loss(model, data[idx], rng=rng)
            loss.backward()
            opt.step()
            scheduler.step()
            losses.append(loss.item())

        self.assertLess(np.mean(losses[-25:]), np.mean(losses[:10]) * 0.78)

        x0 = rng.normal(size=(180, 2))
        traj = RectifiedFlow.sample(model, x0, steps=16, method="heun", return_trajectory=True)
        self.assertEqual(len(traj), 17)
        self.assertEqual(traj[-1].shape, (180, 2))

        gen = traj[-1]
        ref = data[:240]
        d_gen = np.linalg.norm(gen[:, None, :] - ref[None, :, :], axis=-1)
        d_noise = np.linalg.norm(x0[:, None, :] - ref[None, :, :], axis=-1)
        chamfer_gen = 0.5 * (d_gen.min(1).mean() + d_gen.min(0).mean())
        chamfer_noise = 0.5 * (d_noise.min(1).mean() + d_noise.min(0).mean())
        self.assertLess(chamfer_gen, chamfer_noise * 0.5)

        straightness = RectifiedFlow.path_straightness(traj)
        self.assertGreaterEqual(straightness, 0.99)
        self.assertLess(straightness, 1.8)

        exported = model.export_json_weights()
        self.assertEqual(exported["data_dim"], 2)
        self.assertEqual(exported["hidden_dim"], 48)

    def test_sample_from_prior_and_datasets(self) -> None:
        model = FlowMLP(data_dim=2, hidden_dim=16, time_dim=8, num_layers=2, seed=7)
        s1 = RectifiedFlow.sample_from_prior(model, 32, steps=8, method="euler", seed=12)
        s2 = RectifiedFlow.sample_from_prior(model, 32, steps=8, method="euler", seed=12)
        self.assertEqual(s1.shape, (32, 2))
        np.testing.assert_allclose(s1, s2)

        for name in ("vortex_spiral", "two_moons", "eight_gaussians", "checkerboard", "pinwheel"):
            pts = sample_dataset(name, 64, rng=np.random.default_rng(3))
            self.assertEqual(pts.shape, (64, 2))
            self.assertTrue(np.all(np.isfinite(pts)))

        x0 = np.zeros((4, 2))
        x1 = np.ones((4, 2)) * 2.0
        np.testing.assert_allclose(RectifiedFlow.interpolate(x0, x1, 0.25), np.ones((4, 2)) * 0.5)
        self.assertEqual(RectifiedFlow.path_straightness([]), 1.0)


if __name__ == "__main__":
    unittest.main()
