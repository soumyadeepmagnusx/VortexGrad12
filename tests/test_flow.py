"""Unit tests for Rectified Flow Matching training and ODE sampling."""

from __future__ import annotations

import unittest
import numpy as np

from vortexgrad import FlowMLP, Muon, RectifiedFlow, sample_dataset


class TestRectifiedFlow(unittest.TestCase):
    def test_flow_training_and_sampling(self) -> None:
        rng = np.random.default_rng(101)
        data = sample_dataset("two_moons", 2048, rng=rng)
        model = FlowMLP(data_dim=2, hidden_dim=48, time_dim=16, num_layers=3, seed=101)
        base_lr = 0.025
        opt = Muon(model.parameters(), lr=base_lr, adamw_lr=0.008, momentum=0.9)

        losses: list[float] = []
        steps = 480
        for step in range(steps):
            cos = 0.5 * (1.0 + np.cos(np.pi * step / steps))
            opt.lr = base_lr * (0.1 + 0.9 * cos)
            if opt._aux_adamw is not None:
                opt._aux_adamw.lr = 0.008 * (0.1 + 0.9 * cos)
            idx = rng.integers(0, len(data), size=128)
            opt.zero_grad()
            loss = RectifiedFlow.loss(model, data[idx], rng=rng)
            loss.backward()
            opt.step()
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


if __name__ == "__main__":
    unittest.main()
