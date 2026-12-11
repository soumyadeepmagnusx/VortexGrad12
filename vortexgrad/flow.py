"""Rectified Flow Matching datasets, training objective, and ODE samplers."""

from __future__ import annotations

from typing import Literal
import numpy as np

from .nn import Module
from .tensor import Tensor, mse_loss, no_grad

DatasetName = Literal["vortex_spiral", "two_moons", "eight_gaussians", "checkerboard", "pinwheel"]


def sample_dataset(
    name: DatasetName,
    n: int,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample standardized 2D points from a benchmark manifold."""
    gen = rng if rng is not None else np.random.default_rng()

    if name == "vortex_spiral":
        half = n // 2
        rem = n - half
        theta1 = np.sqrt(gen.uniform(0.05, 1.0, size=half)) * 3.2 * np.pi
        theta2 = np.sqrt(gen.uniform(0.05, 1.0, size=rem)) * 3.2 * np.pi
        r1 = 0.18 * theta1
        r2 = 0.18 * theta2
        arm1 = np.stack([r1 * np.cos(theta1), r1 * np.sin(theta1)], axis=1)
        arm2 = np.stack([-r2 * np.cos(theta2), -r2 * np.sin(theta2)], axis=1)
        pts = np.concatenate([arm1, arm2], axis=0)
        pts += gen.normal(0.0, 0.055, size=pts.shape)
        gen.shuffle(pts)
        return (pts * 1.15).astype(np.float64)

    if name == "two_moons":
        half = n // 2
        rem = n - half
        a1 = gen.uniform(0.0, np.pi, size=half)
        a2 = gen.uniform(0.0, np.pi, size=rem)
        m1 = np.stack([np.cos(a1), np.sin(a1)], axis=1)
        m2 = np.stack([1.0 - np.cos(a2), 0.5 - np.sin(a2)], axis=1)
        pts = np.concatenate([m1, m2], axis=0)
        pts -= np.array([[0.5, 0.25]])
        pts *= 1.85
        pts += gen.normal(0.0, 0.065, size=pts.shape)
        gen.shuffle(pts)
        return pts.astype(np.float64)

    if name == "eight_gaussians":
        angles = np.linspace(0.0, 2.0 * np.pi, num=8, endpoint=False)
        centers = np.stack([np.cos(angles), np.sin(angles)], axis=1) * 1.85
        idx = gen.integers(0, 8, size=n)
        pts = centers[idx] + gen.normal(0.0, 0.16, size=(n, 2))
        return pts.astype(np.float64)

    if name == "checkerboard":
        x1 = gen.uniform(-2.0, 2.0, size=n)
        x2_base = gen.uniform(0.0, 1.0, size=n)
        shift = (np.floor(x1) % 2.0) + 2.0 * gen.integers(0, 2, size=n) - 1.5
        pts = np.stack([x1, x2_base + shift - 0.5], axis=1) * 0.95
        return pts.astype(np.float64)

    if name == "pinwheel":
        num_blades = 5
        radial = gen.normal(0.0, 0.25, size=n) + 1.0
        tangential = gen.normal(0.0, 0.08, size=n)
        labels = gen.integers(0, num_blades, size=n)
        base_angles = labels * (2.0 * np.pi / num_blades) + 0.55 * radial
        x_val = radial * np.cos(base_angles) - tangential * np.sin(base_angles)
        y_val = radial * np.sin(base_angles) + tangential * np.cos(base_angles)
        return (np.stack([x_val, y_val], axis=1) * 1.15).astype(np.float64)

    raise ValueError(f"Unknown dataset '{name}'.")


class RectifiedFlow:
    """Straight-line Flow Matching between N(0, I) noise and data x1."""

    @staticmethod
    def interpolate(x0: np.ndarray, x1: np.ndarray, t: np.ndarray | float) -> np.ndarray:
        """Linear optimal-transport displacement path x_t = (1 - t) * x0 + t * x1."""
        return (1.0 - t) * x0 + t * x1

    @staticmethod
    def loss(
        model: Module,
        x1_data: np.ndarray,
        *,
        rng: np.random.Generator | None = None,
    ) -> Tensor:
        """Compute L = E[||v_theta((1-t)x0 + t*x1, t) - (x1 - x0)||^2]."""
        gen = rng if rng is not None else np.random.default_rng()
        batch_size = x1_data.shape[0]
        x0_arr = gen.normal(0.0, 1.0, size=x1_data.shape)
        t_arr = gen.uniform(0.0, 1.0, size=(batch_size, 1))

        xt = Tensor(RectifiedFlow.interpolate(x0_arr, x1_data, t_arr), requires_grad=False)
        t = Tensor(t_arr, requires_grad=False)
        target_vel = Tensor(x1_data - x0_arr, requires_grad=False)

        pred_vel = model(xt, t)  # type: ignore[operator]
        return mse_loss(pred_vel, target_vel)

    @staticmethod
    def sample(
        model: Module,
        x0_data: np.ndarray,
        *,
        steps: int = 25,
        method: Literal["euler", "heun"] = "heun",
        return_trajectory: bool = False,
    ) -> np.ndarray | list[np.ndarray]:
        """Integrate dx/dt = v_theta(x, t) from t=0 to t=1 without tracking gradients."""
        if steps < 1:
            raise ValueError("steps must be >= 1.")
        dt = 1.0 / steps
        x = x0_data.astype(np.float64, copy=True)
        traj: list[np.ndarray] = [x.copy()] if return_trajectory else []
        n = x.shape[0]

        with no_grad():
            for i in range(steps):
                t0 = np.full((n, 1), i * dt, dtype=np.float64)
                v1 = model(Tensor(x, requires_grad=False), Tensor(t0, requires_grad=False)).data  # type: ignore[operator]
                if method == "euler":
                    x = x + dt * v1
                elif method == "heun":
                    x_mid = x + dt * v1
                    t1 = np.full((n, 1), min(1.0, (i + 1) * dt), dtype=np.float64)
                    v2 = model(Tensor(x_mid, requires_grad=False), Tensor(t1, requires_grad=False)).data  # type: ignore[operator]
                    x = x + 0.5 * dt * (v1 + v2)
                else:
                    raise ValueError(f"Unknown ODE method '{method}'.")
                if return_trajectory:
                    traj.append(x.copy())

        return traj if return_trajectory else x

    @staticmethod
    def sample_from_prior(
        model: Module,
        num_samples: int,
        dim: int = 2,
        *,
        steps: int = 25,
        method: Literal["euler", "heun"] = "heun",
        seed: int | None = None,
        return_trajectory: bool = False,
    ) -> np.ndarray | list[np.ndarray]:
        """Draw N(0, I) noise and integrate the learned Rectified Flow ODE."""
        gen = np.random.default_rng(seed)
        x0 = gen.normal(0.0, 1.0, size=(num_samples, dim))
        return RectifiedFlow.sample(
            model,
            x0,
            steps=steps,
            method=method,
            return_trajectory=return_trajectory,
        )

    @staticmethod
    def path_straightness(trajectory: list[np.ndarray]) -> float:
        """Total arc length divided by total chord displacement (1.0 == exact straight line)."""
        if len(trajectory) < 2:
            return 1.0
        total_len = np.zeros(trajectory[0].shape[0], dtype=np.float64)
        for prev, curr in zip(trajectory[:-1], trajectory[1:]):
            total_len += np.linalg.norm(curr - prev, axis=-1)
        direct = np.linalg.norm(trajectory[-1] - trajectory[0], axis=-1)
        return float(np.sum(total_len) / max(float(np.sum(direct)), 1e-8))
