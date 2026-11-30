"""Head-to-head optimizer benchmark for SGD, AdamW, Lion, and Muon in VortexGrad."""

from __future__ import annotations

from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vortexgrad import (
    AdamW,
    CosineAnnealingLR,
    FlowMLP,
    LayerNorm,
    Linear,
    Lion,
    Muon,
    RectifiedFlow,
    SGD,
    Sequential,
    SiLU,
    Tensor,
    clip_grad_norm_,
    mse_loss,
    sample_dataset,
)


def benchmark_mlp(steps: int = 240) -> None:
    rng_data = np.random.default_rng(12)
    x_np = rng_data.uniform(-2.5, 2.5, size=(128, 2))
    y_np = np.sin(x_np[:, :1] * 1.4) * np.cos(x_np[:, 1:2] * 1.1)
    x_t, y_t = Tensor(x_np), Tensor(y_np)

    configs = [
        ("SGD+Mom", lambda p: SGD(p, lr=0.08, momentum=0.9)),
        ("AdamW", lambda p: AdamW(p, lr=0.02, weight_decay=1e-4)),
        ("Lion", lambda p: Lion(p, lr=0.015, weight_decay=1e-4)),
        ("Muon", lambda p: Muon(p, lr=0.04, adamw_lr=0.02, momentum=0.9)),
    ]

    print("\n### Benchmark 1: 2D Harmonic Regression (Linear -> LayerNorm -> SiLU -> Linear)")
    print("| Optimizer | Init Loss | Final Loss | Time (s) |")
    print("|---|---:|---:|---:|")
    for name, make_opt in configs:
        rng = np.random.default_rng(42)
        net = Sequential(
            Linear(2, 32, rng=rng),
            LayerNorm(32),
            SiLU(),
            Linear(32, 32, rng=rng),
            SiLU(),
            Linear(32, 1, rng=rng),
        )
        opt = make_opt(net.parameters())
        sched = CosineAnnealingLR(opt, total_steps=steps, min_lr_ratio=0.1)
        init_loss = mse_loss(net(x_t), y_t).item()
        t0 = time.perf_counter()
        final_loss = init_loss
        for _ in range(steps):
            opt.zero_grad()
            loss = mse_loss(net(x_t), y_t)
            loss.backward()
            clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            final_loss = loss.item()
        dt = time.perf_counter() - t0
        print(f"| {name:9s} | {init_loss:9.4f} | {final_loss:10.4f} | {dt:8.2f} |")


def benchmark_flow(steps: int = 300) -> None:
    rng_data = np.random.default_rng(77)
    data = sample_dataset("two_moons", 2048, rng=rng_data)
    configs = [
        ("AdamW", lambda p: AdamW(p, lr=0.008, weight_decay=1e-4)),
        ("Muon", lambda p: Muon(p, lr=0.025, adamw_lr=0.008, momentum=0.9)),
    ]

    print("\n### Benchmark 2: Rectified Flow Matching (Two Moons)")
    print("| Optimizer | Mean Final Loss | Path Straightness | Time (s) |")
    print("|---|---:|---:|---:|")
    for name, make_opt in configs:
        rng = np.random.default_rng(99)
        model = FlowMLP(data_dim=2, hidden_dim=48, time_dim=16, num_layers=3, seed=42)
        opt = make_opt(model.parameters())
        sched = CosineAnnealingLR(opt, total_steps=steps, min_lr_ratio=0.1)
        losses: list[float] = []
        t0 = time.perf_counter()
        for _ in range(steps):
            idx = rng.integers(0, len(data), size=128)
            opt.zero_grad()
            loss = RectifiedFlow.loss(model, data[idx], rng=rng)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        dt = time.perf_counter() - t0
        traj = RectifiedFlow.sample(model, rng.normal(size=(160, 2)), steps=16, return_trajectory=True)
        straight = RectifiedFlow.path_straightness(traj)
        print(f"| {name:9s} | {np.mean(losses[-25:]):15.4f} | {straight:17.4f} | {dt:8.2f} |")


if __name__ == "__main__":
    benchmark_mlp()
    benchmark_flow()
