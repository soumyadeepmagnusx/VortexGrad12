"""CLI script to train a Rectified Flow MLP with Muon vs AdamW in pure VortexGrad."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vortexgrad import AdamW, FlowMLP, Muon, RectifiedFlow, sample_dataset
from vortexgrad.flow import DatasetName


def train_model(
    dataset: DatasetName,
    optimizer_name: str,
    steps: int = 700,
    batch_size: int = 128,
    hidden_dim: int = 64,
    seed: int = 42,
) -> tuple[FlowMLP, list[float]]:
    rng = np.random.default_rng(seed)
    data = sample_dataset(dataset, 4096, rng=rng)
    model = FlowMLP(data_dim=2, hidden_dim=hidden_dim, time_dim=16, num_layers=3, seed=seed)

    base_muon_lr = 0.025
    base_adam_lr = 0.008
    if optimizer_name == "muon":
        opt = Muon(model.parameters(), lr=base_muon_lr, adamw_lr=base_adam_lr, momentum=0.9)
    elif optimizer_name == "adamw":
        opt = AdamW(model.parameters(), lr=base_adam_lr, weight_decay=1e-4)
    else:
        raise ValueError(f"Unsupported optimizer '{optimizer_name}'")

    history: list[float] = []
    for step in range(steps):
        cos = 0.5 * (1.0 + np.cos(np.pi * step / steps))
        decay = 0.08 + 0.92 * cos
        if isinstance(opt, Muon):
            opt.lr = base_muon_lr * decay
            if opt._aux_adamw is not None:
                opt._aux_adamw.lr = base_adam_lr * decay
        else:
            opt.lr = base_adam_lr * decay

        idx = rng.integers(0, len(data), size=batch_size)
        opt.zero_grad()
        loss = RectifiedFlow.loss(model, data[idx], rng=rng)
        loss.backward()
        opt.step()
        history.append(round(loss.item(), 5))
    return model, history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VortexGrad Rectified Flow.")
    parser.add_argument("--dataset", default="vortex_spiral", choices=["vortex_spiral", "two_moons", "eight_gaussians", "checkerboard"])
    parser.add_argument("--steps", type=int, default=700)
    args = parser.parse_args()

    for opt_name in ("muon", "adamw"):
        t0 = time.perf_counter()
        model, losses = train_model(args.dataset, opt_name, steps=args.steps)
        dt = time.perf_counter() - t0
        rng = np.random.default_rng(999)
        traj = RectifiedFlow.sample(model, rng.normal(size=(256, 2)), steps=20, return_trajectory=True)
        straightness = RectifiedFlow.path_straightness(traj)
        print(
            f"[{opt_name.upper():5s}] dataset={args.dataset} | "
            f"loss {losses[0]:.4f} -> {np.mean(losses[-25:]):.4f} | "
            f"path_straightness={straightness:.4f} | time={dt:.2f}s"
        )


if __name__ == "__main__":
    main()
