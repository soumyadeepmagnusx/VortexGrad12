"""Train a 3-class spiral classifier with Dropout, LayerNorm, GELU, and cross-entropy."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vortexgrad import (
    AdamW,
    CosineAnnealingLR,
    Dropout,
    GELU,
    LayerNorm,
    Linear,
    Muon,
    RMSprop,
    Sequential,
    Tensor,
    accuracy,
    clip_grad_norm_,
    cross_entropy,
    no_grad,
)


def make_spiral(n_per_class: int = 120, num_classes: int = 3, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for c in range(num_classes):
        r = np.linspace(0.05, 1.0, n_per_class)
        theta = np.linspace(c * 4.2, (c + 1) * 4.2, n_per_class) + rng.normal(0.0, 0.22, n_per_class)
        pts = np.stack([r * np.sin(theta), r * np.cos(theta)], axis=1)
        xs.append(pts)
        ys.append(np.full(n_per_class, c, dtype=np.int64))
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a 3-class spiral classifier in VortexGrad.")
    parser.add_argument("--steps", type=int, default=260)
    args = parser.parse_args()

    x_np, y_np = make_spiral(n_per_class=120, num_classes=3, seed=42)
    x_t = Tensor(x_np, requires_grad=False)

    builders = [
        ("AdamW", lambda p: AdamW(p, lr=0.03, weight_decay=1e-4)),
        ("RMSprop", lambda p: RMSprop(p, lr=0.012, alpha=0.9)),
        ("Muon", lambda p: Muon(p, lr=0.04, adamw_lr=0.02, momentum=0.9)),
    ]

    print("3-Class Spiral Classification Benchmark (Linear -> LayerNorm -> GELU -> Dropout)")
    for name, make_opt in builders:
        rng = np.random.default_rng(7)
        model = Sequential(
            Linear(2, 48, rng=rng),
            LayerNorm(48),
            GELU(),
            Dropout(0.05, rng=rng),
            Linear(48, 3, rng=rng),
        )
        opt = make_opt(model.parameters())
        sched = CosineAnnealingLR(opt, total_steps=args.steps, min_lr_ratio=0.1)

        t0 = time.perf_counter()
        model.train()
        final_loss = 0.0
        for _ in range(args.steps):
            opt.zero_grad()
            logits = model(x_t)
            loss = cross_entropy(logits, y_np)
            loss.backward()
            clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            final_loss = loss.item()

        model.eval()
        with no_grad():
            eval_logits = model(x_t)
            acc = accuracy(eval_logits, y_np)
        dt = time.perf_counter() - t0
        print(f"[{name:7s}] loss={final_loss:.4f} | accuracy={acc * 100:.1f}% | time={dt:.2f}s")


if __name__ == "__main__":
    main()
