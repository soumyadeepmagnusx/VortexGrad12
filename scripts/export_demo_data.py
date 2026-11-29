"""Train real VortexGrad models and export JSON artifacts for the 3D Web Observatory."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vortexgrad import AdamW, FlowMLP, Muon, RectifiedFlow, SGD, Tensor, mse_loss, no_grad, sample_dataset
from vortexgrad.flow import DatasetName


def _flatten_params(model: FlowMLP) -> np.ndarray:
    return np.concatenate([p.data.ravel() for p in model.parameters()])


def _set_params(model: FlowMLP, flat: np.ndarray) -> None:
    offset = 0
    for p in model.parameters():
        n = p.size
        p.data[...] = flat[offset : offset + n].reshape(p.shape)
        offset += n


def compute_real_pca_landscape(dataset: DatasetName = "vortex_spiral", steps: int = 210) -> dict[str, object]:
    """Train SGD, AdamW, and Muon from identical init and build a 2D PCA loss slice."""
    rng_data = np.random.default_rng(2026)
    eval_x1 = sample_dataset(dataset, 384, rng=rng_data)
    eval_x0 = rng_data.normal(0.0, 1.0, size=eval_x1.shape)
    eval_t = rng_data.uniform(0.0, 1.0, size=(len(eval_x1), 1))

    xt_const = Tensor((1.0 - eval_t) * eval_x0 + eval_t * eval_x1, requires_grad=False)
    t_const = Tensor(eval_t, requires_grad=False)
    vel_const = Tensor(eval_x1 - eval_x0, requires_grad=False)

    def eval_loss(m: FlowMLP) -> float:
        with no_grad():
            return mse_loss(m(xt_const, t_const), vel_const).item()

    trajs: dict[str, list[np.ndarray]] = {}
    losses: dict[str, list[float]] = {}

    opt_builders = {
        "SGD": lambda p: SGD(p, lr=0.04, momentum=0.9),
        "AdamW": lambda p: AdamW(p, lr=0.008, weight_decay=1e-4),
        "Muon": lambda p: Muon(p, lr=0.025, adamw_lr=0.008, momentum=0.9),
    }

    for name, make_opt in opt_builders.items():
        rng_batch = np.random.default_rng(77)
        model = FlowMLP(data_dim=2, hidden_dim=32, time_dim=16, num_layers=3, seed=42)
        opt = make_opt(model.parameters())
        snaps: list[np.ndarray] = [_flatten_params(model).copy()]
        loss_hist: list[float] = [round(eval_loss(model), 5)]

        for s in range(1, steps + 1):
            idx = rng_batch.integers(0, len(eval_x1), size=96)
            opt.zero_grad()
            loss = RectifiedFlow.loss(model, eval_x1[idx], rng=rng_batch)
            loss.backward()
            opt.step()
            if s % 3 == 0:
                snaps.append(_flatten_params(model).copy())
                loss_hist.append(round(eval_loss(model), 5))
        trajs[name] = snaps
        losses[name] = loss_hist

    anchor = trajs["Muon"][-1]
    all_diffs = np.stack([w - anchor for snaps in trajs.values() for w in snaps], axis=0)
    _, _, vt = np.linalg.svd(all_diffs, full_matrices=False)
    d1, d2 = vt[0], vt[1]

    coords = {
        name: np.stack([(np.stack(snaps) - anchor) @ d1, (np.stack(snaps) - anchor) @ d2], axis=1)
        for name, snaps in trajs.items()
    }
    all_xy = np.concatenate(list(coords.values()), axis=0)
    pad = 0.25 * max(np.ptp(all_xy[:, 0]), np.ptp(all_xy[:, 1]), 1.0)
    xmin, xmax = float(all_xy[:, 0].min() - pad), float(all_xy[:, 0].max() + pad)
    ymin, ymax = float(all_xy[:, 1].min() - pad), float(all_xy[:, 1].max() + pad)

    grid_n = 29
    xs = np.linspace(xmin, xmax, grid_n)
    ys = np.linspace(ymin, ymax, grid_n)
    probe = FlowMLP(data_dim=2, hidden_dim=32, time_dim=16, num_layers=3, seed=42)
    grid_z: list[list[float]] = []
    for y_val in ys:
        row: list[float] = []
        for x_val in xs:
            _set_params(probe, anchor + x_val * d1 + y_val * d2)
            row.append(round(eval_loss(probe), 5))
        grid_z.append(row)

    return {
        "grid_n": grid_n,
        "bounds": {"xmin": round(xmin, 4), "xmax": round(xmax, 4), "ymin": round(ymin, 4), "ymax": round(ymax, 4)},
        "z": grid_z,
        "trajectories": {
            name: [
                {"x": round(float(xy[0]), 4), "y": round(float(xy[1]), 4), "loss": losses[name][i]}
                for i, xy in enumerate(coords[name])
            ]
            for name in coords
        },
    }


def main() -> None:
    datasets: list[DatasetName] = ["vortex_spiral", "two_moons", "eight_gaussians", "checkerboard"]
    flow_models: dict[str, object] = {}
    steps = 700

    for idx, ds in enumerate(datasets):
        rng_data = np.random.default_rng(100 + idx)
        data = sample_dataset(ds, 4096, rng=rng_data)
        target_preview = np.round(data[:260], 4).tolist()

        checkpoints: dict[str, object] = {}
        for opt_name in ("muon", "adamw"):
            rng_train = np.random.default_rng(500 + idx)
            model = FlowMLP(data_dim=2, hidden_dim=64, time_dim=16, num_layers=3, seed=42 + idx)
            base_muon_lr, base_adam_lr = 0.025, 0.008
            opt = (
                Muon(model.parameters(), lr=base_muon_lr, adamw_lr=base_adam_lr, momentum=0.9)
                if opt_name == "muon"
                else AdamW(model.parameters(), lr=base_adam_lr, weight_decay=1e-4)
            )
            losses: list[float] = []
            for step in range(steps):
                cos = 0.5 * (1.0 + np.cos(np.pi * step / steps))
                decay = 0.08 + 0.92 * cos
                if isinstance(opt, Muon):
                    opt.lr = base_muon_lr * decay
                    if opt._aux_adamw is not None:
                        opt._aux_adamw.lr = base_adam_lr * decay
                else:
                    opt.lr = base_adam_lr * decay

                batch_idx = rng_train.integers(0, len(data), size=128)
                opt.zero_grad()
                loss = RectifiedFlow.loss(model, data[batch_idx], rng=rng_train)
                loss.backward()
                opt.step()
                if step % 10 == 0:
                    losses.append(round(loss.item(), 5))

            traj = RectifiedFlow.sample(
                model,
                np.random.default_rng(900).normal(size=(200, 2)),
                steps=20,
                method="heun",
                return_trajectory=True,
            )
            checkpoints[opt_name] = {
                "weights": model.export_json_weights(),
                "loss_curve": losses,
                "straightness": round(RectifiedFlow.path_straightness(traj), 4),
            }
            print(
                f"Exported {ds:15s} [{opt_name:5s}] final_loss={np.mean(losses[-5:]):.4f} "
                f"straightness={checkpoints[opt_name]['straightness']}"
            )

        flow_models[ds] = {
            "target_points": target_preview,
            "checkpoints": checkpoints,
        }

    pca_surface = compute_real_pca_landscape()
    print("Exported real FlowMLP PCA loss surface (29x29 grid + SGD/AdamW/Muon paths).")

    out_path = Path(__file__).resolve().parent.parent / "web" / "public" / "data" / "vortex_artifacts.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "0.1.0",
        "flow_models": flow_models,
        "pca_landscape": pca_surface,
    }
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Wrote {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
