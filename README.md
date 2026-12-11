# VortexGrad

> **A clean, from-scratch Tensor autograd engine in NumPy powering Muon (Newton-Schulz) optimization and Rectified Flow Matching—paired with a zero-backend 3D Three.js Observatory.**

[![CI](https://github.com/soumyadeepmagnusx/VortexGrad12/actions/workflows/ci.yml/badge.svg)](https://github.com/soumyadeepmagnusx/VortexGrad12/actions/workflows/ci.yml)
[![Deploy Observatory](https://github.com/soumyadeepmagnusx/VortexGrad12/actions/workflows/deploy-pages.yml/badge.svg)](https://github.com/soumyadeepmagnusx/VortexGrad12/actions/workflows/deploy-pages.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](#)
[![Three.js](https://img.shields.io/badge/3D%20Observatory-Three.js%20%2B%20TS-10b981?style=flat-square)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-a855f7?style=flat-square)](LICENSE)

---

## Try the Live Prototype Directly

| Access Method | Direct Launch | Notes |
|---|---|---|
| **Live 3D Observatory (GitHub Pages)** | [**Launch Live Demo →**](https://soumyadeepmagnusx.github.io/VortexGrad12/) | Static WebGL app auto-published from `gh-pages` *(enable `gh-pages` branch in Repo Settings → Pages)* |
| **Instant Browser IDE (StackBlitz)** | [**Open in StackBlitz →**](https://stackblitz.com/github/soumyadeepmagnusx/VortexGrad12/tree/main/web) | Zero setup—boots Vite + Three.js directly in your browser |
| **Cloud Environment (Codespaces)** | [**Launch Codespace →**](https://github.com/codespaces/new?hide_repo_select=true&ref=main&repo=soumyadeepmagnusx/VortexGrad12) | Full Python + Node environment; auto-runs `npm run dev` on port `5173` |
| **One-Click Cloud Host (Vercel)** | [**Deploy to Vercel →**](https://vercel.com/new/clone?repository-url=https%3A%2F%2Fgithub.com%2Fsoumyadeepmagnusx%2FVortexGrad12&root-directory=web) | Clones & hosts `web/` on a public HTTPS URL |

**Or run locally in two commands:**

```bash
git clone https://github.com/soumyadeepmagnusx/VortexGrad12.git
cd VortexGrad12 && python scripts/launch_observatory.py
```

---

## Why VortexGrad?

Most "from-scratch" autograd repos stop at scalar `Value` objects and 2D XOR plots. **VortexGrad** connects a readable, vectorized N-dimensional autograd core directly to modern deep learning primitives and an interactive 3D browser observatory that runs **100% client-side** (ready for GitHub Pages or Vercel with zero backend server):

1. **Clean Reverse-Mode Tensor Autograd (`vortexgrad/tensor.py`)**
   Full N-dimensional NumPy-backed `Tensor` with automatic unbroadcasting (`_unbroadcast`), 1D/2D/batched ND `@` matmul, slicing (`np.add.at`), `SiLU`, `GELU`, `softmax`, `log_softmax`, `cross_entropy`, `no_grad()`, and iterative topological `backward()`—verified with central finite-difference gradient checks.
2. **Modern Optimizers Including Muon (`vortexgrad/optim.py`)**
   Implements `SGD` (Nesterov), `AdamW`, `Lion`, and **`Muon`** (*MomentUm Orthogonalized by Newton-Schulz*), using 5-step quintic Newton-Schulz matrix orthogonalization (`zeropower_via_newtonschulz5`) for 2D weight matrices with an auxiliary `AdamW` fallback for 1D biases.
3. **Rectified Flow Matching (`vortexgrad/flow.py`)**
   Trains a sinusoidal time-conditioned residual `FlowMLP` on straight-line interpolation paths $x_t = (1 - t)x_0 + t x_1$ and samples via Euler or 2nd-order Heun ODE integration.
4. **Zero-Friction Obsidian Mechanics Lab (`web/` — React 18, R3F & Tailwind CSS)**
   - **01 · Loss Terrain (`LossTerrain.tsx`):** React Three Fiber topographic contour shader on Rosenbrock Valley, Beale Function, Himmelblau's Function, and Saddle Ravine—click anywhere on the 3D obsidian surface to drop & race `Muon`, `AdamW`, `Lion`, and `SGD + Momentum` with a live `Log₁₀(Loss)` sparkline.
   - **02 · Autograd DAG (`DagPulse.tsx`):** Interactive SVG computational graph (`MLP Neuron (tanh)`, `Attention Score (Q·Kᵀ)`, `MSE Loss`) with live leaf sliders, animated white forward passes, International Orange `#FF4D00` reverse-topological backward pulses, and hover local derivative rules.
   - **03 · Flow Matching (`FlowScrubber.tsx`):** High-DPI HTML5 Canvas transporting 1,600 particles from Gaussian noise to `Two Moons`, `Swiss Roll`, and `Concentric Rings` via Euler / RK2 integration with toggleable vector fields and trajectory ribbons.

---

## Architecture

```mermaid
flowchart LR
    A["vortexgrad/tensor.py<br/>Reverse-Mode Tensor Engine"] --> B["vortexgrad/nn.py<br/>Linear · FlowMLP · TimeEmbed"]
    A --> C["vortexgrad/optim.py<br/>SGD · AdamW · Lion · Muon (NS-5)"]
    B --> D["vortexgrad/flow.py<br/>RectifiedFlow & Heun ODE"]
    C --> D
    D --> E["scripts/export_demo_data.py<br/>Weights + Real PCA Loss Grid"]
    E -->|vortex_artifacts.json| F["web/ (Three.js + TypeScript)<br/>100% Static 3D Observatory"]
```

---

## Quickstart

### 1. Python Core & Tests

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run finite-difference gradchecks, Muon orthogonalization, and Flow tests
python -m unittest discover -s tests -v
```

Train a Rectified Flow model comparing `Muon` vs `AdamW` from the CLI, or run the full optimizer suite benchmark:

```bash
python scripts/train_flow.py --dataset vortex_spiral --steps 700
python scripts/benchmark_optimizers.py
```

Re-export trained weights and the 2D PCA neural network loss landscape to the web bundle:

```bash
python scripts/export_demo_data.py
```

### 2. Minimal Code Example

```python
import numpy as np
from vortexgrad import FlowMLP, Muon, RectifiedFlow, sample_dataset

rng = np.random.default_rng(42)
data = sample_dataset("vortex_spiral", 2048, rng=rng)
model = FlowMLP(data_dim=2, hidden_dim=64, time_dim=16, num_layers=3)
optimizer = Muon(model.parameters(), lr=0.025, adamw_lr=0.008, momentum=0.9)

for step in range(400):
    batch = data[rng.integers(0, len(data), size=128)]
    optimizer.zero_grad()
    loss = RectifiedFlow.loss(model, batch, rng=rng)
    loss.backward()
    optimizer.step()

samples = RectifiedFlow.sample(model, rng.normal(size=(256, 2)), steps=20, method="heun")
```

### 3. Launch the 3D Web Observatory Locally

```bash
cd web
npm install
npm run dev
```

Build static production bundle (`web/dist/`) for Vercel, Netlify, or GitHub Pages:

```bash
cd web
npm run build
```

**Obsidian Lab Keyboard Shortcuts:** `Space` (Play/Pause) · `R` (Reset) · `[` / `]` (Step Back/Forward) · `1`–`3` (Switch Lab Mode) · `H` (Toggle Inspector Rail).

---

## Observed Muon vs AdamW Rectified Flow Benchmark

Trained in pure `vortexgrad` (`FlowMLP(hidden_dim=64, time_dim=16, num_layers=3)`, 700 steps, batch size 128, cosine LR decay):

| Manifold Dataset | Muon Final Loss | AdamW Final Loss | Muon Path Straightness |
|---|---:|---:|---:|
| `vortex_spiral` | **1.6265** | 1.6305 | 2.7921 |
| `two_moons` | **1.8224** | 1.8504 | 1.5468 |
| `eight_gaussians` | **1.8892** | 1.9127 | 1.6649 |
| `checkerboard` | **1.5963** | 1.6105 | 2.5881 |

---

## Repository Layout

```text
VortexGrad/
├── vortexgrad/
│   ├── __init__.py       # Clean public API exports
│   ├── tensor.py         # Reverse-mode Tensor autograd + unbroadcasting
│   ├── nn.py             # Module, Linear, Dropout, SwiGLU, TransformerBlock, FlowMLP
│   ├── optim.py          # SGD, AdaGrad, RMSprop, AdamW, Lion, Muon, WarmupCosineLR
│   └── flow.py           # 2D manifolds, RectifiedFlow loss & Euler/Heun ODE
├── scripts/
│   ├── train_flow.py     # Muon vs AdamW training CLI benchmark
│   ├── train_classifier.py
│   ├── train_sequence_tiny.py
│   ├── benchmark_optimizers.py
│   ├── launch_observatory.py
│   └── export_demo_data.py
├── tests/
│   ├── test_autograd.py  # Finite-difference gradcheck for all tensor ops
│   ├── test_nn_optim.py  # Newton-Schulz, LayerNorm/Attention gradchecks, XOR
│   ├── test_flow.py      # Rectified Flow training & Chamfer distance checks
│   └── test_edge_cases.py # Error guards, no_grad(), state_dict, clipping & LR
├── web/                  # React 18 + R3F + Tailwind CSS Obsidian Mechanics Lab
│   └── src/
│       ├── math/         # Client-side surfaces, optimizers, autograd & flow ODEs
│       └── components/   # LossTerrain.tsx, DagPulse.tsx, FlowScrubber.tsx
└── .github/workflows/    # CI checks + 1-click GitHub Pages deployment
```

---

## Deploying Your Live Demo on GitHub Pages

This repo ships with [deploy-pages.yml](.github/workflows/deploy-pages.yml) configured with `base: './'`, automatically publishing `web/dist/` to the `gh-pages` branch on every push to `main`:
1. Push this repository to GitHub on branch `main`.
2. Go to **Settings → Pages → Build and deployment → Source** and select **Deploy from a branch** → **`gh-pages`** / **`/ (root)`**.
3. Your interactive 3D Observatory goes live automatically at `https://<your-username>.github.io/<repo-name>/`.

---

## Changelog, Contributing & License

- See [CHANGELOG.md](CHANGELOG.md) for release notes.
- See [CONTRIBUTING.md](CONTRIBUTING.md) for development and test guidelines.
- MIT License — see [LICENSE](LICENSE).
