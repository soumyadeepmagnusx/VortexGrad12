# Changelog

All notable changes to **VortexGrad** are documented here.

## [1.0.0] — Obsidian Mechanics Lab & Extended Engine

### Added
- **Tensor Engine (`vortexgrad/tensor.py`):** Added differentiable `abs()`, `square()`, and `norm()` (L2/Frobenius) operations verified against finite-difference gradient checks.
- **Neural Modules (`vortexgrad/nn.py`):** Added `LayerNorm`, `RMSNorm`, `ScaledDotProductAttention` (with causal masking), `Embedding`, and `Module.num_parameters()`.
- **Optimization & Scheduling (`vortexgrad/optim.py`):** Added `CosineAnnealingLR` (supporting `Muon` auxiliary AdamW) and global `clip_grad_norm_`.
- **Rectified Flow (`vortexgrad/flow.py`):** Added `RectifiedFlow.sample_from_prior()` for one-line Gaussian prior ODE generation.
- **Benchmarks & Tests:** Added `scripts/benchmark_optimizers.py` and `tests/test_edge_cases.py` covering error guards, nested `no_grad()`, and `state_dict` persistence.
- **Obsidian Web Lab (`web/`):** Built React 18 + React Three Fiber + Tailwind workbench with `LossTerrain` (Rosenbrock, Beale, Himmelblau, Saddle Ravine + topographic contour shader), `DagPulse` (live sliders, `#FF4D00` gradient pulses, reset button), `FlowScrubber` (1,600 particles, Euler/RK2, vector field, trajectory paths, target manifold ghost overlay), and global keyboard shortcuts (`Space`, `R`, `[`/`]`, `1`–`3`, `H`).

## [0.1.0] — Initial Release
- Reverse-mode NumPy `Tensor` autograd core with `_unbroadcast`, batched matmul, `SiLU`, `GELU`, `softmax`, `cross_entropy`, `Muon` (Newton-Schulz 5-step), `AdamW`, `Lion`, `SGD`, and `RectifiedFlow`.
