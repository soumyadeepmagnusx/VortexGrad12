# Changelog

All notable changes to **VortexGrad** are documented here.

## [1.2.0] — Transformer Blocks, Losses, Warmup Schedulers & Lab Enhancements

### Added
- **Tensor Engine (`vortexgrad/tensor.py`):** Added `clip()`, `sign()`, `huber_loss()`, `binary_cross_entropy_with_logits()`, `l1_loss()`, and `cosine_similarity()`.
- **Neural Modules (`vortexgrad/nn.py`):** Added `kaiming_normal_()`, `zeros_()`, `ones_()`, `SwiGLU`, and multi-head causal `TransformerBlock`.
- **Optimization & Flow (`vortexgrad/optim.py`, `vortexgrad/flow.py`):** Added `AdaGrad`, `WarmupCosineLR`, `"pinwheel"` manifold, and `RectifiedFlow.interpolate()`.
- **Scripts:** Added `scripts/train_sequence_tiny.py` training a causal `TransformerBlock` to `100.0%` next-token accuracy.
- **Obsidian Web Lab (`web/`):** Added the **Three-Hump Camel** terrain, **Softmax Cross-Entropy** DAG preset, `FlowScrubber` particle density selector (`800 / 1600 / 2400`), and hairline timeline progress indicator.

## [1.1.0] — Extended Activations, Regularization, Initializers & UI Telemetry

### Added
- **Tensor Engine (`vortexgrad/tensor.py`):** Added differentiable `leaky_relu()`, `elu()`, `argmax()`, and `accuracy()`.
- **Neural Modules (`vortexgrad/nn.py`):** Added recursive `Module.train()` / `eval()` traversal, `Dropout`, `LeakyReLU`, `ELU`, `xavier_normal_()`, and `orthogonal_()`.
- **Optimization (`vortexgrad/optim.py`):** Added `RMSprop` optimizer and `StepLR` scheduler sharing `_BaseLRScheduler`.
- **Scripts & Docs:** Added `scripts/train_classifier.py` (3-class spiral classification benchmark) and `CONTRIBUTING.md`.
- **Obsidian Web Lab (`web/`):** Added the **Ackley Funnel** surface, live `LEAD` optimizer indicator in `LossTerrain`, and live RMS particle dispersion `σ(t)` readout in `FlowScrubber`.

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
