# Contributing to VortexGrad

Thank you for helping improve **VortexGrad**!

## Development Setup

1. **Python Engine (`vortexgrad/`):**
   ```bash
   python -m venv .venv
   pip install -r requirements.txt
   python -m unittest discover -s tests -v
   ```
   All new `Tensor` or `Module` ops must include central finite-difference numerical gradient checks using `assert_gradcheck` in `tests/`.

2. **Web Mechanics Lab (`web/`):**
   ```bash
   cd web
   npm install
   npm run dev
   npm run build
   ```
   Keep the frontend 100% client-side (`src/math/` + `src/components/`) with zero TypeScript errors (`tsc --noEmit`).

## Commit Guidelines

- Keep commits focused and atomic (`feat(tensor): ...`, `feat(nn): ...`, `feat(optim): ...`, `test(...): ...`, `docs(...): ...`).
- Verify `python -m unittest discover -s tests -v` and `cd web && npm run build` pass before opening a PR.
