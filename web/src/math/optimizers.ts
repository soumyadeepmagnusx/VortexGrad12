import type { SurfaceSpec } from "./surfaces";

export type OptimizerId = "muon" | "adamw" | "lion" | "sgd";

export interface OptimizerConfig {
  id: OptimizerId;
  label: string;
  color: string;
  description: string;
}

export const OPTIMIZER_SPECS: OptimizerConfig[] = [
  { id: "muon", label: "Muon", color: "#FFFFFF", description: "Newton-Schulz orthogonalized momentum" },
  { id: "adamw", label: "AdamW", color: "#10B981", description: "Adaptive 1st & 2nd moments + WD" },
  { id: "lion", label: "Lion", color: "#F59E0B", description: "EvoLved sign momentum" },
  { id: "sgd", label: "SGD + Mom", color: "#F43F5E", description: "Heavy-ball momentum" },
];

export interface RacePoint {
  x: number;
  y: number;
  loss: number;
}

export interface RaceParams {
  lr: number;
  momentum: number;
  beta2: number;
  steps?: number;
}

function newtonSchulz2D(ux: number, uy: number): [number, number] {
  // 5-iteration quintic Newton-Schulz on 2x2 diagonal gradient/momentum embedding
  const a = 3.4445;
  const b = -4.775;
  const c = 2.0315;
  const n = Math.hypot(ux, uy);
  if (n < 1e-12) return [0, 0];
  let x0 = ux / n;
  let x1 = uy / n;
  for (let i = 0; i < 5; i++) {
    const a0 = x0 * x0;
    const a1 = x1 * x1;
    x0 = (a + b * a0 + c * a0 * a0) * x0;
    x1 = (a + b * a1 + c * a1 * a1) * x1;
  }
  return [x0, x1];
}

function clipGrad(gx: number, gy: number, maxNorm = 40): [number, number] {
  const n = Math.hypot(gx, gy);
  if (n <= maxNorm || n === 0) return [gx, gy];
  const s = maxNorm / n;
  return [gx * s, gy * s];
}

export function simulateOptimizerRace(
  surface: SurfaceSpec,
  start: [number, number],
  params: RaceParams
): Record<OptimizerId, RacePoint[]> {
  const steps = params.steps ?? 200;
  const clamp = (v: number) => Math.max(-surface.domain, Math.min(surface.domain, v));
  const out = {} as Record<OptimizerId, RacePoint[]>;

  for (const spec of OPTIMIZER_SPECS) {
    let x = clamp(start[0]);
    let y = clamp(start[1]);
    let mx = 0;
    let my = 0;
    let vx = 0;
    let vy = 0;
    const pts: RacePoint[] = [{ x, y, loss: surface.eval(x, y).loss }];

    for (let t = 1; t <= steps; t++) {
      const raw = surface.eval(x, y);
      const [gx, gy] = clipGrad(raw.gx, raw.gy);
      const decay = 0.2 + 0.8 * 0.5 * (1 + Math.cos((Math.PI * t) / steps));

      if (spec.id === "sgd") {
        const sgdLr = params.lr * 0.085;
        mx = params.momentum * mx + gx;
        my = params.momentum * my + gy;
        x -= sgdLr * mx;
        y -= sgdLr * my;
      } else if (spec.id === "adamw") {
        const adamLr = params.lr * 0.95 * decay;
        const b1 = params.momentum;
        const b2 = params.beta2;
        x *= 1 - adamLr * 1e-4;
        y *= 1 - adamLr * 1e-4;
        mx = b1 * mx + (1 - b1) * gx;
        my = b1 * my + (1 - b1) * gy;
        vx = b2 * vx + (1 - b2) * gx * gx;
        vy = b2 * vy + (1 - b2) * gy * gy;
        const mhx = mx / (1 - b1 ** t);
        const mhy = my / (1 - b1 ** t);
        const vhx = vx / (1 - b2 ** t);
        const vhy = vy / (1 - b2 ** t);
        x -= adamLr * (mhx / (Math.sqrt(vhx) + 1e-8));
        y -= adamLr * (mhy / (Math.sqrt(vhy) + 1e-8));
      } else if (spec.id === "lion") {
        const lionLr = params.lr * 0.48 * decay;
        const b1 = Math.min(0.95, params.momentum);
        const b2 = params.beta2;
        const ux = b1 * mx + (1 - b1) * gx;
        const uy = b1 * my + (1 - b1) * gy;
        x -= lionLr * Math.sign(ux);
        y -= lionLr * Math.sign(uy);
        mx = b2 * mx + (1 - b2) * gx;
        my = b2 * my + (1 - b2) * gy;
      } else if (spec.id === "muon") {
        const muonLr = params.lr * 0.72 * decay;
        const beta = params.momentum;
        mx = beta * mx + gx;
        my = beta * my + gy;
        const ux = gx + beta * mx;
        const uy = gy + beta * my;
        const [ox, oy] = newtonSchulz2D(ux, uy);
        const trust = Math.min(1, Math.hypot(ux, uy) * 0.65);
        x -= muonLr * trust * ox;
        y -= muonLr * trust * oy;
      }

      x = clamp(x);
      y = clamp(y);
      pts.push({ x, y, loss: surface.eval(x, y).loss });
    }
    out[spec.id] = pts;
  }

  return out;
}
