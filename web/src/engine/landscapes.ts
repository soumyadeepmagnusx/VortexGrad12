import type { PcaLandscapeData } from "../types";

export type TerrainKey = "saddle_cliff" | "himmelblau" | "rosenbrock" | "rastrigin" | "real_pca";

export type OptRaceKey = "SGD" | "Momentum" | "AdamW" | "Lion" | "Spectral";

export interface OptimizerMeta {
  key: OptRaceKey;
  label: string;
  color: string;
  hex: number;
  note: string;
}

export const ANALYTIC_OPTIMIZERS: OptimizerMeta[] = [
  { key: "SGD", label: "SGD", color: "#ef4444", hex: 0xef4444, note: "Raw gradient descent" },
  { key: "Momentum", label: "Nesterov", color: "#f59e0b", hex: 0xf59e0b, note: "Lookahead momentum" },
  { key: "AdamW", label: "AdamW", color: "#00f0ff", hex: 0x00f0ff, note: "Adaptive moments" },
  { key: "Lion", label: "Lion", color: "#a855f7", hex: 0xa855f7, note: "Sign momentum" },
  {
    key: "Spectral",
    label: "Spectral-NS",
    color: "#10b981",
    hex: 0x10b981,
    note: "Unit-norm momentum (2D Muon limit)",
  },
];

export interface TerrainSpec {
  key: TerrainKey;
  title: string;
  subtitle: string;
  range: number;
  heightScale: number;
  defaultStart: [number, number];
  eval: (x: number, y: number) => { loss: number; gx: number; gy: number };
}

export const ANALYTIC_TERRAINS: Record<Exclude<TerrainKey, "real_pca">, TerrainSpec> = {
  saddle_cliff: {
    key: "saddle_cliff",
    title: "Saddle Ravine + Cliff",
    subtitle: "Non-convex saddle with curved valley and steep lateral walls",
    range: 2.6,
    heightScale: 0.72,
    defaultStart: [-1.85, 1.55],
    eval(x, y) {
      // f(x, y) = 0.25*(x^2 - y)^2 + 0.18*(y^2 - 1.2)^2 + 0.15*sin(1.8*x)*cos(1.5*y) + 0.08*(x-1.2)^2
      const a = x * x - y;
      const b = y * y - 1.2;
      const sx = Math.sin(1.8 * x);
      const cx = Math.cos(1.8 * x);
      const sy = Math.sin(1.5 * y);
      const cy = Math.cos(1.5 * y);
      const raw = 0.25 * a * a + 0.18 * b * b + 0.15 * sx * cy + 0.08 * (x - 1.2) * (x - 1.2);
      const gx = a * x + 0.27 * cx * cy + 0.16 * (x - 1.2);
      const gy = -0.5 * a + 0.72 * b * y - 0.225 * sx * sy;
      return { loss: Math.log1p(Math.max(0, raw)), gx: gx / (1 + Math.max(0, raw)), gy: gy / (1 + Math.max(0, raw)) };
    },
  },
  himmelblau: {
    key: "himmelblau",
    title: "Himmelblau Quad-Basin",
    subtitle: "4 symmetric global minima separated by sharp ridges",
    range: 4.5,
    heightScale: 0.52,
    defaultStart: [-0.25, -0.35],
    eval(x, y) {
      const u = x * x + y - 11;
      const v = x + y * y - 7;
      const raw = (u * u + v * v) * 0.025;
      const gx = (4 * x * u + 2 * v) * 0.025;
      const gy = (2 * u + 4 * y * v) * 0.025;
      const denom = 1 + raw;
      return { loss: Math.log1p(raw), gx: gx / denom, gy: gy / denom };
    },
  },
  rosenbrock: {
    key: "rosenbrock",
    title: "Rosenbrock Banana Canyon",
    subtitle: "Narrow curved valley where naive SGD oscillates across walls",
    range: 2.2,
    heightScale: 0.56,
    defaultStart: [-1.5, 1.8],
    eval(x, y) {
      const t1 = 1 - x;
      const t2 = y - x * x;
      const raw = (t1 * t1 + 18 * t2 * t2) * 0.12;
      const gx = (-2 * t1 - 72 * x * t2) * 0.12;
      const gy = 36 * t2 * 0.12;
      const denom = 1 + raw;
      return { loss: Math.log1p(raw), gx: gx / denom, gy: gy / denom };
    },
  },
  rastrigin: {
    key: "rastrigin",
    title: "Rastrigin Eggcrate Traps",
    subtitle: "Highly multimodal basin testing local-minima escape",
    range: 3.2,
    heightScale: 0.65,
    defaultStart: [-2.45, 2.35],
    eval(x, y) {
      const k = 2 * Math.PI;
      const raw = 0.25 * (2 + 0.55 * (x * x + y * y) - 0.8 * (Math.cos(k * x * 0.7) + Math.cos(k * y * 0.7)));
      const gx = 0.25 * (1.1 * x + 0.8 * 0.7 * k * Math.sin(k * x * 0.7));
      const gy = 0.25 * (1.1 * y + 0.8 * 0.7 * k * Math.sin(k * y * 0.7));
      return { loss: raw, gx, gy };
    },
  },
};

export interface RaceStep {
  x: number;
  y: number;
  loss: number;
}

export function simulateAnalyticRace(
  terrain: TerrainSpec,
  start: [number, number],
  lrScale: number,
  steps = 160
): Record<OptRaceKey, RaceStep[]> {
  const results = {} as Record<OptRaceKey, RaceStep[]>;
  const clamp = (v: number) => Math.max(-terrain.range, Math.min(terrain.range, v));

  for (const opt of ANALYTIC_OPTIMIZERS) {
    let x = start[0];
    let y = start[1];
    let mx = 0;
    let my = 0;
    let vx = 0;
    let vy = 0;
    const traj: RaceStep[] = [{ x, y, loss: terrain.eval(x, y).loss }];

    for (let t = 1; t <= steps; t++) {
      const { gx, gy } = terrain.eval(x, y);
      if (opt.key === "SGD") {
        const lr = 0.08 * lrScale;
        x -= lr * gx;
        y -= lr * gy;
      } else if (opt.key === "Momentum") {
        const lr = 0.065 * lrScale;
        const beta = 0.88;
        mx = beta * mx + gx;
        my = beta * my + gy;
        x -= lr * (gx + beta * mx);
        y -= lr * (gy + beta * my);
      } else if (opt.key === "AdamW") {
        const lr = 0.095 * lrScale;
        const b1 = 0.9;
        const b2 = 0.99;
        mx = b1 * mx + (1 - b1) * gx;
        my = b1 * my + (1 - b1) * gy;
        vx = b2 * vx + (1 - b2) * gx * gx;
        vy = b2 * vy + (1 - b2) * gy * gy;
        const mhx = mx / (1 - b1 ** t);
        const mhy = my / (1 - b1 ** t);
        const vhx = vx / (1 - b2 ** t);
        const vhy = vy / (1 - b2 ** t);
        x -= lr * (mhx / (Math.sqrt(vhx) + 1e-6));
        y -= lr * (mhy / (Math.sqrt(vhy) + 1e-6));
      } else if (opt.key === "Lion") {
        const lr = 0.055 * lrScale;
        const ux = 0.9 * mx + 0.1 * gx;
        const uy = 0.9 * my + 0.1 * gy;
        x -= lr * Math.sign(ux);
        y -= lr * Math.sign(uy);
        mx = 0.98 * mx + 0.02 * gx;
        my = 0.98 * my + 0.02 * gy;
      } else if (opt.key === "Spectral") {
        // 2D vector limit of Muon: Nesterov momentum normalized to unit Frobenius sphere
        const lr = 0.078 * lrScale;
        const beta = 0.9;
        mx = beta * mx + gx;
        my = beta * my + gy;
        const ux = gx + beta * mx;
        const uy = gy + beta * my;
        const norm = Math.hypot(ux, uy) + 1e-8;
        const stepScale = Math.min(1.0, norm * 2.5);
        x -= lr * stepScale * (ux / norm);
        y -= lr * stepScale * (uy / norm);
      }
      x = clamp(x);
      y = clamp(y);
      traj.push({ x, y, loss: terrain.eval(x, y).loss });
    }
    results[opt.key] = traj;
  }
  return results;
}

export function buildPcaInterpolator(pca: PcaLandscapeData): {
  rangeX: number;
  rangeY: number;
  sampleLoss: (nx: number, ny: number) => number;
  mapPoint: (x: number, y: number) => [number, number];
} {
  const { xmin, xmax, ymin, ymax } = pca.bounds;
  const cx = 0.5 * (xmin + xmax);
  const cy = 0.5 * (ymin + ymax);
  const hx = Math.max(0.5 * (xmax - xmin), 1e-4);
  const hy = Math.max(0.5 * (ymax - ymin), 1e-4);
  const n = pca.grid_n;

  const sampleLoss = (nx: number, ny: number): number => {
    // nx, ny in [-2.5, 2.5] mapped to grid [0, n-1]
    const u = ((nx / 2.5 + 1) * 0.5) * (n - 1);
    const v = ((ny / 2.5 + 1) * 0.5) * (n - 1);
    const ix = Math.max(0, Math.min(n - 2, Math.floor(u)));
    const iy = Math.max(0, Math.min(n - 2, Math.floor(v)));
    const fx = Math.max(0, Math.min(1, u - ix));
    const fy = Math.max(0, Math.min(1, v - iy));
    const z00 = pca.z[iy][ix];
    const z10 = pca.z[iy][ix + 1];
    const z01 = pca.z[iy + 1][ix];
    const z11 = pca.z[iy + 1][ix + 1];
    const top = z00 * (1 - fx) + z10 * fx;
    const bot = z01 * (1 - fx) + z11 * fx;
    return top * (1 - fy) + bot * fy;
  };

  const mapPoint = (x: number, y: number): [number, number] => [
    ((x - cx) / hx) * 2.5,
    ((y - cy) / hy) * 2.5,
  ];

  return { rangeX: 2.5, rangeY: 2.5, sampleLoss, mapPoint };
}
