export type SurfaceKey = "rosenbrock" | "beale" | "himmelblau" | "saddle" | "ackley" | "camel";

export interface SurfaceEval {
  loss: number;
  gx: number;
  gy: number;
}

export interface SurfaceSpec {
  key: SurfaceKey;
  label: string;
  formula: string;
  domain: number;
  defaultStart: [number, number];
  minima: [number, number][];
  heightScale: number;
  eval: (x: number, y: number) => SurfaceEval;
  toElevation: (loss: number) => number;
}

export const SURFACES: Record<SurfaceKey, SurfaceSpec> = {
  rosenbrock: {
    key: "rosenbrock",
    label: "Rosenbrock Valley",
    formula: "f(x,y) = (1 - x)² + 25(y - x²)²",
    domain: 2.2,
    defaultStart: [-1.45, 1.85],
    minima: [[1, 1]],
    heightScale: 0.42,
    eval(x: number, y: number): SurfaceEval {
      const b = 25;
      const t1 = 1 - x;
      const t2 = y - x * x;
      const loss = t1 * t1 + b * t2 * t2;
      const gx = -2 * t1 - 4 * b * x * t2;
      const gy = 2 * b * t2;
      return { loss, gx, gy };
    },
    toElevation(loss: number): number {
      return Math.log1p(loss * 0.35) * 0.42;
    },
  },
  beale: {
    key: "beale",
    label: "Beale Function",
    formula: "f(x,y) = Σᵢ (cᵢ - x(1 - yⁱ))²",
    domain: 3.4,
    defaultStart: [-2.1, -1.6],
    minima: [[3, 0.5]],
    heightScale: 0.34,
    eval(x: number, y: number): SurfaceEval {
      const y2 = y * y;
      const y3 = y2 * y;
      const a = 1.5 - x + x * y;
      const b = 2.25 - x + x * y2;
      const c = 2.625 - x + x * y3;
      const loss = a * a + b * b + c * c;
      const gx = 2 * a * (-1 + y) + 2 * b * (-1 + y2) + 2 * c * (-1 + y3);
      const gy = 2 * a * x + 4 * b * x * y + 6 * c * x * y2;
      return { loss, gx, gy };
    },
    toElevation(loss: number): number {
      return Math.log1p(loss * 0.14) * 0.34;
    },
  },
  himmelblau: {
    key: "himmelblau",
    label: "Himmelblau's Function",
    formula: "f(x,y) = (x² + y - 11)² + (x + y² - 7)²",
    domain: 4.5,
    defaultStart: [-0.45, -0.55],
    minima: [
      [3.0, 2.0],
      [-2.805118, 3.131312],
      [-3.77931, -3.283186],
      [3.584428, -1.848126],
    ],
    heightScale: 0.36,
    eval(x: number, y: number): SurfaceEval {
      const u = x * x + y - 11;
      const v = x + y * y - 7;
      const loss = u * u + v * v;
      const gx = 4 * x * u + 2 * v;
      const gy = 2 * u + 4 * y * v;
      return { loss, gx, gy };
    },
    toElevation(loss: number): number {
      return Math.log1p(loss * 0.12) * 0.36;
    },
  },
  saddle: {
    key: "saddle",
    label: "Saddle Ravine",
    formula: "f(x,y) = 0.4(x²-y)² + 0.15(y²-1)² + 0.08(x-1)²",
    domain: 2.5,
    defaultStart: [-1.8, -1.4],
    minima: [[1, 1]],
    heightScale: 0.45,
    eval(x: number, y: number): SurfaceEval {
      const a = x * x - y;
      const b = y * y - 1;
      const c = x - 1;
      const loss = 0.4 * a * a + 0.15 * b * b + 0.08 * c * c;
      const gx = 1.6 * a * x + 0.16 * c;
      const gy = -0.8 * a + 0.6 * b * y;
      return { loss, gx, gy };
    },
    toElevation(loss: number): number {
      return Math.log1p(loss * 0.55) * 0.45;
    },
  },
  ackley: {
    key: "ackley",
    label: "Ackley Funnel",
    formula: "f(x,y) = -20e^(-0.2r) - e^(0.5(cos2πx+cos2πy)) + e + 20",
    domain: 3.5,
    defaultStart: [-2.2, 1.85],
    minima: [[0, 0]],
    heightScale: 0.48,
    eval(x: number, y: number): SurfaceEval {
      const k = 2 * Math.PI;
      const r = Math.sqrt(0.5 * (x * x + y * y) + 1e-10);
      const e1 = Math.exp(-0.2 * r);
      const e2 = Math.exp(0.5 * (Math.cos(k * x) + Math.cos(k * y)));
      const loss = Math.max(0, -20 * e1 - e2 + Math.E + 20);
      const gx = (2 * e1 * x) / r + Math.PI * e2 * Math.sin(k * x);
      const gy = (2 * e1 * y) / r + Math.PI * e2 * Math.sin(k * y);
      return { loss, gx, gy };
    },
    toElevation(loss: number): number {
      return loss * 0.11;
    },
  },
  camel: {
    key: "camel",
    label: "Three-Hump Camel",
    formula: "f(x,y) = 2x² - 1.05x⁴ + x⁶/6 + xy + y²",
    domain: 2.3,
    defaultStart: [-1.85, 1.4],
    minima: [[0, 0]],
    heightScale: 0.44,
    eval(x: number, y: number): SurfaceEval {
      const x2 = x * x;
      const x4 = x2 * x2;
      const loss = Math.max(0, 2 * x2 - 1.05 * x4 + (x4 * x2) / 6 + x * y + y * y);
      const gx = 4 * x - 4.2 * x2 * x + x4 * x + y;
      const gy = x + 2 * y;
      return { loss, gx, gy };
    },
    toElevation(loss: number): number {
      return Math.log1p(loss * 0.45) * 0.44;
    },
  },
};

export function domainToWorld(x: number, y: number, loss: number, spec: SurfaceSpec): [number, number, number] {
  const span = 3.2;
  const wx = (x / spec.domain) * span;
  const wz = (y / spec.domain) * span;
  const wy = spec.toElevation(loss);
  return [wx, wy, wz];
}

export function worldToDomain(wx: number, wz: number, spec: SurfaceSpec): [number, number] {
  const span = 3.2;
  const clamp = (v: number) => Math.max(-spec.domain * 0.96, Math.min(spec.domain * 0.96, v));
  return [clamp((wx / span) * spec.domain), clamp((wz / span) * spec.domain)];
}
