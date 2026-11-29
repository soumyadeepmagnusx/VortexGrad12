import type { FlowWeights, LinearWeights } from "../types";

function linearForward(x: Float64Array, layer: LinearWeights): Float64Array {
  const outDim = layer.w.length;
  const inDim = layer.w[0].length;
  const out = new Float64Array(outDim);
  for (let i = 0; i < outDim; i++) {
    let sum = layer.b ? layer.b[i] : 0;
    const row = layer.w[i];
    for (let j = 0; j < inDim; j++) {
      sum += x[j] * row[j];
    }
    out[i] = sum;
  }
  return out;
}

function siluInPlace(arr: Float64Array): Float64Array {
  for (let i = 0; i < arr.length; i++) {
    const x = arr[i];
    arr[i] = x / (1 + Math.exp(-x));
  }
  return arr;
}

/** Evaluates v_theta(x, t) using exported Python FlowMLP weights. */
export function evalFlowVelocity(weights: FlowWeights, x: number, y: number, t: number): [number, number] {
  const { data_dim, time_dim, freqs, in_proj, hidden_layers, out_proj } = weights;
  const half = freqs.length;
  const input = new Float64Array(data_dim + time_dim);
  input[0] = x;
  input[1] = y;
  for (let i = 0; i < half; i++) {
    const ang = t * freqs[i];
    input[data_dim + i] = Math.sin(ang);
    input[data_dim + half + i] = Math.cos(ang);
  }

  let h = siluInPlace(linearForward(input, in_proj));
  for (const layer of hidden_layers) {
    const delta = siluInPlace(linearForward(h, layer));
    for (let i = 0; i < h.length; i++) {
      h[i] += delta[i];
    }
  }
  const out = linearForward(h, out_proj);
  return [out[0], out[1]];
}

export type OdeMethod = "euler" | "heun";

/** Integrates dx/dt = v_theta(x, t) from t=0 to t=1 for each initial noise point. */
export function integrateFlowTrajectories(
  weights: FlowWeights,
  initialPoints: [number, number][],
  steps: number,
  method: OdeMethod = "heun"
): [number, number][][] {
  const dt = 1 / steps;
  const trajectories: [number, number][][] = initialPoints.map((p) => [[p[0], p[1]]]);

  for (let s = 0; s < steps; s++) {
    const t0 = s * dt;
    const t1 = Math.min(1, (s + 1) * dt);
    for (let i = 0; i < initialPoints.length; i++) {
      const [px, py] = trajectories[i][s];
      const [v1x, v1y] = evalFlowVelocity(weights, px, py, t0);
      if (method === "euler") {
        trajectories[i].push([px + dt * v1x, py + dt * v1y]);
      } else {
        const mx = px + dt * v1x;
        const my = py + dt * v1y;
        const [v2x, v2y] = evalFlowVelocity(weights, mx, my, t1);
        trajectories[i].push([px + 0.5 * dt * (v1x + v2x), py + 0.5 * dt * (v1y + v2y)]);
      }
    }
  }
  return trajectories;
}

export function computeChamfer(gen: [number, number][], target: [number, number][]): number {
  if (!gen.length || !target.length) return 0;
  let sumG = 0;
  for (const [gx, gy] of gen) {
    let best = Infinity;
    for (const [tx, ty] of target) {
      const d = Math.hypot(gx - tx, gy - ty);
      if (d < best) best = d;
    }
    sumG += best;
  }
  let sumT = 0;
  for (const [tx, ty] of target) {
    let best = Infinity;
    for (const [gx, gy] of gen) {
      const d = Math.hypot(gx - tx, gy - ty);
      if (d < best) best = d;
    }
    sumT += best;
  }
  return 0.5 * (sumG / gen.length + sumT / target.length);
}

export function computeStraightness(trajectories: [number, number][][]): number {
  let arcSum = 0;
  let chordSum = 0;
  for (const traj of trajectories) {
    if (traj.length < 2) continue;
    for (let i = 1; i < traj.length; i++) {
      arcSum += Math.hypot(traj[i][0] - traj[i - 1][0], traj[i][1] - traj[i - 1][1]);
    }
    const last = traj[traj.length - 1];
    chordSum += Math.hypot(last[0] - traj[0][0], last[1] - traj[0][1]);
  }
  return arcSum / Math.max(chordSum, 1e-6);
}

export function seededGaussianPairs(count: number, seed = 2026): [number, number][] {
  let s = seed >>> 0;
  const rand = (): number => {
    s = (1664525 * s + 1013904223) >>> 0;
    return Math.max(1e-7, s / 4294967296);
  };
  const out: [number, number][] = [];
  for (let i = 0; i < count; i++) {
    const u1 = rand();
    const u2 = rand();
    const mag = Math.sqrt(-2 * Math.log(u1));
    out.push([mag * Math.cos(2 * Math.PI * u2), mag * Math.sin(2 * Math.PI * u2)]);
  }
  return out;
}
