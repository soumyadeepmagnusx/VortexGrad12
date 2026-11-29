export type ManifoldKey = "two_moons" | "swiss_roll" | "concentric_rings";
export type FlowSolver = "euler" | "rk2";

export interface FlowSimulation {
  particleCount: number;
  steps: number;
  // frames[step] holds interleaved [x0, y0, x1, y1, ...] for all particles
  frames: Float32Array[];
  samplePaths: [number, number][][];
  anchors: Float32Array;
}

function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return Math.max(1e-7, s / 4294967296);
  };
}

function sampleAnchors(manifold: ManifoldKey, count = 160): Float32Array {
  const rand = makeRng(2026);
  const out = new Float32Array(count * 2);

  for (let i = 0; i < count; i++) {
    let x = 0;
    let y = 0;
    if (manifold === "two_moons") {
      const upper = i % 2 === 0;
      const a = rand() * Math.PI;
      if (upper) {
        x = Math.cos(a) - 0.5;
        y = Math.sin(a) - 0.25;
      } else {
        x = 1 - Math.cos(a) - 0.5;
        y = 0.5 - Math.sin(a) - 0.25;
      }
      x *= 1.55;
      y *= 1.55;
    } else if (manifold === "swiss_roll") {
      const u = (i / count) * 0.88 + 0.12;
      const theta = u * 3.4 * Math.PI;
      const r = 0.14 * theta;
      x = r * Math.cos(theta);
      y = r * Math.sin(theta);
    } else {
      const ring = i % 3;
      const r = ring === 0 ? 0.52 : ring === 1 ? 1.15 : 1.78;
      const a = rand() * Math.PI * 2;
      x = r * Math.cos(a);
      y = r * Math.sin(a);
    }
    const n1 = Math.sqrt(-2 * Math.log(rand())) * Math.cos(2 * Math.PI * rand());
    const n2 = Math.sqrt(-2 * Math.log(rand())) * Math.cos(2 * Math.PI * rand());
    out[i * 2] = x + n1 * 0.035;
    out[i * 2 + 1] = y + n2 * 0.035;
  }

  return out;
}

/**
 * Exact marginal Rectified Flow velocity v*(x, t) = E[x1 - x0 | X_t = x]
 * under straight-line coupling between N(0, sigma0^2 I) and manifold anchors.
 */
export function evalVelocity(
  x: number,
  y: number,
  t: number,
  anchors: Float32Array,
  sigma0 = 0.85
): [number, number] {
  const m = anchors.length / 2;
  const oneMinusT = Math.max(1 - t, 0.035);
  const varT = Math.max(Math.pow(oneMinusT, 2.45) * sigma0 * sigma0, 0.0022);
  const invTwoVar = 0.5 / varT;

  let maxLog = -Infinity;
  const logs = new Float64Array(m);
  for (let k = 0; k < m; k++) {
    const dx = x - t * anchors[k * 2];
    const dy = y - t * anchors[k * 2 + 1];
    const lw = -(dx * dx + dy * dy) * invTwoVar;
    logs[k] = lw;
    if (lw > maxLog) maxLog = lw;
  }

  let sumW = 0;
  let vxSum = 0;
  let vySum = 0;
  for (let k = 0; k < m; k++) {
    const w = Math.exp(logs[k] - maxLog);
    sumW += w;
    vxSum += w * ((anchors[k * 2] - x) / oneMinusT);
    vySum += w * ((anchors[k * 2 + 1] - y) / oneMinusT);
  }
  return [vxSum / sumW, vySum / sumW];
}

export function buildFlowSimulation(
  manifold: ManifoldKey,
  solver: FlowSolver,
  particleCount = 1600,
  steps = 40
): FlowSimulation {
  const rand = makeRng(42);
  const anchors = sampleAnchors(manifold, 160);
  const sigma0 = 0.85;

  const init = new Float32Array(particleCount * 2);
  for (let i = 0; i < particleCount; i++) {
    const u1 = rand();
    const u2 = rand();
    const r = sigma0 * Math.sqrt(-2 * Math.log(u1));
    init[i * 2] = r * Math.cos(2 * Math.PI * u2);
    init[i * 2 + 1] = r * Math.sin(2 * Math.PI * u2);
  }

  const frames: Float32Array[] = [init];
  const dt = 1 / steps;

  for (let s = 0; s < steps; s++) {
    const t0 = s * dt;
    const t1 = Math.min(0.995, (s + 1) * dt);
    const prev = frames[s];
    const next = new Float32Array(particleCount * 2);

    for (let i = 0; i < particleCount; i++) {
      const px = prev[i * 2];
      const py = prev[i * 2 + 1];
      const [v1x, v1y] = evalVelocity(px, py, t0, anchors, sigma0);

      if (solver === "euler") {
        next[i * 2] = px + dt * v1x;
        next[i * 2 + 1] = py + dt * v1y;
      } else {
        const mx = px + 0.5 * dt * v1x;
        const my = py + 0.5 * dt * v1y;
        const [v2x, v2y] = evalVelocity(mx, my, 0.5 * (t0 + t1), anchors, sigma0);
        next[i * 2] = px + dt * v2x;
        next[i * 2 + 1] = py + dt * v2y;
      }
    }
    frames.push(next);
  }

  // Extract 40 representative trajectory paths
  const samplePaths: [number, number][][] = [];
  const stride = Math.max(1, Math.floor(particleCount / 40));
  for (let i = 0; i < particleCount && samplePaths.length < 40; i += stride) {
    const path: [number, number][] = [];
    for (let s = 0; s <= steps; s++) {
      path.push([frames[s][i * 2], frames[s][i * 2 + 1]]);
    }
    samplePaths.push(path);
  }

  return { particleCount, steps, frames, samplePaths, anchors };
}

export function interpolateFrame(sim: FlowSimulation, t: number, out: Float32Array): void {
  const clamped = Math.max(0, Math.min(1, t));
  const scaled = clamped * sim.steps;
  const s0 = Math.min(sim.steps - 1, Math.floor(scaled));
  const s1 = s0 + 1;
  const alpha = scaled - s0;
  const f0 = sim.frames[s0];
  const f1 = sim.frames[s1];
  for (let i = 0; i < out.length; i++) {
    out[i] = f0[i] * (1 - alpha) + f1[i] * alpha;
  }
}
