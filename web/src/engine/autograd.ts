/**
 * Faithful TypeScript mirror of vortexgrad.Tensor for live browser DAG tracing,
 * forward/backward pulse visualization, and in-browser numerical gradcheck.
 */

export type Matrix = number[][];

export interface DagNodeInfo {
  id: string;
  label: string;
  op: string;
  role: "param" | "input" | "op" | "loss";
  shape: [number, number];
  value: Matrix;
  grad: Matrix;
  gradNorm: number;
  rule: string;
  parents: string[];
  depth: number;
}

export interface DagEdgeInfo {
  from: string;
  to: string;
  gradNorm: number;
}

export interface DagSnapshot {
  preset: DagPresetKey;
  title: string;
  subtitle: string;
  nodes: DagNodeInfo[];
  edges: DagEdgeInfo[];
  lossValue: number;
  gradCheckMaxErr: number;
}

export type DagPresetKey = "mlp_step" | "flow_velocity" | "muon_ns" | "attention_head";

function cloneMat(m: Matrix): Matrix {
  return m.map((r) => [...r]);
}

function zerosLike(m: Matrix): Matrix {
  return m.map((r) => r.map(() => 0));
}

function onesLike(m: Matrix): Matrix {
  return m.map((r) => r.map(() => 1));
}

function addInto(target: Matrix, delta: Matrix): void {
  const rows = target.length;
  const cols = target[0].length;
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      target[i][j] += delta[i][j];
    }
  }
}

function unbroadcast(grad: Matrix, shape: [number, number]): Matrix {
  const [tr, tc] = shape;
  const gr = grad.length;
  const gc = grad[0].length;
  if (gr === tr && gc === tc) return grad;

  const out: Matrix = Array.from({ length: tr }, () => Array(tc).fill(0));
  for (let i = 0; i < gr; i++) {
    const ti = tr === 1 ? 0 : i;
    for (let j = 0; j < gc; j++) {
      const tj = tc === 1 ? 0 : j;
      out[ti][tj] += grad[i][j];
    }
  }
  return out;
}

function broadcastBinary(a: Matrix, b: Matrix, fn: (x: number, y: number) => number): Matrix {
  const rows = Math.max(a.length, b.length);
  const cols = Math.max(a[0].length, b[0].length);
  const out: Matrix = Array.from({ length: rows }, () => Array(cols).fill(0));
  for (let i = 0; i < rows; i++) {
    const ai = a.length === 1 ? 0 : i;
    const bi = b.length === 1 ? 0 : i;
    for (let j = 0; j < cols; j++) {
      const aj = a[0].length === 1 ? 0 : j;
      const bj = b[0].length === 1 ? 0 : j;
      out[i][j] = fn(a[ai][aj], b[bi][bj]);
    }
  }
  return out;
}

function matmulRaw(a: Matrix, b: Matrix): Matrix {
  const m = a.length;
  const k = a[0].length;
  const n = b[0].length;
  const out: Matrix = Array.from({ length: m }, () => Array(n).fill(0));
  for (let i = 0; i < m; i++) {
    for (let p = 0; p < k; p++) {
      const aip = a[i][p];
      for (let j = 0; j < n; j++) {
        out[i][j] += aip * b[p][j];
      }
    }
  }
  return out;
}

function transposeRaw(a: Matrix): Matrix {
  const m = a.length;
  const n = a[0].length;
  const out: Matrix = Array.from({ length: n }, () => Array(m).fill(0));
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      out[j][i] = a[i][j];
    }
  }
  return out;
}

let nextId = 0;

export class VTensor {
  readonly id: string;
  data: Matrix;
  grad: Matrix;
  readonly requiresGrad: boolean;
  readonly op: string;
  readonly label: string;
  readonly role: "param" | "input" | "op" | "loss";
  readonly rule: string;
  readonly parents: VTensor[];
  private backwardFn: () => void = () => {};

  constructor(
    data: Matrix,
    opts?: {
      requiresGrad?: boolean;
      op?: string;
      label?: string;
      role?: "param" | "input" | "op" | "loss";
      rule?: string;
      parents?: VTensor[];
    }
  ) {
    this.id = `n_${nextId++}`;
    this.data = cloneMat(data);
    this.grad = zerosLike(data);
    this.requiresGrad = opts?.requiresGrad ?? false;
    this.op = opts?.op ?? "leaf";
    this.label = opts?.label ?? this.op;
    this.role = opts?.role ?? (this.requiresGrad ? "param" : "input");
    this.rule = opts?.rule ?? "Leaf tensor";
    this.parents = opts?.parents ?? [];
  }

  get shape(): [number, number] {
    return [this.data.length, this.data[0].length];
  }

  private static wrap(
    data: Matrix,
    parents: VTensor[],
    op: string,
    label: string,
    rule: string,
    role: "op" | "loss" = "op"
  ): VTensor {
    const req = parents.some((p) => p.requiresGrad);
    return new VTensor(data, { requiresGrad: req, op, label, role, rule, parents: req ? parents : [] });
  }

  add(other: VTensor, label = "add"): VTensor {
    const out = VTensor.wrap(
      broadcastBinary(this.data, other.data, (x, y) => x + y),
      [this, other],
      "add",
      label,
      "∂L/∂a = Σ ∂L/∂y, ∂L/∂b = Σ ∂L/∂y"
    );
    out.backwardFn = () => {
      if (this.requiresGrad) addInto(this.grad, unbroadcast(out.grad, this.shape));
      if (other.requiresGrad) addInto(other.grad, unbroadcast(out.grad, other.shape));
    };
    return out;
  }

  sub(other: VTensor, label = "sub"): VTensor {
    const out = VTensor.wrap(
      broadcastBinary(this.data, other.data, (x, y) => x - y),
      [this, other],
      "sub",
      label,
      "∂L/∂a = ∂L/∂y, ∂L/∂b = -∂L/∂y"
    );
    out.backwardFn = () => {
      if (this.requiresGrad) addInto(this.grad, unbroadcast(out.grad, this.shape));
      if (other.requiresGrad) {
        addInto(
          other.grad,
          unbroadcast(
            out.grad.map((r) => r.map((v) => -v)),
            other.shape
          )
        );
      }
    };
    return out;
  }

  mul(other: VTensor, label = "mul"): VTensor {
    const out = VTensor.wrap(
      broadcastBinary(this.data, other.data, (x, y) => x * y),
      [this, other],
      "mul",
      label,
      "∂L/∂a = ∂L/∂y ⊙ b, ∂L/∂b = ∂L/∂y ⊙ a"
    );
    out.backwardFn = () => {
      if (this.requiresGrad) {
        const ga = broadcastBinary(out.grad, other.data, (g, b) => g * b);
        addInto(this.grad, unbroadcast(ga, this.shape));
      }
      if (other.requiresGrad) {
        const gb = broadcastBinary(out.grad, this.data, (g, a) => g * a);
        addInto(other.grad, unbroadcast(gb, other.shape));
      }
    };
    return out;
  }

  scale(s: number, label = "scale"): VTensor {
    const out = VTensor.wrap(
      this.data.map((r) => r.map((v) => v * s)),
      [this],
      "scale",
      label,
      `∂L/∂x = ${s.toFixed(3)} · ∂L/∂y`
    );
    out.backwardFn = () => {
      if (this.requiresGrad) {
        addInto(
          this.grad,
          out.grad.map((r) => r.map((v) => v * s))
        );
      }
    };
    return out;
  }

  matmul(other: VTensor, label = "matmul"): VTensor {
    const out = VTensor.wrap(
      matmulRaw(this.data, other.data),
      [this, other],
      "matmul",
      label,
      "∂L/∂A = ∂L/∂C · Bᵀ, ∂L/∂B = Aᵀ · ∂L/∂C"
    );
    out.backwardFn = () => {
      if (this.requiresGrad) {
        addInto(this.grad, matmulRaw(out.grad, transposeRaw(other.data)));
      }
      if (other.requiresGrad) {
        addInto(other.grad, matmulRaw(transposeRaw(this.data), out.grad));
      }
    };
    return out;
  }

  transpose(label = "T"): VTensor {
    const out = VTensor.wrap(transposeRaw(this.data), [this], "transpose", label, "∂L/∂A = (∂L/∂Aᵀ)ᵀ");
    out.backwardFn = () => {
      if (this.requiresGrad) addInto(this.grad, transposeRaw(out.grad));
    };
    return out;
  }

  silu(label = "silu"): VTensor {
    const sig = this.data.map((r) => r.map((x) => 1 / (1 + Math.exp(-x))));
    const outData = this.data.map((r, i) => r.map((x, j) => x * sig[i][j]));
    const out = VTensor.wrap(
      outData,
      [this],
      "silu",
      label,
      "∂L/∂x = ∂L/∂y · σ(x)(1 + x(1 - σ(x)))"
    );
    out.backwardFn = () => {
      if (this.requiresGrad) {
        const g = this.data.map((r, i) =>
          r.map((x, j) => {
            const s = sig[i][j];
            return out.grad[i][j] * s * (1 + x * (1 - s));
          })
        );
        addInto(this.grad, g);
      }
    };
    return out;
  }

  softmaxRows(label = "softmax"): VTensor {
    const probs = this.data.map((row) => {
      const m = Math.max(...row);
      const ex = row.map((v) => Math.exp(v - m));
      const sum = ex.reduce((a, b) => a + b, 0);
      return ex.map((v) => v / sum);
    });
    const out = VTensor.wrap(
      probs,
      [this],
      "softmax",
      label,
      "∂L/∂z = p ⊙ (∂L/∂p - Σ(∂L/∂p ⊙ p))"
    );
    out.backwardFn = () => {
      if (this.requiresGrad) {
        const g = probs.map((pRow, i) => {
          const dot = pRow.reduce((acc, p, j) => acc + p * out.grad[i][j], 0);
          return pRow.map((p, j) => p * (out.grad[i][j] - dot));
        });
        addInto(this.grad, g);
      }
    };
    return out;
  }

  meanSquare(label = "mse"): VTensor {
    const n = this.data.length * this.data[0].length;
    let sum = 0;
    for (const row of this.data) {
      for (const v of row) sum += v * v;
    }
    const out = VTensor.wrap(
      [[sum / n]],
      [this],
      "mse",
      label,
      `∂L/∂e = (2 / ${n}) · e · ∂L/∂L`,
      "loss"
    );
    out.backwardFn = () => {
      if (this.requiresGrad) {
        const factor = (2 * out.grad[0][0]) / n;
        addInto(
          this.grad,
          this.data.map((r) => r.map((v) => factor * v))
        );
      }
    };
    return out;
  }

  meanAll(label = "mean"): VTensor {
    const n = this.data.length * this.data[0].length;
    let sum = 0;
    for (const row of this.data) for (const v of row) sum += v;
    const out = VTensor.wrap([[sum / n]], [this], "mean", label, `∂L/∂x = ∂L/∂y / ${n}`, "loss");
    out.backwardFn = () => {
      if (this.requiresGrad) {
        const g = out.grad[0][0] / n;
        addInto(
          this.grad,
          this.data.map((r) => r.map(() => g))
        );
      }
    };
    return out;
  }

  backward(): VTensor[] {
    const topo: VTensor[] = [];
    const visited = new Set<string>();
    const visit = (n: VTensor): void => {
      if (visited.has(n.id)) return;
      visited.add(n.id);
      for (const p of n.parents) visit(p);
      topo.push(n);
    };
    visit(this);
    this.grad = onesLike(this.data);
    for (let i = topo.length - 1; i >= 0; i--) {
      topo[i].backwardFn();
    }
    return topo;
  }
}

function frobNorm(m: Matrix): number {
  let s = 0;
  for (const r of m) for (const v of r) s += v * v;
  return Math.sqrt(s);
}

export function buildDagPreset(preset: DagPresetKey, gain = 1.0): DagSnapshot {
  nextId = 0;
  let root: VTensor;
  let title = "";
  let subtitle = "";

  const buildGraph = (gScale: number): VTensor => {
    if (preset === "mlp_step") {
      title = "2-Layer SiLU MLP + MSE Loss";
      subtitle = "Forward activations → reverse-mode Jacobian vector products back to W₁, W₂";
      const x = new VTensor([[1.2 * gScale, -0.7]], { requiresGrad: false, label: "x_in", role: "input" });
      const w1 = new VTensor(
        [
          [0.65, -0.42, 0.88],
          [-0.51, 0.93, 0.24],
        ],
        { requiresGrad: true, label: "W1" }
      );
      const b1 = new VTensor([[0.1, -0.2, 0.15]], { requiresGrad: true, label: "b1" });
      const w2 = new VTensor(
        [
          [0.72, -0.35],
          [-0.64, 0.81],
          [0.44, 0.52],
        ],
        { requiresGrad: true, label: "W2" }
      );
      const yTrue = new VTensor([[1.0, -0.5]], { requiresGrad: false, label: "y_target", role: "input" });
      const h1 = x.matmul(w1, "x@W1").add(b1, "z1=xW1+b1").silu("h1=SiLU(z1)");
      const pred = h1.matmul(w2, "y_hat=h1@W2");
      return pred.sub(yTrue, "err=y_hat-y").meanSquare("MSE_Loss");
    }

    if (preset === "flow_velocity") {
      title = "Rectified Flow Velocity Objective";
      subtitle = "v_θ(x_t, t) matches straight transport target (x₁ - x₀) along t ∈ [0, 1]";
      const xt = new VTensor([[0.45 * gScale, -0.82, 0.6]], { requiresGrad: false, label: "[x_t, t]", role: "input" });
      const target = new VTensor([[1.1, 0.75]], { requiresGrad: false, label: "v*=x1-x0", role: "input" });
      const wIn = new VTensor(
        [
          [0.5, -0.6, 0.4],
          [0.7, 0.3, -0.5],
          [-0.2, 0.8, 0.6],
        ],
        { requiresGrad: true, label: "W_in" }
      );
      const wSkip = new VTensor(
        [
          [0.35, -0.25, 0.55],
          [0.2, 0.45, -0.3],
          [-0.4, 0.25, 0.5],
        ],
        { requiresGrad: true, label: "W_res" }
      );
      const wOut = new VTensor(
        [
          [0.8, -0.4],
          [0.3, 0.7],
          [-0.5, 0.6],
        ],
        { requiresGrad: true, label: "W_out" }
      );
      const h0 = xt.matmul(wIn, "h0=xt@W_in").silu("a0=SiLU(h0)");
      const hRes = h0.matmul(wSkip, "res=a0@W_res").silu("a1=SiLU(res)").add(h0, "h1=h0+a1");
      const vPred = hRes.matmul(wOut, "v_theta");
      return vPred.sub(target, "v_err").meanSquare("Flow_Loss");
    }

    if (preset === "muon_ns") {
      title = "Muon Quintic Newton-Schulz Orthogonalizer";
      subtitle = "One differentiable iteration Xₖ₊₁ = aX + (bA + cA²)X driving singular values → 1";
      const x0 = new VTensor(
        [
          [0.72 * gScale, 0.28],
          [-0.19, 0.61],
        ],
        { requiresGrad: true, label: "X_norm" }
      );
      const xT = x0.transpose("X^T");
      const aMat = x0.matmul(xT, "A=X@X^T");
      const aSq = aMat.matmul(aMat, "A^2");
      const bTerm = aMat.scale(-4.775, "b*A").add(aSq.scale(2.0315, "c*A^2"), "B=bA+cA^2");
      const xNext = x0.scale(3.4445, "a*X").add(bTerm.matmul(x0, "B@X"), "X_next");
      const gram = xNext.matmul(xNext.transpose("X_next^T"), "G_out");
      const eye = new VTensor(
        [
          [1, 0],
          [0, 1],
        ],
        { requiresGrad: false, label: "I_2", role: "input" }
      );
      return gram.sub(eye, "G_out - I").meanSquare("Ortho_Loss");
    }

    title = "Scaled Dot-Product Attention Head";
    subtitle = "Query-Key similarity → row-wise Softmax → Value mixing → scalar loss";
    const q = new VTensor(
      [
        [0.9 * gScale, -0.4],
        [0.2, 0.85],
      ],
      { requiresGrad: true, label: "Q" }
    );
    const k = new VTensor(
      [
        [0.75, 0.3],
        [-0.5, 0.9],
      ],
      { requiresGrad: true, label: "K" }
    );
    const v = new VTensor(
      [
        [1.1, -0.6],
        [0.3, 0.95],
      ],
      { requiresGrad: true, label: "V" }
    );
    const target = new VTensor(
      [
        [0.6, 0.2],
        [0.4, 0.5],
      ],
      { requiresGrad: false, label: "Target", role: "input" }
    );
    const scores = q.matmul(k.transpose("K^T"), "Q@K^T").scale(1 / Math.SQRT2, "scale");
    const attn = scores.softmaxRows("Attn=softmax");
    const ctx = attn.matmul(v, "Ctx=Attn@V");
    return ctx.sub(target, "err").meanSquare("Attn_Loss");
  };

  root = buildGraph(gain);
  const topo = root.backward();

  // Compute topological depth (longest path from leaves)
  const depthMap = new Map<string, number>();
  for (const node of topo) {
    if (node.parents.length === 0) {
      depthMap.set(node.id, 0);
    } else {
      const d = 1 + Math.max(...node.parents.map((p) => depthMap.get(p.id) ?? 0));
      depthMap.set(node.id, d);
    }
  }

  const nodes: DagNodeInfo[] = topo.map((n) => ({
    id: n.id,
    label: n.label,
    op: n.op,
    role: n.role,
    shape: n.shape,
    value: cloneMat(n.data),
    grad: cloneMat(n.grad),
    gradNorm: frobNorm(n.grad),
    rule: n.rule,
    parents: n.parents.map((p) => p.id),
    depth: depthMap.get(n.id) ?? 0,
  }));

  const edges: DagEdgeInfo[] = [];
  for (const n of topo) {
    for (const p of n.parents) {
      edges.push({ from: p.id, to: n.id, gradNorm: frobNorm(p.grad) });
    }
  }

  // Live numerical finite-difference verification on all leaf parameters
  const leaves = topo.filter((n) => n.parents.length === 0 && n.requiresGrad);
  const eps = 1e-5;
  let maxErr = 0;

  for (let lIdx = 0; lIdx < leaves.length; lIdx++) {
    const analytic = cloneMat(leaves[lIdx].grad);
    const [rows, cols] = leaves[lIdx].shape;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const evalPerturbed = (delta: number): number => {
          const prevCounter = nextId;
          nextId = 0;
          const g2 = buildGraph(gain);
          const topo2 = collectNodes(g2);
          const leaves2 = topo2.filter((n) => n.parents.length === 0 && n.requiresGrad);
          leaves2[lIdx].data[r][c] += delta;
          const out = recomputeFromLeaves(g2);
          nextId = prevCounter;
          return out;
        };
        const lp = evalPerturbed(eps);
        const lm = evalPerturbed(-eps);
        const numG = (lp - lm) / (2 * eps);
        maxErr = Math.max(maxErr, Math.abs(analytic[r][c] - numG));
      }
    }
  }

  return {
    preset,
    title,
    subtitle,
    nodes,
    edges,
    lossValue: root.data[0][0],
    gradCheckMaxErr: maxErr,
  };
}

function collectNodes(root: VTensor): VTensor[] {
  const list: VTensor[] = [];
  const seen = new Set<string>();
  const dfs = (n: VTensor): void => {
    if (seen.has(n.id)) return;
    seen.add(n.id);
    for (const p of n.parents) dfs(p);
    list.push(n);
  };
  dfs(root);
  return list;
}

function recomputeFromLeaves(root: VTensor): number {
  const topo = collectNodes(root);
  for (const n of topo) {
    if (n.parents.length === 0) continue;
    const p = n.parents;
    if (n.op === "add") n.data = broadcastBinary(p[0].data, p[1].data, (a, b) => a + b);
    else if (n.op === "sub") n.data = broadcastBinary(p[0].data, p[1].data, (a, b) => a - b);
    else if (n.op === "mul") n.data = broadcastBinary(p[0].data, p[1].data, (a, b) => a * b);
    else if (n.op === "scale") {
      const s = parseFloat(n.rule.split("∂L/∂x = ")[1]) || 1;
      n.data = p[0].data.map((r) => r.map((v) => v * s));
    } else if (n.op === "matmul") n.data = matmulRaw(p[0].data, p[1].data);
    else if (n.op === "transpose") n.data = transposeRaw(p[0].data);
    else if (n.op === "silu") n.data = p[0].data.map((r) => r.map((x) => x / (1 + Math.exp(-x))));
    else if (n.op === "softmax") {
      n.data = p[0].data.map((row) => {
        const m = Math.max(...row);
        const ex = row.map((v) => Math.exp(v - m));
        const sum = ex.reduce((a, b) => a + b, 0);
        return ex.map((v) => v / sum);
      });
    } else if (n.op === "mse") {
      const len = p[0].data.length * p[0].data[0].length;
      let sum = 0;
      for (const r of p[0].data) for (const v of r) sum += v * v;
      n.data = [[sum / len]];
    } else if (n.op === "mean") {
      const len = p[0].data.length * p[0].data[0].length;
      let sum = 0;
      for (const r of p[0].data) for (const v of r) sum += v;
      n.data = [[sum / len]];
    }
  }
  return root.data[0][0];
}
