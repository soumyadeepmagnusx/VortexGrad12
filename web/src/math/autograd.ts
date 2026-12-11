export type DagPresetId = "mlp_neuron" | "attention_score" | "mse_loss" | "softmax_ce";

export interface DagInputs {
  x1: number;
  x2: number;
  w1: number;
  w2: number;
  b: number;
}

export interface DagNode {
  id: string;
  label: string;
  op: string;
  kind: "input" | "param" | "op" | "loss";
  value: number;
  grad: number;
  formula: string;
  parents: string[];
  col: number;
  row: number;
}

export interface DagEdge {
  id: string;
  from: string;
  to: string;
  gradFlow: number;
}

export interface DagGraph {
  preset: DagPresetId;
  title: string;
  equation: string;
  nodes: DagNode[];
  edges: DagEdge[];
  topoIds: string[];
  reverseTopoIds: string[];
}

export const DEFAULT_DAG_INPUTS: DagInputs = {
  x1: 1.2,
  x2: -0.8,
  w1: 0.75,
  w2: -0.65,
  b: 0.25,
};

interface RawScalar {
  id: string;
  label: string;
  op: string;
  kind: "input" | "param" | "op" | "loss";
  value: number;
  grad: number;
  formula: string;
  parents: RawScalar[];
  col: number;
  row: number;
  backward: () => void;
}

function makeScalar(
  id: string,
  label: string,
  op: string,
  kind: "input" | "param" | "op" | "loss",
  value: number,
  formula: string,
  parents: RawScalar[],
  col: number,
  row: number,
  backward: (self: RawScalar) => void
): RawScalar {
  const node: RawScalar = {
    id,
    label,
    op,
    kind,
    value,
    grad: 0,
    formula,
    parents,
    col,
    row,
    backward: () => backward(node),
  };
  return node;
}

export function evaluateDag(preset: DagPresetId, inp: DagInputs): DagGraph {
  const leaf = (id: string, label: string, kind: "input" | "param", value: number, row: number) =>
    makeScalar(id, label, "leaf", kind, value, `${label} = ${value.toFixed(3)}`, [], 0, row, () => {});

  const mul = (id: string, label: string, a: RawScalar, b: RawScalar, col: number, row: number) =>
    makeScalar(
      id,
      label,
      "mul",
      "op",
      a.value * b.value,
      `∂L/∂${a.label} = ∂L/∂${label} · ${b.label},  ∂L/∂${b.label} = ∂L/∂${label} · ${a.label}`,
      [a, b],
      col,
      row,
      (s) => {
        a.grad += s.grad * b.value;
        b.grad += s.grad * a.value;
      }
    );

  const add = (id: string, label: string, a: RawScalar, b: RawScalar, col: number, row: number) =>
    makeScalar(
      id,
      label,
      "add",
      "op",
      a.value + b.value,
      `∂L/∂${a.label} = ∂L/∂${label},  ∂L/∂${b.label} = ∂L/∂${label}`,
      [a, b],
      col,
      row,
      (s) => {
        a.grad += s.grad;
        b.grad += s.grad;
      }
    );

  const tanhOp = (id: string, label: string, x: RawScalar, col: number, row: number) => {
    const t = Math.tanh(x.value);
    return makeScalar(
      id,
      label,
      "tanh",
      "op",
      t,
      `∂L/∂${x.label} = ∂L/∂${label} · (1 - tanh²(${x.label}))`,
      [x],
      col,
      row,
      (s) => {
        x.grad += s.grad * (1 - t * t);
      }
    );
  };

  const sigmoidOp = (id: string, label: string, x: RawScalar, col: number, row: number) => {
    const sig = 1 / (1 + Math.exp(-x.value));
    return makeScalar(
      id,
      label,
      "σ",
      "op",
      sig,
      `∂L/∂${x.label} = ∂L/∂${label} · σ(1 - σ)`,
      [x],
      col,
      row,
      (s) => {
        x.grad += s.grad * sig * (1 - sig);
      }
    );
  };

  const scaleOp = (id: string, label: string, x: RawScalar, k: number, col: number, row: number) =>
    makeScalar(
      id,
      label,
      `×${k.toFixed(2)}`,
      "op",
      x.value * k,
      `∂L/∂${x.label} = ${k.toFixed(3)} · ∂L/∂${label}`,
      [x],
      col,
      row,
      (s) => {
        x.grad += s.grad * k;
      }
    );

  const sqErrLoss = (id: string, label: string, pred: RawScalar, target: number, col: number, row: number) => {
    const diff = pred.value - target;
    return makeScalar(
      id,
      label,
      "½(ŷ-y)²",
      "loss",
      0.5 * diff * diff,
      `∂L/∂${pred.label} = (${pred.label} - ${target.toFixed(2)}) = ${diff.toFixed(3)}`,
      [pred],
      col,
      row,
      (s) => {
        pred.grad += s.grad * diff;
      }
    );
  };

  const expOp = (id: string, label: string, x: RawScalar, col: number, row: number) => {
    const val = Math.exp(x.value);
    return makeScalar(
      id,
      label,
      "exp",
      "op",
      val,
      `∂L/∂${x.label} = ∂L/∂${label} · exp(${x.label})`,
      [x],
      col,
      row,
      (s) => {
        x.grad += s.grad * val;
      }
    );
  };

  const divOp = (id: string, label: string, a: RawScalar, b: RawScalar, col: number, row: number) =>
    makeScalar(
      id,
      label,
      "div",
      "op",
      a.value / b.value,
      `∂L/∂${a.label} = ∂L/∂${label} / ${b.label},  ∂L/∂${b.label} = -∂L/∂${label} · ${a.label}/${b.label}²`,
      [a, b],
      col,
      row,
      (s) => {
        a.grad += s.grad / b.value;
        b.grad += (-s.grad * a.value) / (b.value * b.value);
      }
    );

  const negLogLoss = (id: string, label: string, p: RawScalar, col: number, row: number) => {
    const safeP = Math.max(p.value, 1e-8);
    return makeScalar(
      id,
      label,
      "-log(p)",
      "loss",
      -Math.log(safeP),
      `∂L/∂${p.label} = -1 / ${p.label} = ${(-1 / safeP).toFixed(3)}`,
      [p],
      col,
      row,
      (s) => {
        p.grad += -s.grad / safeP;
      }
    );
  };

  let root: RawScalar;
  let title = "";
  let equation = "";

  if (preset === "mlp_neuron") {
    title = "MLP Neuron (tanh)";
    equation = "L = ½(tanh(x₁w₁ + x₂w₂ + b) - 1)²";
    const x1 = leaf("x1", "x1", "input", inp.x1, 0);
    const w1 = leaf("w1", "w1", "param", inp.w1, 1);
    const x2 = leaf("x2", "x2", "input", inp.x2, 2);
    const w2 = leaf("w2", "w2", "param", inp.w2, 3);
    const b = leaf("b", "b", "param", inp.b, 4);

    const p1 = mul("p1", "x1w1", x1, w1, 1, 0.5);
    const p2 = mul("p2", "x2w2", x2, w2, 1, 2.5);
    const sum = add("sum", "dot", p1, p2, 2, 1.5);
    const z = add("z", "z", sum, b, 3, 2.2);
    const a = tanhOp("a", "a", z, 4, 2.2);
    root = sqErrLoss("L", "L", a, 1.0, 5, 2.2);
  } else if (preset === "attention_score") {
    title = "Attention Score (Q·Kᵀ)";
    equation = "L = ½(σ((q₁k₁ + q₂k₂)/√2 + b) - 0.85)²";
    const q1 = leaf("x1", "q1", "input", inp.x1, 0);
    const k1 = leaf("w1", "k1", "param", inp.w1, 1);
    const q2 = leaf("x2", "q2", "input", inp.x2, 2);
    const k2 = leaf("w2", "k2", "param", inp.w2, 3);
    const b = leaf("b", "b", "param", inp.b, 4);

    const m1 = mul("m1", "q1k1", q1, k1, 1, 0.5);
    const m2 = mul("m2", "q2k2", q2, k2, 1, 2.5);
    const dot = add("dot", "Q·Kᵀ", m1, m2, 2, 1.5);
    const scaled = scaleOp("scaled", "Q·Kᵀ/√2", dot, Math.SQRT1_2, 3, 1.5);
    const logit = add("logit", "logit", scaled, b, 4, 2.2);
    const attn = sigmoidOp("attn", "α", logit, 5, 2.2);
    root = sqErrLoss("L", "L", attn, 0.85, 6, 2.2);
  } else if (preset === "softmax_ce") {
    title = "Softmax Cross-Entropy";
    equation = "L = -log(exp(z₀) / (exp(z₀) + exp(z₁)))";
    const x1 = leaf("x1", "x1", "input", inp.x1, 0);
    const w1 = leaf("w1", "w1", "param", inp.w1, 1);
    const x2 = leaf("x2", "x2", "input", inp.x2, 2);
    const w2 = leaf("w2", "w2", "param", inp.w2, 3);
    const b = leaf("b", "b", "param", inp.b, 4);

    const z0 = mul("z0", "z0", x1, w1, 1, 0.5);
    const p2 = mul("p2", "x2w2", x2, w2, 1, 2.5);
    const z1 = add("z1", "z1", p2, b, 2, 3.0);
    const e0 = expOp("e0", "e^z0", z0, 3, 0.7);
    const e1 = expOp("e1", "e^z1", z1, 3, 2.8);
    const zSum = add("Z", "Σexp", e0, e1, 4, 2.0);
    const prob0 = divOp("p0", "p0", e0, zSum, 5, 1.3);
    root = negLogLoss("L", "NLL", prob0, 6, 1.3);
  } else {
    title = "MSE Loss";
    equation = "L = ½((w₁x₁ + w₂x₂ + b) - 1.5)²";
    const x1 = leaf("x1", "x1", "input", inp.x1, 0);
    const w1 = leaf("w1", "w1", "param", inp.w1, 1);
    const x2 = leaf("x2", "x2", "input", inp.x2, 2);
    const w2 = leaf("w2", "w2", "param", inp.w2, 3);
    const b = leaf("b", "b", "param", inp.b, 4);

    const p1 = mul("p1", "w1x1", x1, w1, 1, 0.5);
    const p2 = mul("p2", "w2x2", x2, w2, 1, 2.5);
    const s = add("s", "wx", p1, p2, 2, 1.5);
    const yhat = add("yhat", "ŷ", s, b, 3, 2.2);
    root = sqErrLoss("L", "L", yhat, 1.5, 4, 2.2);
  }

  const topo: RawScalar[] = [];
  const seen = new Set<string>();
  const dfs = (n: RawScalar): void => {
    if (seen.has(n.id)) return;
    seen.add(n.id);
    for (const p of n.parents) dfs(p);
    topo.push(n);
  };
  dfs(root);

  root.grad = 1.0;
  const reverse = [...topo].reverse();
  for (const n of reverse) {
    n.backward();
  }

  const nodes: DagNode[] = topo.map((n) => ({
    id: n.id,
    label: n.label,
    op: n.op,
    kind: n.kind,
    value: n.value,
    grad: n.grad,
    formula: n.formula,
    parents: n.parents.map((p) => p.id),
    col: n.col,
    row: n.row,
  }));

  const edges: DagEdge[] = [];
  for (const n of topo) {
    for (const p of n.parents) {
      edges.push({
        id: `${p.id}->${n.id}`,
        from: p.id,
        to: n.id,
        gradFlow: Math.abs(p.grad),
      });
    }
  }

  return {
    preset,
    title,
    equation,
    nodes,
    edges,
    topoIds: topo.map((n) => n.id),
    reverseTopoIds: reverse.map((n) => n.id),
  };
}
