import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowLeft, ArrowRight } from "lucide-react";
import {
  DEFAULT_DAG_INPUTS,
  evaluateDag,
  type DagInputs,
  type DagNode,
  type DagPresetId,
} from "../math/autograd";

export interface DagPulseProps {
  playing: boolean;
  speed: number;
  resetSignal: number;
  stepSignal: number;
  stepDelta: number;
  railOpen: boolean;
  onSyncTimeline: (step: number, maxSteps: number) => void;
  scrubStep: number | null;
}

type PulsePhase = "idle" | "forward" | "backward";

const PRESETS: { id: DagPresetId; label: string }[] = [
  { id: "mlp_neuron", label: "MLP Neuron (tanh)" },
  { id: "attention_score", label: "Attention Score (Q·Kᵀ)" },
  { id: "mse_loss", label: "MSE Loss" },
  { id: "softmax_ce", label: "Softmax Cross-Entropy" },
];

const TIMELINE_MAX = 100;

export function DagPulse({
  playing,
  speed,
  resetSignal,
  stepSignal,
  stepDelta,
  railOpen,
  onSyncTimeline,
  scrubStep,
}: DagPulseProps) {
  const [preset, setPreset] = useState<DagPresetId>("mlp_neuron");
  const [inputs, setInputs] = useState<DagInputs>(DEFAULT_DAG_INPUTS);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [phase, setPhase] = useState<PulsePhase>("forward");
  const [progress, setProgress] = useState<number>(1.0); // 0..1 within active pass
  const [gradLit, setGradLit] = useState<Set<string>>(new Set());
  const [fwdLit, setFwdLit] = useState<Set<string>>(new Set());

  const prevReset = useRef(resetSignal);
  const prevStepSig = useRef(stepSignal);

  const graph = useMemo(() => evaluateDag(preset, inputs), [preset, inputs]);

  const maxCol = useMemo(() => Math.max(1, ...graph.nodes.map((n) => n.col)), [graph]);

  const positions = useMemo(() => {
    const map = new Map<string, { x: number; y: number }>();
    const leftPad = 85;
    const rightPad = 935;
    const topPad = 95;
    const rowGap = 102;
    for (const n of graph.nodes) {
      const x = leftPad + (n.col / maxCol) * (rightPad - leftPad);
      const y = topPad + n.row * rowGap;
      map.set(n.id, { x, y });
    }
    return map;
  }, [graph, maxCol]);

  // Keep lit sets synchronized with phase + progress
  useEffect(() => {
    if (phase === "forward") {
      const lit = new Set<string>();
      for (const n of graph.nodes) {
        const thresh = n.col / (maxCol + 0.15);
        if (progress >= thresh) lit.add(n.id);
      }
      setFwdLit(lit);
      setGradLit(new Set());
    } else if (phase === "backward") {
      setFwdLit(new Set(graph.topoIds));
      const lit = new Set<string>();
      for (const n of graph.nodes) {
        const revThresh = (maxCol - n.col) / (maxCol + 0.15);
        if (progress >= revThresh) lit.add(n.id);
      }
      setGradLit(lit);
    } else {
      setFwdLit(new Set(graph.topoIds));
      setGradLit(new Set(graph.topoIds));
    }
  }, [phase, progress, graph, maxCol]);

  useEffect(() => {
    const timelinePos =
      phase === "forward"
        ? Math.round(progress * 50)
        : phase === "backward"
        ? 50 + Math.round(progress * 50)
        : 100;
    onSyncTimeline(timelinePos, TIMELINE_MAX);
  }, [phase, progress, onSyncTimeline]);

  useEffect(() => {
    if (prevReset.current !== resetSignal) {
      prevReset.current = resetSignal;
      setPhase("forward");
      setProgress(0);
    }
  }, [resetSignal]);

  useEffect(() => {
    if (prevStepSig.current !== stepSignal) {
      prevStepSig.current = stepSignal;
      const cur =
        phase === "forward"
          ? progress * 50
          : phase === "backward"
          ? 50 + progress * 50
          : 100;
      const next = Math.max(0, Math.min(100, cur + stepDelta * 5));
      if (next <= 50) {
        setPhase("forward");
        setProgress(next / 50);
      } else {
        setPhase("backward");
        setProgress((next - 50) / 50);
      }
    }
  }, [stepSignal, stepDelta, phase, progress]);

  useEffect(() => {
    if (scrubStep !== null) {
      const clamped = Math.max(0, Math.min(100, scrubStep));
      if (clamped <= 50) {
        setPhase("forward");
        setProgress(clamped / 50);
      } else {
        setPhase("backward");
        setProgress((clamped - 50) / 50);
      }
    }
  }, [scrubStep]);

  // Auto-advance animation when playing or triggered
  const [animatingPass, setAnimatingPass] = useState(false);

  useEffect(() => {
    if (!playing && !animatingPass) return;
    let rafId = 0;
    let last = performance.now();

    const loop = (now: number) => {
      rafId = requestAnimationFrame(loop);
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      const rate = 0.55 * speed;

      setProgress((prev) => {
        const next = prev + dt * rate;
        if (next >= 1.0) {
          if (playing) {
            setPhase((p) => (p === "forward" ? "backward" : "forward"));
            return 0;
          }
          setAnimatingPass(false);
          return 1.0;
        }
        return next;
      });
    };

    rafId = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafId);
  }, [playing, animatingPass, speed]);

  const runForward = () => {
    setPhase("forward");
    setProgress(0);
    setAnimatingPass(true);
  };

  const runBackward = () => {
    setPhase("backward");
    setProgress(0);
    setAnimatingPass(true);
  };

  const hoveredNode = useMemo<DagNode | null>(
    () => graph.nodes.find((n) => n.id === hoveredId) ?? null,
    [graph, hoveredId]
  );

  const neighborIds = useMemo(() => {
    const set = new Set<string>();
    if (!hoveredNode) return set;
    set.add(hoveredNode.id);
    for (const p of hoveredNode.parents) set.add(p);
    for (const e of graph.edges) {
      if (e.from === hoveredNode.id) set.add(e.to);
    }
    return set;
  }, [hoveredNode, graph]);

  const sliderKeys: { key: keyof DagInputs; label: string }[] =
    preset === "attention_score"
      ? [
          { key: "x1", label: "q₁" },
          { key: "x2", label: "q₂" },
          { key: "w1", label: "k₁" },
          { key: "w2", label: "k₂" },
          { key: "b", label: "bias" },
        ]
      : [
          { key: "x1", label: "x₁" },
          { key: "x2", label: "x₂" },
          { key: "w1", label: "w₁" },
          { key: "w2", label: "w₂" },
          { key: "b", label: "b" },
        ];

  const evalCubicPoint = (
    x1: number,
    y1: number,
    x2: number,
    y2: number,
    u: number
  ): [number, number] => {
    const cx1 = x1 + (x2 - x1) * 0.5;
    const cx2 = x2 - (x2 - x1) * 0.5;
    const inv = 1 - u;
    const x =
      inv * inv * inv * x1 +
      3 * inv * inv * u * cx1 +
      3 * inv * u * u * cx2 +
      u * u * u * x2;
    const y =
      inv * inv * inv * y1 +
      3 * inv * inv * u * y1 +
      3 * inv * u * u * y2 +
      u * u * u * y2;
    return [x, y];
  };

  return (
    <div className="relative flex h-full w-full items-center justify-center bg-[#050505]">
      {/* Subtle architectural background grid */}
      <div
        className="pointer-events-none absolute inset-0 opacity-30"
        style={{
          backgroundImage:
            "radial-gradient(rgba(255,255,255,0.08) 1px, transparent 1px)",
          backgroundSize: "24px 24px",
        }}
      />

      {/* Custom SVG Computational Graph */}
      <svg
        viewBox="0 0 1020 590"
        className={`h-full w-full select-none pt-14 pb-16 pr-6 transition-[padding] duration-150 ${
          railOpen ? "pl-[304px]" : "pl-6"
        }`}
        preserveAspectRatio="xMidYMid meet"
      >
        <defs>
          <filter id="glow-white" x="-50%" y="-50%" width="200%" height="200%">
            <feGaussianBlur stdDeviation="2.5" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
          <filter id="glow-orange" x="-50%" y="-50%" width="200%" height="200%">
            <feGaussianBlur stdDeviation="3" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        {/* Edges */}
        {graph.edges.map((edge) => {
          const p1 = positions.get(edge.from);
          const p2 = positions.get(edge.to);
          if (!p1 || !p2) return null;

          const fromNode = graph.nodes.find((n) => n.id === edge.from)!;
          const toNode = graph.nodes.find((n) => n.id === edge.to)!;
          const cx1 = p1.x + (p2.x - p1.x) * 0.5;
          const cx2 = p2.x - (p2.x - p1.x) * 0.5;
          const d = `M ${p1.x} ${p1.y} C ${cx1} ${p1.y}, ${cx2} ${p2.y}, ${p2.x} ${p2.y}`;

          const isHighlighted =
            hoveredId !== null && neighborIds.has(edge.from) && neighborIds.has(edge.to);
          const isDimmed = hoveredId !== null && !isHighlighted;

          // Edge pulse calculation
          let pulseEl: JSX.Element | null = null;
          if (phase === "forward") {
            const uStart = fromNode.col / (maxCol + 0.15);
            const uEnd = toNode.col / (maxCol + 0.15);
            if (progress >= uStart && progress <= uEnd + 0.02) {
              const u = Math.max(0, Math.min(1, (progress - uStart) / Math.max(0.05, uEnd - uStart)));
              const [px, py] = evalCubicPoint(p1.x, p1.y, p2.x, p2.y, u);
              pulseEl = (
                <circle cx={px} cy={py} r={4} fill="#FFFFFF" filter="url(#glow-white)" />
              );
            }
          } else if (phase === "backward") {
            const bStart = (maxCol - toNode.col) / (maxCol + 0.15);
            const bEnd = (maxCol - fromNode.col) / (maxCol + 0.15);
            if (progress >= bStart && progress <= bEnd + 0.02) {
              const u =
                1 - Math.max(0, Math.min(1, (progress - bStart) / Math.max(0.05, bEnd - bStart)));
              const [px, py] = evalCubicPoint(p1.x, p1.y, p2.x, p2.y, u);
              pulseEl = (
                <circle cx={px} cy={py} r={4.5} fill="#FF4D00" filter="url(#glow-orange)" />
              );
            }
          }

          return (
            <g key={edge.id} style={{ opacity: isDimmed ? 0.18 : 1, transition: "opacity 0.15s" }}>
              <path
                d={d}
                fill="none"
                stroke={
                  isHighlighted
                    ? phase === "backward"
                      ? "#FF4D00"
                      : "#F4F4F5"
                    : phase === "backward" && gradLit.has(edge.from)
                    ? "rgba(255, 77, 0, 0.48)"
                    : "rgba(255, 255, 255, 0.16)"
                }
                strokeWidth={isHighlighted ? 2 : 1.25}
              />
              {pulseEl}
            </g>
          );
        })}

        {/* Nodes */}
        {graph.nodes.map((node) => {
          const pos = positions.get(node.id);
          if (!pos) return null;

          const isHovered = hoveredId === node.id;
          const isNeighbor = neighborIds.has(node.id);
          const isDimmed = hoveredId !== null && !isNeighbor;
          const hasFwd = fwdLit.has(node.id);
          const hasBwd = gradLit.has(node.id);

          const accentBorder =
            hasBwd
              ? "#FF4D00"
              : isHovered
              ? "#FFFFFF"
              : node.kind === "loss"
              ? "#F59E0B"
              : node.kind === "param"
              ? "rgba(255,255,255,0.45)"
              : "rgba(255,255,255,0.2)";

          return (
            <g
              key={node.id}
              transform={`translate(${pos.x}, ${pos.y})`}
              onMouseEnter={() => setHoveredId(node.id)}
              onMouseLeave={() => setHoveredId(null)}
              className="cursor-pointer"
              style={{ opacity: isDimmed ? 0.25 : 1, transition: "opacity 0.15s" }}
            >
              {/* Node card */}
              <rect
                x={-54}
                y={-30}
                width={108}
                height={60}
                rx={3}
                fill="#0B0B0D"
                stroke={accentBorder}
                strokeWidth={isHovered || hasBwd ? 1.5 : 1}
              />

              {/* Top tag bar */}
              <text
                x={-44}
                y={-12}
                fill="#71717A"
                fontFamily="JetBrains Mono, monospace"
                fontSize={9.5}
              >
                {node.op.toUpperCase()}
              </text>
              <text
                x={44}
                y={-12}
                textAnchor="end"
                fill={node.kind === "loss" ? "#F59E0B" : "#F4F4F5"}
                fontFamily="JetBrains Mono, monospace"
                fontSize={10.5}
                fontWeight={600}
              >
                {node.label}
              </text>

              {/* Divider */}
              <line x1={-46} y1={-4} x2={46} y2={-4} stroke="rgba(255,255,255,0.08)" />

              {/* Forward data readout */}
              <text
                x={-44}
                y={10}
                fill={hasFwd ? "#F4F4F5" : "#52525B"}
                fontFamily="JetBrains Mono, monospace"
                fontSize={10}
                className="tabular-nums"
              >
                v:{node.value >= 0 ? " " : ""}
                {node.value.toFixed(3)}
              </text>

              {/* Backward grad readout */}
              <text
                x={-44}
                y={23}
                fill={hasBwd ? "#FF4D00" : "#52525B"}
                fontFamily="JetBrains Mono, monospace"
                fontSize={10}
                fontWeight={hasBwd ? 600 : 400}
                className="tabular-nums"
              >
                ∇:{node.grad >= 0 ? " " : ""}
                {node.grad.toFixed(3)}
              </text>
            </g>
          );
        })}
      </svg>

      {/* Hover Local Derivative Formula Tooltip */}
      {hoveredNode && (
        <div className="hud-panel pointer-events-none absolute right-4 top-16 z-20 max-w-sm rounded-sm px-3.5 py-2.5">
          <div className="flex items-center justify-between gap-4 border-b border-white/[0.08] pb-1.5">
            <span className="font-mono text-[11px] font-semibold text-[#F4F4F5]">
              NODE: {hoveredNode.label} ({hoveredNode.op})
            </span>
            <span className="font-mono text-[10px] text-[#FF4D00] tabular-nums">
              grad = {hoveredNode.grad.toFixed(4)}
            </span>
          </div>
          <p className="mt-1.5 font-mono text-[11px] text-[#D4D4D8]">{hoveredNode.formula}</p>
        </div>
      )}

      {/* Collapsible Left Inspector Rail */}
      {railOpen && (
        <aside className="hud-panel hud-scroll absolute left-3 top-14 bottom-20 z-10 flex w-[280px] flex-col gap-3.5 overflow-y-auto rounded-sm p-3.5">
          <div className="border-b border-white/[0.08] pb-2.5">
            <span className="font-mono text-[10px] uppercase tracking-[0.14em] text-[#71717A]">
              02 // AUTOGRAD DAG
            </span>
            <p className="mt-1 font-mono text-[11px] text-[#E4E4E7]">{graph.equation}</p>
          </div>

          <div className="flex flex-col gap-1.5">
            <label className="font-mono text-[10px] uppercase tracking-[0.12em] text-[#71717A]">
              Expression Preset
            </label>
            <select
              value={preset}
              onChange={(e) => {
                setPreset(e.target.value as DagPresetId);
                setPhase("forward");
                setProgress(1);
              }}
              className="w-full rounded-sm border border-white/[0.08] bg-[#0A0A0C] px-2.5 py-1.5 font-sans text-xs text-[#F4F4F5] outline-none hover:border-white/[0.18]"
            >
              {PRESETS.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}
                </option>
              ))}
            </select>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <button
              onClick={runForward}
              className="flex items-center justify-center gap-1.5 rounded-sm border border-white/25 bg-white/[0.08] px-2.5 py-1.5 font-mono text-[10.5px] font-medium text-white transition hover:bg-white/[0.14]"
            >
              <span>Run Forward</span>
              <ArrowRight className="h-3 w-3" />
            </button>
            <button
              onClick={runBackward}
              className="flex items-center justify-center gap-1.5 rounded-sm border border-[#FF4D00]/50 bg-[#FF4D00]/15 px-2.5 py-1.5 font-mono text-[10.5px] font-medium text-[#FF8A5C] transition hover:bg-[#FF4D00]/25"
            >
              <ArrowLeft className="h-3 w-3" />
              <span>Run Backward</span>
            </button>
          </div>

          <div className="flex flex-col gap-2.5 border-y border-white/[0.08] py-3">
            <div className="flex items-center justify-between">
              <span className="font-mono text-[10px] uppercase tracking-[0.12em] text-[#71717A]">
                Leaf Inputs &amp; Weights
              </span>
              <button
                onClick={() => setInputs(DEFAULT_DAG_INPUTS)}
                className="font-mono text-[10px] text-[#71717A] transition hover:text-white"
              >
                Reset ↺
              </button>
            </div>
            {sliderKeys.map(({ key, label }) => (
              <div key={key}>
                <div className="flex justify-between font-mono text-[10px] text-[#71717A]">
                  <span>{label}</span>
                  <span className="text-[#F4F4F5] tabular-nums">{inputs[key].toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={-2.0}
                  max={2.0}
                  step={0.05}
                  value={inputs[key]}
                  onChange={(e) =>
                    setInputs((prev) => ({ ...prev, [key]: parseFloat(e.target.value) }))
                  }
                  className="precision-slider mt-0.5"
                />
              </div>
            ))}
          </div>

          <div className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between">
              <span className="font-mono text-[10px] uppercase tracking-[0.12em] text-[#71717A]">
                Pass Telemetry
              </span>
              <span className="font-mono text-[10px] text-[#71717A] tabular-nums">
                ∇ {gradLit.size}/{graph.nodes.length}
              </span>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div className="rounded-sm border border-white/[0.08] bg-[#08080A] px-2.5 py-2">
                <div className="font-mono text-[9.5px] text-[#71717A]">ACTIVE PASS</div>
                <div
                  className={`mt-0.5 font-mono text-[11px] font-semibold uppercase ${
                    phase === "backward" ? "text-[#FF4D00]" : "text-[#F4F4F5]"
                  }`}
                >
                  {phase}
                </div>
              </div>
              <div className="rounded-sm border border-white/[0.08] bg-[#08080A] px-2.5 py-2">
                <div className="font-mono text-[9.5px] text-[#71717A]">SCALAR LOSS</div>
                <div className="mt-0.5 font-mono text-[11px] font-semibold text-[#F59E0B] tabular-nums">
                  {graph.nodes[graph.nodes.length - 1].value.toFixed(4)}
                </div>
              </div>
            </div>
          </div>

          <p className="font-mono text-[10px] leading-relaxed text-[#71717A]">
            Hover any node to isolate its parents/children and inspect the local Jacobian rule.
          </p>
        </aside>
      )}
    </div>
  );
}
