import { useEffect, useMemo, useRef, useState } from "react";
import {
  buildFlowSimulation,
  evalVelocity,
  interpolateFrame,
  type FlowSolver,
  type ManifoldKey,
} from "../math/flow";

export interface FlowScrubberProps {
  playing: boolean;
  speed: number;
  resetSignal: number;
  stepSignal: number;
  stepDelta: number;
  railOpen: boolean;
  onSyncTimeline: (step: number, maxSteps: number) => void;
  scrubStep: number | null;
}

const PARTICLE_COUNTS = [800, 1600, 2400] as const;
const SLIDER_MAX = 100;

export function FlowScrubber({
  playing,
  speed,
  resetSignal,
  stepSignal,
  stepDelta,
  railOpen,
  onSyncTimeline,
  scrubStep,
}: FlowScrubberProps) {
  const [manifold, setManifold] = useState<ManifoldKey>("two_moons");
  const [solver, setSolver] = useState<FlowSolver>("rk2");
  const [particleCount, setParticleCount] = useState<number>(1600);
  const [odeSteps, setOdeSteps] = useState<number>(40);
  const [showVectorField, setShowVectorField] = useState<boolean>(true);
  const [showTrajectories, setShowTrajectories] = useState<boolean>(true);
  const [showTargetGhost, setShowTargetGhost] = useState<boolean>(false);
  const [t, setT] = useState<number>(0.0);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const playDir = useRef<1 | -1>(1);
  const prevReset = useRef(resetSignal);
  const prevStepSig = useRef(stepSignal);

  const sim = useMemo(
    () => buildFlowSimulation(manifold, solver, particleCount, odeSteps),
    [manifold, solver, particleCount, odeSteps]
  );

  const frameBuffer = useMemo(() => new Float32Array(particleCount * 2), [particleCount]);

  const rmsSpread = useMemo(() => {
    interpolateFrame(sim, t, frameBuffer);
    let sqSum = 0;
    for (let i = 0; i < sim.particleCount; i++) {
      const px = frameBuffer[i * 2];
      const py = frameBuffer[i * 2 + 1];
      sqSum += px * px + py * py;
    }
    return Math.sqrt(sqSum / sim.particleCount);
  }, [sim, t, frameBuffer]);

  useEffect(() => {
    if (prevReset.current !== resetSignal) {
      prevReset.current = resetSignal;
      playDir.current = 1;
      setT(0);
    }
  }, [resetSignal]);

  useEffect(() => {
    if (prevStepSig.current !== stepSignal) {
      prevStepSig.current = stepSignal;
      setT((prev) => Math.max(0, Math.min(1, prev + stepDelta * 0.025)));
    }
  }, [stepSignal, stepDelta]);

  useEffect(() => {
    if (scrubStep !== null) {
      setT(Math.max(0, Math.min(1, scrubStep / SLIDER_MAX)));
    }
  }, [scrubStep]);

  useEffect(() => {
    onSyncTimeline(Math.round(t * SLIDER_MAX), SLIDER_MAX);
  }, [t, onSyncTimeline]);

  // Smooth ping-pong transport loop when playing
  useEffect(() => {
    if (!playing) return;
    let rafId = 0;
    let last = performance.now();

    const tick = (now: number) => {
      rafId = requestAnimationFrame(tick);
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      setT((prev) => {
        let next = prev + playDir.current * dt * 0.24 * speed;
        if (next >= 1) {
          next = 1;
          playDir.current = -1;
        } else if (next <= 0) {
          next = 0;
          playDir.current = 1;
        }
        return next;
      });
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [playing, speed]);

  // Render 1,600+ particles + vector field + trajectories on High-DPI Canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (canvas.width !== Math.floor(width * dpr) || canvas.height !== Math.floor(height * dpr)) {
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
    }

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Clear with true obsidian
    ctx.globalCompositeOperation = "source-over";
    ctx.fillStyle = "#050505";
    ctx.fillRect(0, 0, width, height);

    const centerX = railOpen ? width * 0.56 : width * 0.5;
    const centerY = height * 0.48;
    const scale = Math.min(width * 0.22, height * 0.22);

    const toScreenX = (x: number) => centerX + x * scale;
    const toScreenY = (y: number) => centerY - y * scale;

    // Subtle measurement crosshair & concentric guide
    ctx.strokeStyle = "rgba(255, 255, 255, 0.05)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(centerX - scale * 2.5, centerY);
    ctx.lineTo(centerX + scale * 2.5, centerY);
    ctx.moveTo(centerX, centerY - scale * 2.5);
    ctx.lineTo(centerX, centerY + scale * 2.5);
    ctx.stroke();

    // 0. Optional target manifold ghost points
    if (showTargetGhost) {
      ctx.fillStyle = "rgba(161, 161, 170, 0.28)";
      const m = sim.anchors.length / 2;
      for (let k = 0; k < m; k++) {
        const sx = toScreenX(sim.anchors[k * 2]);
        const sy = toScreenY(sim.anchors[k * 2 + 1]);
        ctx.beginPath();
        ctx.arc(sx, sy, 1.8, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 1. Optional 40 trajectory paths
    if (showTrajectories) {
      ctx.strokeStyle = "rgba(255, 255, 255, 0.09)";
      ctx.lineWidth = 0.85;
      for (const path of sim.samplePaths) {
        ctx.beginPath();
        for (let i = 0; i < path.length; i++) {
          const sx = toScreenX(path[i][0]);
          const sy = toScreenY(path[i][1]);
          if (i === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        }
        ctx.stroke();
      }
    }

    // 2. Optional live velocity vector field v_theta(x, t)
    if (showVectorField) {
      const gridN = 15;
      const bound = 2.25;
      ctx.strokeStyle = "rgba(16, 185, 129, 0.34)";
      ctx.lineWidth = 1;
      for (let ix = 0; ix < gridN; ix++) {
        for (let iy = 0; iy < gridN; iy++) {
          const gx = -bound + (2 * bound * ix) / (gridN - 1);
          const gy = -bound + (2 * bound * iy) / (gridN - 1);
          const [vx, vy] = evalVelocity(gx, gy, Math.min(0.97, t), sim.anchors);
          const mag = Math.hypot(vx, vy);
          if (mag < 1e-4) continue;
          const len = Math.min(20, mag * 6.5);
          const ux = vx / mag;
          const uy = -vy / mag; // canvas Y flips up
          const sx = toScreenX(gx);
          const sy = toScreenY(gy);
          const ex = sx + ux * len;
          const ey = sy + uy * len;

          ctx.beginPath();
          ctx.moveTo(sx, sy);
          ctx.lineTo(ex, ey);
          // Tiny arrowhead
          const angle = Math.atan2(ey - sy, ex - sx);
          ctx.lineTo(ex - 4 * Math.cos(angle - 0.5), ey - 4 * Math.sin(angle - 0.5));
          ctx.moveTo(ex, ey);
          ctx.lineTo(ex - 4 * Math.cos(angle + 0.5), ey - 4 * Math.sin(angle + 0.5));
          ctx.stroke();
        }
      }
    }

    // 3. 1,600+ particles with subtle additive blending
    interpolateFrame(sim, t, frameBuffer);
    ctx.globalCompositeOperation = "lighter";

    // Mix color smoothly from cool slate/white at t=0 to Signal Emerald at t=1
    const r = Math.round(212 - t * (212 - 16));
    const g = Math.round(212 - t * (212 - 185));
    const b = Math.round(216 - t * (216 - 129));
    ctx.fillStyle = `rgba(${r}, ${g}, ${b}, 0.42)`;

    for (let i = 0; i < sim.particleCount; i++) {
      const px = toScreenX(frameBuffer[i * 2]);
      const py = toScreenY(frameBuffer[i * 2 + 1]);
      ctx.fillRect(px - 1.1, py - 1.1, 2.2, 2.2);
    }

    ctx.restore();
  }, [sim, t, frameBuffer, showVectorField, showTrajectories, showTargetGhost, railOpen]);

  return (
    <div className="relative h-full w-full bg-[#050505]">
      <canvas ref={canvasRef} className="h-full w-full block" />

      {/* Top-right Flow HUD time badge */}
      <div className="hud-panel pointer-events-none absolute right-4 top-14 rounded-sm px-3 py-1.5 font-mono text-[11px] tabular-nums">
        <span className="text-[#71717A]">t = </span>
        <span className="font-semibold text-[#10B981]">{t.toFixed(2)}</span>
        <span className="ml-3 text-[#71717A]">σ = </span>
        <span className="text-[#F4F4F5]">{rmsSpread.toFixed(2)}</span>
        <span className="ml-3 text-[#71717A]">N = </span>
        <span className="text-[#F4F4F5]">{particleCount.toLocaleString()}</span>
      </div>

      {/* Collapsible Left Inspector Rail */}
      {railOpen && (
        <aside className="hud-panel hud-scroll absolute left-3 top-14 bottom-20 z-10 flex w-[280px] flex-col gap-3.5 overflow-y-auto rounded-sm p-3.5">
          <div className="border-b border-white/[0.08] pb-2.5">
            <span className="font-mono text-[10px] uppercase tracking-[0.14em] text-[#71717A]">
              03 // FLOW MATCHING
            </span>
            <p className="mt-1 font-mono text-[11px] text-[#A1A1AA]">
              dx/dt = v_θ(xₜ, t), xₜ = (1-t)x₀ + t·x₁
            </p>
          </div>

          <div className="flex flex-col gap-1.5">
            <label className="font-mono text-[10px] uppercase tracking-[0.12em] text-[#71717A]">
              Target Manifold
            </label>
            <select
              value={manifold}
              onChange={(e) => setManifold(e.target.value as ManifoldKey)}
              className="w-full rounded-sm border border-white/[0.08] bg-[#0A0A0C] px-2.5 py-1.5 font-sans text-xs text-[#F4F4F5] outline-none hover:border-white/[0.18]"
            >
              <option value="two_moons">Two Moons</option>
              <option value="swiss_roll">Swiss Roll</option>
              <option value="concentric_rings">Concentric Rings</option>
            </select>
          </div>

          <div className="flex flex-col gap-1.5">
            <span className="font-mono text-[10px] uppercase tracking-[0.12em] text-[#71717A]">
              ODE Integrator
            </span>
            <div className="grid grid-cols-2 gap-1 rounded-sm border border-white/[0.08] bg-[#070709] p-0.5">
              {(["euler", "rk2"] as FlowSolver[]).map((s) => (
                <button
                  key={s}
                  onClick={() => setSolver(s)}
                  className={`rounded-sm py-1 font-mono text-[11px] uppercase transition ${
                    solver === s
                      ? "bg-white/[0.12] text-white"
                      : "text-[#71717A] hover:text-[#D4D4D8]"
                  }`}
                >
                  {s}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-col gap-1.5">
            <span className="font-mono text-[10px] uppercase tracking-[0.12em] text-[#71717A]">
              Particle Density
            </span>
            <div className="grid grid-cols-3 gap-1 rounded-sm border border-white/[0.08] bg-[#070709] p-0.5">
              {PARTICLE_COUNTS.map((cnt) => (
                <button
                  key={cnt}
                  onClick={() => setParticleCount(cnt)}
                  className={`rounded-sm py-1 font-mono text-[10.5px] tabular-nums transition ${
                    particleCount === cnt
                      ? "bg-white/[0.12] text-white"
                      : "text-[#71717A] hover:text-[#D4D4D8]"
                  }`}
                >
                  {cnt}
                </button>
              ))}
            </div>
          </div>

          <div className="border-y border-white/[0.08] py-3">
            <div className="flex justify-between font-mono text-[10px] uppercase tracking-[0.1em] text-[#71717A]">
              <span>ODE Steps</span>
              <span className="text-[#F4F4F5] tabular-nums">{odeSteps}</span>
            </div>
            <input
              type="range"
              min={8}
              max={64}
              step={4}
              value={odeSteps}
              onChange={(e) => setOdeSteps(parseInt(e.target.value, 10))}
              className="precision-slider mt-1"
            />
          </div>

          <div className="flex flex-col gap-2">
            <span className="font-mono text-[10px] uppercase tracking-[0.12em] text-[#71717A]">
              Canvas Overlays
            </span>
            <button
              onClick={() => setShowVectorField((v) => !v)}
              className="flex items-center justify-between rounded-sm border border-white/[0.08] bg-white/[0.02] px-2.5 py-2 text-xs hover:border-white/[0.18]"
            >
              <span>Vector Field v_θ(x, t)</span>
              <span
                className={`h-2.5 w-5 rounded-sm transition ${
                  showVectorField ? "bg-[#10B981]" : "bg-white/10"
                }`}
              />
            </button>
            <button
              onClick={() => setShowTrajectories((v) => !v)}
              className="flex items-center justify-between rounded-sm border border-white/[0.08] bg-white/[0.02] px-2.5 py-2 text-xs hover:border-white/[0.18]"
            >
              <span>Show Trajectories (40)</span>
              <span
                className={`h-2.5 w-5 rounded-sm transition ${
                  showTrajectories ? "bg-[#FFFFFF]" : "bg-white/10"
                }`}
              />
            </button>
            <button
              onClick={() => setShowTargetGhost((v) => !v)}
              className="flex items-center justify-between rounded-sm border border-white/[0.08] bg-white/[0.02] px-2.5 py-2 text-xs hover:border-white/[0.18]"
            >
              <span>Target Manifold Ghost</span>
              <span
                className={`h-2.5 w-5 rounded-sm transition ${
                  showTargetGhost ? "bg-[#F59E0B]" : "bg-white/10"
                }`}
              />
            </button>
          </div>

          <div className="mt-auto grid grid-cols-2 gap-2">
            <div className="rounded-sm border border-white/[0.08] bg-[#08080A] px-2.5 py-2">
              <div className="font-mono text-[9.5px] text-[#71717A]">PARTICLES</div>
              <div className="mt-0.5 font-mono text-xs font-semibold text-[#F4F4F5] tabular-nums">
                {particleCount}
              </div>
            </div>
            <div className="rounded-sm border border-white/[0.08] bg-[#08080A] px-2.5 py-2">
              <div className="font-mono text-[9.5px] text-[#71717A]">TIME t</div>
              <div className="mt-0.5 font-mono text-xs font-semibold text-[#10B981] tabular-nums">
                {t.toFixed(2)}
              </div>
            </div>
          </div>
        </aside>
      )}
    </div>
  );
}
