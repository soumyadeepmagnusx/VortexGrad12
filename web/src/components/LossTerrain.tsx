import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, ThreeEvent } from "@react-three/fiber";
import { Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import {
  OPTIMIZER_SPECS,
  simulateOptimizerRace,
  type OptimizerId,
  type RacePoint,
} from "../math/optimizers";
import {
  SURFACES,
  domainToWorld,
  worldToDomain,
  type SurfaceKey,
  type SurfaceSpec,
} from "../math/surfaces";

export interface LossTerrainProps {
  playing: boolean;
  speed: number;
  resetSignal: number;
  stepSignal: number;
  stepDelta: number;
  railOpen: boolean;
  onSyncTimeline: (step: number, maxSteps: number) => void;
  scrubStep: number | null;
}

const MAX_STEPS = 200;

function TopographicSurface({
  surface,
  onPick,
}: {
  surface: SurfaceSpec;
  onPick: (x: number, y: number) => void;
}) {
  const downPos = useRef<{ x: number; y: number }>({ x: 0, y: 0 });

  const { geometry, maxElev } = useMemo(() => {
    const segs = 128;
    const span = 3.2;
    const geom = new THREE.PlaneGeometry(span * 2, span * 2, segs, segs);
    geom.rotateX(-Math.PI / 2);
    const pos = geom.attributes.position as THREE.BufferAttribute;
    let peak = 0.1;

    for (let i = 0; i < pos.count; i++) {
      const wx = pos.getX(i);
      const wz = pos.getZ(i);
      const tx = (wx / span) * surface.domain;
      const ty = (wz / span) * surface.domain;
      const { loss } = surface.eval(tx, ty);
      const wy = surface.toElevation(loss);
      pos.setY(i, wy);
      if (wy > peak) peak = wy;
    }
    geom.computeVertexNormals();
    return { geometry: geom, maxElev: peak };
  }, [surface]);

  useEffect(() => {
    return () => {
      geometry.dispose();
    };
  }, [geometry]);

  const material = useMemo(() => {
    const mat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.86,
      metalness: 0.14,
      side: THREE.DoubleSide,
    });
    mat.onBeforeCompile = (shader) => {
      shader.uniforms.uMaxElev = { value: maxElev };
      shader.vertexShader = `varying float vElev;\n` + shader.vertexShader;
      shader.vertexShader = shader.vertexShader.replace(
        "#include <begin_vertex>",
        `#include <begin_vertex>\n  vElev = position.y;`
      );
      shader.fragmentShader =
        `uniform float uMaxElev;\nvarying float vElev;\n` + shader.fragmentShader;
      shader.fragmentShader = shader.fragmentShader.replace(
        "#include <color_fragment>",
        `#include <color_fragment>
        float hNorm = clamp(vElev / max(uMaxElev, 0.001), 0.0, 1.0);
        vec3 baseCol = mix(vec3(0.025, 0.025, 0.03), vec3(0.22, 0.23, 0.27), pow(hNorm, 0.82));
        float minorFreq = 13.5;
        float minorGrad = abs(fract(vElev * minorFreq - 0.5) - 0.5) / max(fwidth(vElev * minorFreq), 0.0001);
        float minorLine = 1.0 - min(minorGrad, 1.0);
        float majorFreq = 3.375;
        float majorGrad = abs(fract(vElev * majorFreq - 0.5) - 0.5) / max(fwidth(vElev * majorFreq), 0.0001);
        float majorLine = 1.0 - min(majorGrad, 1.0);
        baseCol = mix(baseCol, vec3(0.32, 0.34, 0.38), minorLine * 0.45);
        baseCol = mix(baseCol, vec3(0.68, 0.70, 0.76), majorLine * 0.82);
        diffuseColor.rgb = baseCol;`
      );
    };
    mat.customProgramCacheKey = () => `topo_${surface.key}_${maxElev.toFixed(3)}`;
    return mat;
  }, [surface.key, maxElev]);

  useEffect(() => {
    return () => {
      material.dispose();
    };
  }, [material]);

  const handlePointerDown = (e: ThreeEvent<PointerEvent>) => {
    downPos.current = { x: e.clientX, y: e.clientY };
  };

  const handlePointerUp = (e: ThreeEvent<PointerEvent>) => {
    const dist = Math.hypot(e.clientX - downPos.current.x, e.clientY - downPos.current.y);
    if (dist > 5) return;
    e.stopPropagation();
    const [tx, ty] = worldToDomain(e.point.x, e.point.z, surface);
    onPick(tx, ty);
  };

  return (
    <mesh
      geometry={geometry}
      material={material}
      onPointerDown={handlePointerDown}
      onPointerUp={handlePointerUp}
    />
  );
}

function OptimizerTrails({
  surface,
  trajectories,
  step,
  enabled,
}: {
  surface: SurfaceSpec;
  trajectories: Record<OptimizerId, RacePoint[]>;
  step: number;
  enabled: Record<OptimizerId, boolean>;
}) {
  return (
    <group>
      {OPTIMIZER_SPECS.map((spec) => {
        if (!enabled[spec.id]) return null;
        const pts = trajectories[spec.id];
        if (!pts || pts.length === 0) return null;

        const idx = Math.min(step, pts.length - 1);
        const visiblePts = pts.slice(0, idx + 1).map((p) => {
          const [wx, wy, wz] = domainToWorld(p.x, p.y, p.loss, surface);
          return [wx, wy + 0.028, wz] as [number, number, number];
        });

        const head = visiblePts[visiblePts.length - 1];
        const ribbonPts =
          visiblePts.length >= 2 ? visiblePts : ([visiblePts[0], visiblePts[0]] as [number, number, number][]);

        return (
          <group key={spec.id}>
            <Line
              points={ribbonPts}
              color={spec.color}
              lineWidth={spec.id === "muon" ? 2.4 : 1.7}
              transparent
              opacity={0.85}
            />
            <mesh position={head}>
              <sphereGeometry args={[spec.id === "muon" ? 0.072 : 0.06, 20, 20]} />
              <meshStandardMaterial
                color={spec.color}
                emissive={spec.color}
                emissiveIntensity={spec.id === "muon" ? 0.85 : 0.55}
                roughness={0.2}
              />
            </mesh>
          </group>
        );
      })}
    </group>
  );
}

export function LossTerrain({
  playing,
  speed,
  resetSignal,
  stepSignal,
  stepDelta,
  railOpen,
  onSyncTimeline,
  scrubStep,
}: LossTerrainProps) {
  const [surfaceKey, setSurfaceKey] = useState<SurfaceKey>("rosenbrock");
  const surface = SURFACES[surfaceKey];

  const [startPt, setStartPt] = useState<[number, number]>(surface.defaultStart);
  const [lr, setLr] = useState(0.08);
  const [momentum, setMomentum] = useState(0.88);
  const [beta2, setBeta2] = useState(0.99);
  const [enabled, setEnabled] = useState<Record<OptimizerId, boolean>>({
    muon: true,
    adamw: true,
    lion: true,
    sgd: true,
  });

  const [step, setStep] = useState(0);
  const prevReset = useRef(resetSignal);
  const prevStepSig = useRef(stepSignal);

  const trajectories = useMemo(
    () => simulateOptimizerRace(surface, startPt, { lr, momentum, beta2, steps: MAX_STEPS }),
    [surface, startPt, lr, momentum, beta2]
  );

  useEffect(() => {
    if (prevReset.current !== resetSignal) {
      prevReset.current = resetSignal;
      setStep(0);
    }
  }, [resetSignal]);

  useEffect(() => {
    if (prevStepSig.current !== stepSignal) {
      prevStepSig.current = stepSignal;
      setStep((s) => Math.max(0, Math.min(MAX_STEPS, s + stepDelta)));
    }
  }, [stepSignal, stepDelta]);

  useEffect(() => {
    if (scrubStep !== null) {
      setStep(Math.max(0, Math.min(MAX_STEPS, Math.round(scrubStep))));
    }
  }, [scrubStep]);

  useEffect(() => {
    onSyncTimeline(step, MAX_STEPS);
  }, [step, onSyncTimeline]);

  useEffect(() => {
    if (!playing) return;
    let rafId = 0;
    let accum = 0;
    let last = performance.now();

    const tick = (now: number) => {
      rafId = requestAnimationFrame(tick);
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      accum += dt * speed;
      const interval = 0.032;
      if (accum >= interval) {
        const adv = Math.floor(accum / interval);
        accum -= adv * interval;
        setStep((prev) => (prev < MAX_STEPS ? Math.min(MAX_STEPS, prev + adv) : prev));
      }
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [playing, speed]);

  const handleSurfaceChange = (key: SurfaceKey) => {
    setSurfaceKey(key);
    setStartPt(SURFACES[key].defaultStart);
    setStep(0);
  };

  const handlePickStart = (x: number, y: number) => {
    setStartPt([x, y]);
    setStep(0);
  };

  // Compute live Log10(Loss) sparkline geometry
  const sparkData = useMemo(() => {
    const w = 248;
    const h = 88;
    const pad = 6;
    const allLogs: number[] = [];

    for (const spec of OPTIMIZER_SPECS) {
      if (!enabled[spec.id]) continue;
      const pts = trajectories[spec.id];
      for (let i = 0; i <= step && i < pts.length; i++) {
        allLogs.push(Math.log10(Math.max(pts[i].loss, 1e-6)));
      }
    }

    const minLog = allLogs.length ? Math.min(...allLogs) : -4;
    const maxLog = allLogs.length ? Math.max(minLog + 0.5, ...allLogs) : 2;

    return OPTIMIZER_SPECS.filter((s) => enabled[s.id]).map((spec) => {
      const pts = trajectories[spec.id];
      const coords: string[] = [];
      for (let i = 0; i <= step && i < pts.length; i++) {
        const lx = pad + (i / MAX_STEPS) * (w - pad * 2);
        const val = Math.log10(Math.max(pts[i].loss, 1e-6));
        const ly = h - pad - ((val - minLog) / (maxLog - minLog)) * (h - pad * 2);
        coords.push(`${lx.toFixed(1)},${ly.toFixed(1)}`);
      }
      return { id: spec.id, color: spec.color, points: coords.join(" ") };
    });
  }, [trajectories, step, enabled]);

  const startEval = useMemo(() => surface.eval(startPt[0], startPt[1]), [surface, startPt]);
  const startGradNorm = useMemo(() => Math.hypot(startEval.gx, startEval.gy), [startEval]);

  const startMarkerPos = useMemo(() => {
    const [wx, wy, wz] = domainToWorld(startPt[0], startPt[1], startEval.loss, surface);
    return [wx, wy + 0.02, wz] as [number, number, number];
  }, [surface, startPt, startEval]);

  return (
    <div className="relative h-full w-full bg-[#050505]">
      <Canvas
        dpr={[1, 2]}
        camera={{ position: [5.4, 4.1, 5.4], fov: 42, near: 0.1, far: 100 }}
        gl={{ antialias: true, powerPreference: "high-performance" }}
      >
        <color attach="background" args={["#050505"]} />
        <fog attach="fog" args={["#050505", 9, 22]} />
        <ambientLight intensity={0.3} />
        <directionalLight position={[5, 8, -4]} intensity={1.8} color="#f4f4f5" />
        <directionalLight position={[-6, 3, 5]} intensity={0.65} color="#a1a1aa" />

        <gridHelper args={[9.6, 24, "#27272a", "#141417"]} position={[0, -0.08, 0]} />

        <TopographicSurface surface={surface} onPick={handlePickStart} />

        {/* Drop-point ring */}
        <mesh position={startMarkerPos} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[0.08, 0.115, 28]} />
          <meshBasicMaterial color="#ffffff" side={THREE.DoubleSide} transparent opacity={0.65} />
        </mesh>

        {/* Global minima subtle crosshairs */}
        {surface.minima.map(([mx, my], idx) => {
          const [wx, wy, wz] = domainToWorld(mx, my, surface.eval(mx, my).loss, surface);
          return (
            <mesh key={idx} position={[wx, wy + 0.015, wz]} rotation={[-Math.PI / 2, 0, 0]}>
              <ringGeometry args={[0.045, 0.075, 16]} />
              <meshBasicMaterial color="#10B981" transparent opacity={0.5} side={THREE.DoubleSide} />
            </mesh>
          );
        })}

        <OptimizerTrails
          surface={surface}
          trajectories={trajectories}
          step={step}
          enabled={enabled}
        />

        <OrbitControls
          makeDefault
          enableDamping
          dampingFactor={0.06}
          maxPolarAngle={Math.PI * 0.48}
          minDistance={3.2}
          maxDistance={15}
          target={[0, 0.55, 0]}
        />
      </Canvas>

      {/* Collapsible Left Inspector Rail */}
      {railOpen && (
        <aside className="hud-panel hud-scroll absolute left-3 top-14 bottom-20 z-10 flex w-[280px] flex-col gap-3.5 overflow-y-auto rounded-sm p-3.5">
          <div className="border-b border-white/[0.08] pb-2.5">
            <div className="flex items-center justify-between">
              <span className="font-mono text-[10px] uppercase tracking-[0.14em] text-[#71717A]">
                01 // LOSS TERRAIN
              </span>
              <button
                onClick={() => {
                  setStartPt(surface.defaultStart);
                  setStep(0);
                }}
                title="Reset drop coordinate to surface default"
                className="font-mono text-[10px] text-[#A1A1AA] transition hover:text-white tabular-nums"
              >
                ({startPt[0].toFixed(2)}, {startPt[1].toFixed(2)}) ↺
              </button>
            </div>
            <p className="mt-1 font-mono text-[10.5px] text-[#A1A1AA]">{surface.formula}</p>
            <div className="mt-1 font-mono text-[10px] text-[#71717A] tabular-nums">
              ‖∇f(x₀, y₀)‖₂ = <span className="text-[#F4F4F5]">{startGradNorm.toFixed(3)}</span>
            </div>
          </div>

          <div className="flex flex-col gap-1.5">
            <label className="font-mono text-[10px] uppercase tracking-[0.12em] text-[#71717A]">
              Surface Manifold
            </label>
            <select
              value={surfaceKey}
              onChange={(e) => handleSurfaceChange(e.target.value as SurfaceKey)}
              className="w-full rounded-sm border border-white/[0.08] bg-[#0A0A0C] px-2.5 py-1.5 font-sans text-xs text-[#F4F4F5] outline-none hover:border-white/[0.18] focus:border-white/30"
            >
              {Object.values(SURFACES).map((s) => (
                <option key={s.key} value={s.key}>
                  {s.label}
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-col gap-2.5 border-y border-white/[0.08] py-3">
            <div>
              <div className="flex justify-between font-mono text-[10px] uppercase tracking-[0.1em] text-[#71717A]">
                <span>Learning Rate</span>
                <span className="text-[#F4F4F5] tabular-nums">{lr.toFixed(3)}</span>
              </div>
              <input
                type="range"
                min={0.01}
                max={0.22}
                step={0.005}
                value={lr}
                onChange={(e) => {
                  setLr(parseFloat(e.target.value));
                  setStep(0);
                }}
                className="precision-slider mt-1"
              />
            </div>

            <div>
              <div className="flex justify-between font-mono text-[10px] uppercase tracking-[0.1em] text-[#71717A]">
                <span>Momentum (β₁)</span>
                <span className="text-[#F4F4F5] tabular-nums">{momentum.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.5}
                max={0.97}
                step={0.01}
                value={momentum}
                onChange={(e) => {
                  setMomentum(parseFloat(e.target.value));
                  setStep(0);
                }}
                className="precision-slider mt-1"
              />
            </div>

            <div>
              <div className="flex justify-between font-mono text-[10px] uppercase tracking-[0.1em] text-[#71717A]">
                <span>Second Moment (β₂)</span>
                <span className="text-[#F4F4F5] tabular-nums">{beta2.toFixed(3)}</span>
              </div>
              <input
                type="range"
                min={0.85}
                max={0.999}
                step={0.001}
                value={beta2}
                onChange={(e) => {
                  setBeta2(parseFloat(e.target.value));
                  setStep(0);
                }}
                className="precision-slider mt-1"
              />
            </div>
          </div>

          <div className="flex flex-col gap-1.5">
            <span className="font-mono text-[10px] uppercase tracking-[0.12em] text-[#71717A]">
              Active Optimizers
            </span>
            {(() => {
              const activeSpecs = OPTIMIZER_SPECS.filter((s) => enabled[s.id]);
              let leaderId: OptimizerId | null = null;
              let bestLoss = Infinity;
              for (const s of activeSpecs) {
                const l = trajectories[s.id][Math.min(step, MAX_STEPS)].loss;
                if (l < bestLoss) {
                  bestLoss = l;
                  leaderId = s.id;
                }
              }
              return OPTIMIZER_SPECS.map((spec) => {
                const pt = trajectories[spec.id][Math.min(step, MAX_STEPS)];
                const active = enabled[spec.id];
                const isLeader = active && spec.id === leaderId && activeSpecs.length > 1;
                return (
                  <button
                    key={spec.id}
                    onClick={() => setEnabled((prev) => ({ ...prev, [spec.id]: !prev[spec.id] }))}
                    className={`flex items-center justify-between rounded-sm border px-2.5 py-1.5 text-left transition ${
                      active
                        ? isLeader
                          ? "border-white/25 bg-white/[0.05]"
                          : "border-white/[0.12] bg-white/[0.03]"
                        : "border-white/[0.04] bg-transparent opacity-40"
                    } hover:border-white/[0.22]`}
                  >
                    <div className="flex items-center gap-2">
                      <span
                        className="h-2 w-2 rounded-[1px]"
                        style={{ backgroundColor: spec.color }}
                      />
                      <span className="text-xs font-medium text-[#F4F4F5]">{spec.label}</span>
                      {isLeader && (
                        <span className="rounded-[2px] border border-[#10B981]/40 bg-[#10B981]/10 px-1 py-0 font-mono text-[8.5px] uppercase tracking-wider text-[#10B981]">
                          LEAD
                        </span>
                      )}
                    </div>
                    <span className="font-mono text-[11px] text-[#D4D4D8] tabular-nums">
                      {pt.loss < 1e-3 ? pt.loss.toExponential(2) : pt.loss.toFixed(4)}
                    </span>
                  </button>
                );
              });
            })()}
          </div>

          <div className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between font-mono text-[10px] uppercase tracking-[0.12em] text-[#71717A]">
              <span>Log₁₀(Loss) vs Step</span>
              <span className="tabular-nums">
                {step}/{MAX_STEPS}
              </span>
            </div>
            <svg
              viewBox="0 0 248 88"
              className="h-[88px] w-full rounded-sm border border-white/[0.08] bg-[#070709]"
            >
              <line x1="6" y1="44" x2="242" y2="44" stroke="rgba(255,255,255,0.05)" strokeDasharray="2 3" />
              {sparkData.map((line) =>
                line.points ? (
                  <polyline
                    key={line.id}
                    fill="none"
                    stroke={line.color}
                    strokeWidth={line.id === "muon" ? 1.8 : 1.35}
                    points={line.points}
                  />
                ) : null
              )}
            </svg>
          </div>

          <p className="font-mono text-[10px] leading-relaxed text-[#71717A]">
            Click any point on the 3D surface to relocate the start coordinate (x₀, y₀).
          </p>
        </aside>
      )}
    </div>
  );
}
