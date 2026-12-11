import { useCallback, useEffect, useState } from "react";
import {
  Github,
  PanelLeftClose,
  PanelLeftOpen,
  Pause,
  Play,
  RotateCcw,
  SkipBack,
  SkipForward,
} from "lucide-react";
import { DagPulse } from "./components/DagPulse";
import { FlowScrubber } from "./components/FlowScrubber";
import { LossTerrain } from "./components/LossTerrain";

type ModuleId = "terrain" | "dag" | "flow";

const MODES: { id: ModuleId; label: string }[] = [
  { id: "terrain", label: "01 LOSS TERRAIN" },
  { id: "dag", label: "02 AUTOGRAD DAG" },
  { id: "flow", label: "03 FLOW MATCHING" },
];

export function App() {
  const [mode, setMode] = useState<ModuleId>("terrain");
  const [playing, setPlaying] = useState<boolean>(true);
  const [speed, setSpeed] = useState<0.5 | 1 | 2>(1);
  const [railOpen, setRailOpen] = useState<boolean>(true);
  const [fps, setFps] = useState<number>(60);

  const [resetSignal, setResetSignal] = useState<number>(0);
  const [stepSignal, setStepSignal] = useState<number>(0);
  const [stepDelta, setStepDelta] = useState<number>(1);
  const [timeline, setTimeline] = useState<{ step: number; max: number }>({ step: 0, max: 200 });
  const [scrubStep, setScrubStep] = useState<number | null>(null);

  // Real FPS monitor
  useEffect(() => {
    let rafId = 0;
    let frames = 0;
    let lastReport = performance.now();

    const tick = (now: number) => {
      rafId = requestAnimationFrame(tick);
      frames += 1;
      if (now - lastReport >= 500) {
        setFps(Math.min(120, Math.round((frames * 1000) / (now - lastReport))));
        frames = 0;
        lastReport = now;
      }
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, []);

  const handleSyncTimeline = useCallback((step: number, max: number) => {
    setTimeline({ step, max });
  }, []);

  const handleModeSwitch = (nextMode: ModuleId) => {
    setMode(nextMode);
    setScrubStep(null);
  };

  const handleStep = (delta: number) => {
    setPlaying(false);
    setScrubStep(null);
    setStepDelta(delta);
    setStepSignal((s) => s + 1);
  };

  const handleReset = useCallback(() => {
    setScrubStep(null);
    setResetSignal((r) => r + 1);
    setPlaying(true);
  }, []);

  // Global keyboard shortcuts for instrument ergonomics
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;

      if (e.code === "Space") {
        e.preventDefault();
        setScrubStep(null);
        setPlaying((p) => !p);
      } else if (e.key === "r" || e.key === "R") {
        handleReset();
      } else if (e.key === "1") {
        handleModeSwitch("terrain");
      } else if (e.key === "2") {
        handleModeSwitch("dag");
      } else if (e.key === "3") {
        handleModeSwitch("flow");
      } else if (e.key === "h" || e.key === "H") {
        setRailOpen((o) => !o);
      } else if (e.key === "[") {
        handleStep(-1);
      } else if (e.key === "]") {
        handleStep(1);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleReset]);

  return (
    <div className="relative h-screen w-screen overflow-hidden bg-[#050505] text-[#F4F4F5]">
      {/* Top Command Bar (48px) */}
      <header className="hud-panel absolute left-0 right-0 top-0 z-30 flex h-12 items-center justify-between gap-2 whitespace-nowrap border-x-0 border-t-0 px-3">
        <div
          className={`pointer-events-none absolute bottom-0 left-0 h-[1px] transition-[width] duration-75 ${
            mode === "flow" ? "bg-[#10B981]/80" : "bg-white/45"
          }`}
          style={{ width: `${((timeline.step / Math.max(1, timeline.max)) * 100).toFixed(2)}%` }}
        />
        <div className="flex shrink-0 items-center gap-2">
          <button
            onClick={() => setRailOpen((o) => !o)}
            title={railOpen ? "Collapse inspector" : "Expand inspector"}
            className="flex h-7 w-7 items-center justify-center rounded-sm border border-white/[0.08] bg-white/[0.02] text-[#A1A1AA] transition hover:border-white/[0.2] hover:text-white"
          >
            {railOpen ? <PanelLeftClose className="h-3.5 w-3.5" /> : <PanelLeftOpen className="h-3.5 w-3.5" />}
          </button>
          <span className="font-mono text-[11px] font-semibold tracking-[0.12em] text-[#F4F4F5]">
            VORTEXGRAD <span className="hidden text-[#71717A] lg:inline">// ENGINE v1.0</span>
          </span>
        </div>

        {/* Center Segmented Mode Switcher */}
        <nav className="flex shrink-0 items-center gap-0.5 rounded-sm border border-white/[0.08] bg-[#08080A] p-0.5">
          {MODES.map((m) => (
            <button
              key={m.id}
              onClick={() => handleModeSwitch(m.id)}
              className={`rounded-sm px-2.5 py-1 font-mono text-[10.5px] tracking-[0.05em] transition md:px-3 md:text-[11px] ${
                mode === m.id
                  ? "bg-white/[0.12] text-white"
                  : "text-[#71717A] hover:text-[#D4D4D8]"
              }`}
            >
              {m.label}
            </button>
          ))}
        </nav>

        {/* Right Telemetry & Actions */}
        <div className="flex shrink-0 items-center gap-1.5 md:gap-2">
          <span className="rounded-sm border border-white/[0.08] bg-[#08080A] px-2 py-1 font-mono text-[10.5px] text-[#71717A] tabular-nums">
            <span className="text-[#10B981]">{fps}</span> FPS
          </span>
          <button
            onClick={() => {
              setScrubStep(null);
              setPlaying((p) => !p);
            }}
            className="flex h-7 items-center gap-1.5 rounded-sm border border-white/[0.08] bg-white/[0.04] px-2.5 font-mono text-[10.5px] text-[#F4F4F5] transition hover:border-white/[0.2]"
          >
            {playing ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
            <span>{playing ? "PAUSE" : "PLAY"}</span>
          </button>
          <button
            onClick={handleReset}
            title="Reset simulation"
            className="flex h-7 w-7 items-center justify-center rounded-sm border border-white/[0.08] bg-white/[0.02] text-[#A1A1AA] transition hover:border-white/[0.2] hover:text-white"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
          <a
            href="https://github.com/soumyadeepmagnusx/VortexGrad12"
            target="_blank"
            rel="noreferrer"
            title="View on GitHub"
            className="flex h-7 w-7 items-center justify-center rounded-sm border border-white/[0.08] bg-white/[0.02] text-[#A1A1AA] transition hover:border-white/[0.2] hover:text-white"
          >
            <Github className="h-3.5 w-3.5" />
          </a>
        </div>
      </header>

      {/* Active Full-Bleed Module */}
      <main className="h-full w-full">
        {mode === "terrain" && (
          <LossTerrain
            playing={playing}
            speed={speed}
            resetSignal={resetSignal}
            stepSignal={stepSignal}
            stepDelta={stepDelta}
            railOpen={railOpen}
            onSyncTimeline={handleSyncTimeline}
            scrubStep={scrubStep}
          />
        )}
        {mode === "dag" && (
          <DagPulse
            playing={playing}
            speed={speed}
            resetSignal={resetSignal}
            stepSignal={stepSignal}
            stepDelta={stepDelta}
            railOpen={railOpen}
            onSyncTimeline={handleSyncTimeline}
            scrubStep={scrubStep}
          />
        )}
        {mode === "flow" && (
          <FlowScrubber
            playing={playing}
            speed={speed}
            resetSignal={resetSignal}
            stepSignal={stepSignal}
            stepDelta={stepDelta}
            railOpen={railOpen}
            onSyncTimeline={handleSyncTimeline}
            scrubStep={scrubStep}
          />
        )}
      </main>

      {/* Bottom Floating Scrubber Dock */}
      <div className="hud-panel absolute bottom-3.5 left-1/2 z-20 flex -translate-x-1/2 items-center gap-3 rounded-full px-4 py-1.5">
        <div className="flex items-center gap-1">
          <button
            onClick={() => handleStep(-1)}
            title="Step backward"
            className="flex h-6 w-6 items-center justify-center rounded-full text-[#A1A1AA] transition hover:bg-white/10 hover:text-white"
          >
            <SkipBack className="h-3 w-3" />
          </button>
          <button
            onClick={() => {
              setScrubStep(null);
              setPlaying((p) => !p);
            }}
            title={playing ? "Pause" : "Play"}
            className="flex h-7 w-7 items-center justify-center rounded-full border border-white/20 bg-white/10 text-white transition hover:bg-white/20"
          >
            {playing ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
          </button>
          <button
            onClick={() => handleStep(1)}
            title="Step forward"
            className="flex h-6 w-6 items-center justify-center rounded-full text-[#A1A1AA] transition hover:bg-white/10 hover:text-white"
          >
            <SkipForward className="h-3 w-3" />
          </button>
        </div>

        <input
          type="range"
          min={0}
          max={timeline.max}
          step={1}
          value={timeline.step}
          onChange={(e) => {
            setPlaying(false);
            setScrubStep(parseInt(e.target.value, 10));
          }}
          className="precision-slider w-44 sm:w-64"
        />

        <span className="min-w-[68px] text-right font-mono text-[10.5px] text-[#A1A1AA] tabular-nums">
          {mode === "flow"
            ? `t ${(timeline.step / Math.max(1, timeline.max)).toFixed(2)}`
            : `${String(timeline.step).padStart(3, "0")}/${timeline.max}`}
        </span>

        <div className="flex items-center gap-0.5 border-l border-white/[0.1] pl-2.5">
          {([0.5, 1, 2] as const).map((s) => (
            <button
              key={s}
              onClick={() => setSpeed(s)}
              className={`rounded-sm px-1.5 py-0.5 font-mono text-[10px] transition ${
                speed === s
                  ? "bg-white/15 text-white"
                  : "text-[#71717A] hover:text-[#D4D4D8]"
              }`}
            >
              {s}x
            </button>
          ))}
        </div>
      </div>

      {/* Subtle Keyboard Legend */}
      <div className="pointer-events-none absolute bottom-4 right-4 z-10 hidden font-mono text-[9.5px] tracking-[0.06em] text-[#52525B] lg:block">
        SPACE PLAY · R RESET · [ ] STEP · 1-3 MODE · H RAIL
      </div>
    </div>
  );
}
export default App;
