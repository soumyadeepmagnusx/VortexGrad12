import "./style.css";
import { buildDagPreset, type DagNodeInfo, type DagPresetKey } from "./engine/autograd";
import { ANALYTIC_OPTIMIZERS, type TerrainKey } from "./engine/landscapes";
import type { OdeMethod } from "./engine/flowInference";
import { DagScene } from "./scenes/dagScene";
import { FlowScene } from "./scenes/flowScene";
import { LandscapeScene } from "./scenes/landscapeScene";
import type { DatasetKey, FlowOptKey, TabId, VortexArtifacts } from "./types";

const landscapeEl = document.getElementById("viewport-landscape")!;
const dagEl = document.getElementById("viewport-dag")!;
const flowEl = document.getElementById("viewport-flow")!;

let artifacts: VortexArtifacts | null = null;
let activeTab: TabId = "landscape";

// Track race loss history for live sparkline
const raceHistory: Record<string, number[]> = {};
const visibleOpts = new Set<string>(["SGD", "Momentum", "AdamW", "Lion", "Spectral", "Muon"]);

const optColors: Record<string, string> = {
  SGD: "#ef4444",
  Momentum: "#f59e0b",
  AdamW: "#00f0ff",
  Lion: "#a855f7",
  Spectral: "#10b981",
  Muon: "#10b981",
};

const raceScrubber = document.getElementById("race-scrubber") as HTMLInputElement;
const raceStepVal = document.getElementById("race-step-val")!;
const raceLeaderboard = document.getElementById("race-leaderboard")!;
const raceSparkline = document.getElementById("race-sparkline")!;
const racePlayBtn = document.getElementById("race-play") as HTMLButtonElement;
let racePlaying = true;
let raceAutoRotate = false;

function resetRaceHistory(): void {
  for (const k of Object.keys(raceHistory)) delete raceHistory[k];
}

function renderRaceSparkline(currentStep: number, maxSteps: number): void {
  const keys = Object.keys(raceHistory);
  if (!keys.length) {
    raceSparkline.innerHTML = "";
    return;
  }
  const allVals = keys.flatMap((k) => raceHistory[k].slice(0, currentStep + 1));
  const minV = Math.min(...allVals);
  const maxV = Math.max(minV + 1e-4, ...allVals);
  const w = 280;
  const h = 86;
  const pad = 7;

  const paths = keys
    .filter((k) => visibleOpts.has(k))
    .map((k) => {
      const vals = raceHistory[k];
      if (vals.length < 2) return "";
      const pts = vals
        .map((v, i) => {
          const x = pad + (i / Math.max(1, maxSteps)) * (w - 2 * pad);
          const y = h - pad - ((v - minV) / (maxV - minV)) * (h - 2 * pad);
          return `${x.toFixed(1)},${y.toFixed(1)}`;
        })
        .join(" ");
      return `<polyline fill="none" stroke="${optColors[k] ?? "#fff"}" stroke-width="1.8" points="${pts}" />`;
    })
    .join("");
  raceSparkline.innerHTML = paths;
}

const landscapeScene = new LandscapeScene(landscapeEl, {
  onPickStart: () => {
    resetRaceHistory();
    racePlaying = true;
    racePlayBtn.textContent = "Pause";
  },
  onStepUpdate: (step, maxSteps, losses) => {
    raceScrubber.max = String(maxSteps);
    raceScrubber.value = String(step);
    raceStepVal.textContent = `${step} / ${maxSteps}`;

    if (step === 0) resetRaceHistory();
    for (const [k, v] of Object.entries(losses)) {
      if (!raceHistory[k]) raceHistory[k] = [];
      raceHistory[k][step] = v;
    }

    const sorted = Object.entries(losses).sort((a, b) => a[1] - b[1]);
    raceLeaderboard.innerHTML = sorted
      .map(([name, val]) => {
        const dimmed = visibleOpts.has(name) ? "" : " dimmed";
        const label =
          name === "Spectral"
            ? "Spectral-NS"
            : ANALYTIC_OPTIMIZERS.find((o) => o.key === name)?.label ?? name;
        return `<div class="lb-row${dimmed}" data-opt="${name}">
          <span class="lb-swatch" style="background:${optColors[name] ?? "#fff"}"></span>
          <span class="lb-name">${label}</span>
          <span class="lb-val">${val.toFixed(4)}</span>
        </div>`;
      })
      .join("");

    raceLeaderboard.querySelectorAll<HTMLElement>(".lb-row").forEach((row) => {
      row.onclick = () => {
        const key = row.dataset.opt!;
        if (visibleOpts.has(key)) visibleOpts.delete(key);
        else visibleOpts.add(key);
        landscapeScene.setVisibleOptimizers(visibleOpts);
        renderRaceSparkline(step, maxSteps);
        row.classList.toggle("dimmed", !visibleOpts.has(key));
      };
    });

    renderRaceSparkline(step, maxSteps);
    if (step >= maxSteps) {
      racePlaying = false;
      racePlayBtn.textContent = "Replay";
    }
  },
});

function formatMat(m: number[][]): string {
  return m
    .slice(0, 4)
    .map((r) => "[ " + r.slice(0, 4).map((v) => v.toFixed(3).padStart(7)).join(" ") + (r.length > 4 ? " …" : "") + " ]")
    .join("\n");
}

function renderNodeInspector(node: DagNodeInfo | null): void {
  const insp = document.getElementById("dag-inspector")!;
  if (!node) {
    insp.textContent = "Click any node in the 3D graph to inspect its tensor data, gradient, and Jacobian rule.";
    return;
  }
  insp.innerHTML = `
    <div class="insp-title">
      <span>${node.label} <small style="color:#8b9bb4">(${node.op})</small></span>
      <span style="color:#00f0ff">${node.shape[0]}×${node.shape[1]}</span>
    </div>
    <div class="insp-rule">${node.rule}</div>
    <div><span class="m-label">Forward Value</span><div class="insp-mat">${formatMat(node.value)}</div></div>
    <div><span class="m-label">Backward Gradient (‖∇‖ = ${node.gradNorm.toFixed(4)})</span><div class="insp-mat">${formatMat(node.grad)}</div></div>
  `;
}

const dagScene = new DagScene(dagEl, renderNodeInspector);

function refreshDag(): void {
  const preset = (document.getElementById("dag-preset") as HTMLSelectElement).value as DagPresetKey;
  const gain = parseFloat((document.getElementById("dag-gain") as HTMLInputElement).value);
  document.getElementById("dag-gain-val")!.textContent = `${gain.toFixed(2)}×`;
  const snap = buildDagPreset(preset, gain);
  document.getElementById("dag-title")!.textContent = snap.title;
  document.getElementById("dag-subtitle")!.textContent = snap.subtitle;
  document.getElementById("dag-loss")!.textContent = snap.lossValue.toFixed(5);
  const gc = document.getElementById("dag-gradcheck")!;
  gc.textContent = `${snap.gradCheckMaxErr.toExponential(1)} · OK`;
  dagScene.loadSnapshot(snap);
}

const flowTInput = document.getElementById("flow-t") as HTMLInputElement;
const flowTVal = document.getElementById("flow-t-val")!;
const flowChamfer = document.getElementById("flow-chamfer")!;
const flowStraightness = document.getElementById("flow-straightness")!;
const flowLossSvg = document.getElementById("flow-loss-svg")!;
const flowPlayBtn = document.getElementById("flow-play") as HTMLButtonElement;
let flowPlaying = true;
let activeFlowDataset: DatasetKey = "vortex_spiral";
let activeFlowOpt: FlowOptKey = "muon";

const flowScene = new FlowScene(flowEl, (m) => {
  flowTInput.value = m.currentT.toFixed(2);
  flowTVal.textContent = m.currentT.toFixed(2);
  flowChamfer.textContent = m.chamfer.toFixed(3);
  flowStraightness.textContent = m.straightness.toFixed(3);
});

function renderFlowLossChart(ds: DatasetKey): void {
  if (!artifacts) return;
  const bundle = artifacts.flow_models[ds];
  const muonL = bundle.checkpoints.muon.loss_curve;
  const adamL = bundle.checkpoints.adamw.loss_curve;
  const all = [...muonL, ...adamL];
  const minV = Math.min(...all);
  const maxV = Math.max(minV + 1e-4, ...all);
  const w = 280;
  const h = 86;
  const pad = 8;

  const toPoints = (arr: number[]): string =>
    arr
      .map((v, i) => {
        const x = pad + (i / Math.max(1, arr.length - 1)) * (w - 2 * pad);
        const y = h - pad - ((v - minV) / (maxV - minV)) * (h - 2 * pad);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");

  flowLossSvg.innerHTML = `
    <polyline fill="none" stroke="#00f0ff" stroke-width="1.8" opacity="0.85" points="${toPoints(adamL)}" />
    <polyline fill="none" stroke="#10b981" stroke-width="2.1" points="${toPoints(muonL)}" />
    <text x="12" y="16" fill="#10b981" font-size="9.5" font-family="monospace">■ Muon ${muonL[muonL.length - 1].toFixed(3)}</text>
    <text x="115" y="16" fill="#00f0ff" font-size="9.5" font-family="monospace">■ AdamW ${adamL[adamL.length - 1].toFixed(3)}</text>
  `;
}

// Wire tab switching
const contextHints: Record<TabId, string> = {
  landscape: "Click 3D surface to drop & race optimizers",
  dag: "Click any 3D tensor node to inspect forward values & gradients",
  flow: "Click slice plane to inject a live custom ODE probe particle",
};

document.querySelectorAll<HTMLButtonElement>(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const tab = btn.dataset.tab as TabId;
    activeTab = tab;
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.getAttribute("data-panel") === tab));
    landscapeEl.classList.toggle("active", tab === "landscape");
    dagEl.classList.toggle("active", tab === "dag");
    flowEl.classList.toggle("active", tab === "flow");
    landscapeScene.setVisible(tab === "landscape");
    dagScene.setVisible(tab === "dag");
    flowScene.setVisible(tab === "flow");
    document.getElementById("context-hint")!.textContent = contextHints[tab];
  });
});

// Landscape controls
document.getElementById("terrain-select")!.addEventListener("change", (e) => {
  const key = (e.target as HTMLSelectElement).value as TerrainKey;
  resetRaceHistory();
  document.getElementById("analytic-lr-row")!.style.display = key === "real_pca" ? "none" : "flex";
  document.getElementById("terrain-subtitle")!.textContent =
    key === "real_pca"
      ? "Actual 2D PCA slice of VortexGrad FlowMLP loss showing Python-trained SGD, AdamW & Muon paths."
      : "Click anywhere on the 3D surface to drop & race optimizers.";
  landscapeScene.setTerrain(key);
  racePlaying = true;
  racePlayBtn.textContent = "Pause";
});

document.getElementById("lr-scale")!.addEventListener("input", (e) => {
  const val = parseFloat((e.target as HTMLInputElement).value);
  document.getElementById("lr-scale-val")!.textContent = `${val.toFixed(2)}×`;
  resetRaceHistory();
  landscapeScene.setLrScale(val);
});

racePlayBtn.addEventListener("click", () => {
  if (parseInt(raceScrubber.value, 10) >= parseInt(raceScrubber.max, 10)) {
    landscapeScene.restartRace();
    racePlaying = true;
    racePlayBtn.textContent = "Pause";
    return;
  }
  racePlaying = !racePlaying;
  landscapeScene.setPlaying(racePlaying);
  racePlayBtn.textContent = racePlaying ? "Pause" : "Play";
});

document.getElementById("race-restart")!.addEventListener("click", () => {
  landscapeScene.restartRace();
  racePlaying = true;
  racePlayBtn.textContent = "Pause";
});

const orbitBtn = document.getElementById("race-orbit")!;
orbitBtn.addEventListener("click", () => {
  raceAutoRotate = !raceAutoRotate;
  orbitBtn.classList.toggle("active-toggle", raceAutoRotate);
  landscapeScene.setAutoRotate(raceAutoRotate);
});

raceScrubber.addEventListener("input", () => {
  racePlaying = false;
  racePlayBtn.textContent = "Play";
  landscapeScene.setPlaying(false);
  landscapeScene.scrubStep(parseInt(raceScrubber.value, 10));
});

// DAG controls
document.getElementById("dag-preset")!.addEventListener("change", refreshDag);
document.getElementById("dag-gain")!.addEventListener("input", refreshDag);
document.getElementById("dag-pulse")!.addEventListener("click", () => dagScene.triggerPulse());

// Flow controls
document.getElementById("flow-dataset")!.addEventListener("change", (e) => {
  activeFlowDataset = (e.target as HTMLSelectElement).value as DatasetKey;
  if (artifacts) {
    flowScene.setDataset(artifacts.flow_models[activeFlowDataset], activeFlowOpt);
    renderFlowLossChart(activeFlowDataset);
  }
});

document.querySelectorAll<HTMLButtonElement>("#flow-opt-toggle .seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    activeFlowOpt = btn.dataset.opt as FlowOptKey;
    document.querySelectorAll("#flow-opt-toggle .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    flowScene.setOptimizer(activeFlowOpt);
  });
});

document.querySelectorAll<HTMLButtonElement>("#flow-view-toggle .seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const view = btn.dataset.view as "spacetime" | "flat2d";
    document.querySelectorAll("#flow-view-toggle .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    flowScene.setViewMode(view);
  });
});

const flowStepsInput = document.getElementById("flow-steps") as HTMLInputElement;
const flowMethodSelect = document.getElementById("flow-method") as HTMLSelectElement;
const syncOde = () => {
  const steps = parseInt(flowStepsInput.value, 10);
  document.getElementById("flow-steps-val")!.textContent = String(steps);
  flowScene.setOdeConfig(steps, flowMethodSelect.value as OdeMethod);
};
flowStepsInput.addEventListener("input", syncOde);
flowMethodSelect.addEventListener("change", syncOde);

flowTInput.addEventListener("input", () => {
  flowPlaying = false;
  flowPlayBtn.textContent = "Play";
  flowScene.setPlaying(false);
  const t = parseFloat(flowTInput.value);
  flowTVal.textContent = t.toFixed(2);
  flowScene.setT(t);
});

flowPlayBtn.addEventListener("click", () => {
  flowPlaying = !flowPlaying;
  flowScene.setPlaying(flowPlaying);
  flowPlayBtn.textContent = flowPlaying ? "Pause" : "Play";
});

document.getElementById("flow-resample")!.addEventListener("click", () => flowScene.resampleNoise());
document.getElementById("flow-clear-probes")!.addEventListener("click", () => flowScene.clearCustomProbes());

// Initialize DAG immediately and load Python-exported artifacts
refreshDag();
dagScene.setVisible(false);
flowScene.setVisible(false);

fetch("./data/vortex_artifacts.json")
  .then((res) => {
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json() as Promise<VortexArtifacts>;
  })
  .then((data) => {
    artifacts = data;
    landscapeScene.setPcaData(data.pca_landscape);
    flowScene.setDataset(data.flow_models[activeFlowDataset], activeFlowOpt);
    renderFlowLossChart(activeFlowDataset);
    document.getElementById("artifact-status")!.textContent = "Python Weights Loaded";
    if (activeTab === "flow") flowScene.setVisible(true);
  })
  .catch((err) => {
    document.getElementById("artifact-status")!.textContent = `Artifact Error: ${err.message}`;
  });
