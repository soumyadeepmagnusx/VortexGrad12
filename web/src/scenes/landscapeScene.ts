import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import {
  ANALYTIC_OPTIMIZERS,
  ANALYTIC_TERRAINS,
  buildPcaInterpolator,
  simulateAnalyticRace,
  type OptRaceKey,
  type RaceStep,
  type TerrainKey,
} from "../engine/landscapes";
import type { PcaLandscapeData } from "../types";

export interface LandscapeCallbacks {
  onPickStart: (x: number, y: number) => void;
  onStepUpdate: (step: number, maxSteps: number, losses: Record<string, number>) => void;
}

function plasmaColor(t: number): [number, number, number] {
  const c = Math.max(0, Math.min(1, t));
  if (c < 0.25) {
    const u = c / 0.25;
    return [0.05 + 0.04 * u, 0.1 + 0.35 * u, 0.28 + 0.44 * u];
  }
  if (c < 0.55) {
    const u = (c - 0.25) / 0.3;
    return [0.09 + 0.32 * u, 0.45 - 0.18 * u, 0.72 + 0.22 * u];
  }
  if (c < 0.82) {
    const u = (c - 0.55) / 0.27;
    return [0.41 + 0.52 * u, 0.27 + 0.15 * u, 0.94 - 0.58 * u];
  }
  const u = (c - 0.82) / 0.18;
  return [0.93 + 0.07 * u, 0.42 + 0.48 * u, 0.36 - 0.18 * u];
}

export class LandscapeScene {
  private readonly scene = new THREE.Scene();
  private readonly camera: THREE.PerspectiveCamera;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly controls: OrbitControls;
  private readonly container: HTMLElement;
  private readonly callbacks: LandscapeCallbacks;
  private readonly rootGroup = new THREE.Group();
  private readonly raceGroup = new THREE.Group();
  private readonly raycaster = new THREE.Raycaster();

  private surfaceMesh: THREE.Mesh | null = null;
  private startMarker: THREE.Mesh | null = null;
  private terrainKey: TerrainKey = "saddle_cliff";
  private pcaData: PcaLandscapeData | null = null;
  private lrScale = 1.0;
  private startPoint: [number, number] = [-1.85, 1.55];
  private range = 2.6;
  private heightScale = 0.72;
  private maxZ = 2.0;
  private minZ = 0.0;

  private trajectories: Record<string, RaceStep[]> = {};
  private trailLines: Record<string, THREE.Line> = {};
  private heads: Record<string, THREE.Mesh> = {};
  private dropLines: Record<string, THREE.Line> = {};
  private visibleOpts = new Set<string>(["SGD", "Momentum", "AdamW", "Lion", "Spectral", "Muon"]);

  private currentStep = 0;
  private maxSteps = 160;
  private playing = true;
  private autoRotate = false;
  private accumTime = 0;
  private animId = 0;
  private lastTs = 0;
  private downPos = { x: 0, y: 0 };
  private disposed = false;

  constructor(container: HTMLElement, callbacks: LandscapeCallbacks) {
    this.container = container;
    this.callbacks = callbacks;

    const width = container.clientWidth || 960;
    const height = container.clientHeight || 640;

    this.camera = new THREE.PerspectiveCamera(44, width / height, 0.1, 100);
    this.camera.position.set(5.4, 4.3, 5.6);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(width, height);
    this.renderer.setClearColor(0x050811, 1);
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.target.set(0, 0.6, 0);
    this.controls.maxPolarAngle = Math.PI * 0.48;
    this.controls.minDistance = 2.8;
    this.controls.maxDistance = 16;

    this.scene.fog = new THREE.FogExp2(0x050811, 0.032);
    this.scene.add(new THREE.AmbientLight(0x8ba2d0, 0.9));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
    keyLight.position.set(5, 9, 4);
    this.scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0x00f0ff, 0.55);
    rimLight.position.set(-6, 4, -5);
    this.scene.add(rimLight);

    const grid = new THREE.GridHelper(9.5, 24, 0x1e293b, 0x0f172a);
    grid.position.y = -0.18;
    this.scene.add(grid);

    this.scene.add(this.rootGroup);
    this.scene.add(this.raceGroup);

    this.renderer.domElement.addEventListener("pointerdown", this.onPointerDown);
    this.renderer.domElement.addEventListener("pointerup", this.onPointerUp);
    window.addEventListener("resize", this.onResize);

    this.rebuildTerrain();
    this.lastTs = performance.now();
    this.loop(this.lastTs);
  }

  setPcaData(pca: PcaLandscapeData): void {
    this.pcaData = pca;
    if (this.terrainKey === "real_pca") {
      this.rebuildTerrain();
    }
  }

  setTerrain(key: TerrainKey): void {
    this.terrainKey = key;
    if (key !== "real_pca") {
      this.startPoint = [...ANALYTIC_TERRAINS[key].defaultStart];
    }
    this.rebuildTerrain();
  }

  setLrScale(scale: number): void {
    this.lrScale = scale;
    if (this.terrainKey !== "real_pca") {
      this.rerunRace();
    }
  }

  setStartPoint(x: number, y: number): void {
    this.startPoint = [x, y];
    this.rerunRace();
  }

  setVisibleOptimizers(opts: Set<string>): void {
    this.visibleOpts = new Set(opts);
    for (const key of Object.keys(this.trailLines)) {
      const show = this.visibleOpts.has(key);
      this.trailLines[key].visible = show;
      this.heads[key].visible = show;
      this.dropLines[key].visible = show;
    }
  }

  setPlaying(playing: boolean): void {
    this.playing = playing;
  }

  setAutoRotate(rotate: boolean): void {
    this.autoRotate = rotate;
    this.controls.autoRotate = rotate;
    this.controls.autoRotateSpeed = 0.85;
  }

  restartRace(): void {
    this.currentStep = 0;
    this.playing = true;
    this.updateStepVisuals();
  }

  scrubStep(step: number): void {
    this.currentStep = Math.max(0, Math.min(this.maxSteps, Math.round(step)));
    this.updateStepVisuals();
  }

  private worldCoords(tx: number, ty: number, loss: number): THREE.Vector3 {
    const span = 3.2;
    const wx = (tx / this.range) * span;
    const wz = (ty / this.range) * span;
    const normZ = (loss - this.minZ) / Math.max(this.maxZ - this.minZ, 1e-4);
    const wy = normZ * 2.2 * this.heightScale;
    return new THREE.Vector3(wx, wy, wz);
  }

  private rebuildTerrain(): void {
    this.clearGroup(this.rootGroup);
    this.surfaceMesh = null;

    const segs = 82;
    const span = 3.2;
    const geom = new THREE.PlaneGeometry(span * 2, span * 2, segs, segs);
    geom.rotateX(-Math.PI / 2);

    let evalLoss: (x: number, y: number) => number;
    if (this.terrainKey === "real_pca" && this.pcaData) {
      const interp = buildPcaInterpolator(this.pcaData);
      this.range = interp.rangeX;
      this.heightScale = 0.92;
      evalLoss = interp.sampleLoss;
    } else {
      const spec = ANALYTIC_TERRAINS[this.terrainKey === "real_pca" ? "saddle_cliff" : this.terrainKey];
      this.range = spec.range;
      this.heightScale = spec.heightScale;
      evalLoss = (x, y) => spec.eval(x, y).loss;
    }

    const pos = geom.attributes.position as THREE.BufferAttribute;
    const rawLosses = new Float32Array(pos.count);
    let minL = Infinity;
    let maxL = -Infinity;

    for (let i = 0; i < pos.count; i++) {
      const wx = pos.getX(i);
      const wz = pos.getZ(i);
      const tx = (wx / span) * this.range;
      const ty = (wz / span) * this.range;
      const l = evalLoss(tx, ty);
      rawLosses[i] = l;
      if (l < minL) minL = l;
      if (l > maxL) maxL = l;
    }
    this.minZ = minL;
    this.maxZ = Math.max(maxL, minL + 1e-3);

    const colors = new Float32Array(pos.count * 3);
    for (let i = 0; i < pos.count; i++) {
      const norm = (rawLosses[i] - this.minZ) / (this.maxZ - this.minZ);
      pos.setY(i, norm * 2.2 * this.heightScale);
      const [r, g, b] = plasmaColor(norm);
      colors[i * 3] = r;
      colors[i * 3 + 1] = g;
      colors[i * 3 + 2] = b;
    }
    geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geom.computeVertexNormals();

    const mat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.42,
      metalness: 0.12,
      transparent: true,
      opacity: 0.9,
      side: THREE.DoubleSide,
    });
    this.surfaceMesh = new THREE.Mesh(geom, mat);
    this.rootGroup.add(this.surfaceMesh);

    const wireMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      wireframe: true,
      transparent: true,
      opacity: 0.11,
    });
    const wire = new THREE.Mesh(geom, wireMat);
    wire.position.y = 0.004;
    this.rootGroup.add(wire);

    this.rerunRace();
  }

  private rerunRace(): void {
    this.clearGroup(this.raceGroup);
    this.trailLines = {};
    this.heads = {};
    this.dropLines = {};
    this.trajectories = {};

    const palette: Record<string, number> = {};
    for (const opt of ANALYTIC_OPTIMIZERS) palette[opt.key] = opt.hex;
    palette["Muon"] = 0x10b981;

    if (this.terrainKey === "real_pca" && this.pcaData) {
      const interp = buildPcaInterpolator(this.pcaData);
      for (const name of ["SGD", "AdamW", "Muon"] as const) {
        this.trajectories[name] = this.pcaData.trajectories[name].map((p) => {
          const [mx, my] = interp.mapPoint(p.x, p.y);
          return { x: mx, y: my, loss: p.loss };
        });
      }
      this.maxSteps = this.trajectories["Muon"].length - 1;
    } else {
      const spec = ANALYTIC_TERRAINS[this.terrainKey === "real_pca" ? "saddle_cliff" : this.terrainKey];
      const race = simulateAnalyticRace(spec, this.startPoint, this.lrScale, 160);
      for (const key of Object.keys(race) as OptRaceKey[]) {
        this.trajectories[key] = race[key];
      }
      this.maxSteps = 160;

      // Start marker pin
      const sLoss = spec.eval(this.startPoint[0], this.startPoint[1]).loss;
      const startVec = this.worldCoords(this.startPoint[0], this.startPoint[1], sLoss);
      const pinGeo = new THREE.RingGeometry(0.08, 0.13, 24);
      pinGeo.rotateX(-Math.PI / 2);
      this.startMarker = new THREE.Mesh(
        pinGeo,
        new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide })
      );
      this.startMarker.position.copy(startVec).add(new THREE.Vector3(0, 0.03, 0));
      this.raceGroup.add(this.startMarker);
    }

    for (const [key, steps] of Object.entries(this.trajectories)) {
      const color = palette[key] ?? 0xffffff;
      const pts = steps.map((s) => this.worldCoords(s.x, s.y, s.loss).add(new THREE.Vector3(0, 0.03, 0)));
      const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
      lineGeo.setDrawRange(0, 1);
      const lineMat = new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.95 });
      const line = new THREE.Line(lineGeo, lineMat);

      const head = new THREE.Mesh(
        new THREE.SphereGeometry(0.075, 18, 18),
        new THREE.MeshStandardMaterial({
          color,
          emissive: color,
          emissiveIntensity: 0.9,
          roughness: 0.2,
        })
      );
      head.position.copy(pts[0]);

      const dropGeo = new THREE.BufferGeometry().setFromPoints([
        pts[0],
        new THREE.Vector3(pts[0].x, -0.18, pts[0].z),
      ]);
      const dropLine = new THREE.Line(
        dropGeo,
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.35 })
      );

      const show = this.visibleOpts.has(key);
      line.visible = show;
      head.visible = show;
      dropLine.visible = show;

      this.trailLines[key] = line;
      this.heads[key] = head;
      this.dropLines[key] = dropLine;
      this.raceGroup.add(line, head, dropLine);
    }

    this.currentStep = 0;
    this.updateStepVisuals();
  }

  private updateStepVisuals(): void {
    const losses: Record<string, number> = {};
    for (const [key, steps] of Object.entries(this.trajectories)) {
      const idx = Math.min(this.currentStep, steps.length - 1);
      const step = steps[idx];
      losses[key] = step.loss;

      const line = this.trailLines[key];
      const head = this.heads[key];
      const drop = this.dropLines[key];
      if (!line || !head || !drop) continue;

      line.geometry.setDrawRange(0, idx + 1);
      const pos = this.worldCoords(step.x, step.y, step.loss).add(new THREE.Vector3(0, 0.04, 0));
      head.position.copy(pos);

      const dropAttr = drop.geometry.attributes.position as THREE.BufferAttribute;
      dropAttr.setXYZ(0, pos.x, pos.y, pos.z);
      dropAttr.setXYZ(1, pos.x, -0.18, pos.z);
      dropAttr.needsUpdate = true;
    }
    this.callbacks.onStepUpdate(this.currentStep, this.maxSteps, losses);
  }

  private onPointerDown = (e: PointerEvent): void => {
    this.downPos = { x: e.clientX, y: e.clientY };
  };

  private onPointerUp = (e: PointerEvent): void => {
    if (this.terrainKey === "real_pca" || !this.surfaceMesh) return;
    const dist = Math.hypot(e.clientX - this.downPos.x, e.clientY - this.downPos.y);
    if (dist > 5) return;

    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((e.clientX - rect.left) / rect.width) * 2 - 1,
      -((e.clientY - rect.top) / rect.height) * 2 + 1
    );
    this.raycaster.setFromCamera(ndc, this.camera);
    const hits = this.raycaster.intersectObject(this.surfaceMesh);
    if (hits.length > 0) {
      const p = hits[0].point;
      const span = 3.2;
      const tx = Math.max(-this.range, Math.min(this.range, (p.x / span) * this.range));
      const ty = Math.max(-this.range, Math.min(this.range, (p.z / span) * this.range));
      this.startPoint = [tx, ty];
      this.rerunRace();
      this.playing = true;
      this.callbacks.onPickStart(tx, ty);
    }
  };

  private onResize = (): void => {
    if (this.disposed) return;
    const w = this.container.clientWidth || 960;
    const h = this.container.clientHeight || 640;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  };

  private loop = (ts: number): void => {
    if (this.disposed) return;
    this.animId = requestAnimationFrame(this.loop);
    const dt = Math.min(0.05, (ts - this.lastTs) / 1000);
    this.lastTs = ts;

    if (this.playing) {
      this.accumTime += dt;
      const stepInterval = this.terrainKey === "real_pca" ? 0.065 : 0.032;
      if (this.accumTime >= stepInterval) {
        this.accumTime = 0;
        if (this.currentStep < this.maxSteps) {
          this.currentStep += 1;
          this.updateStepVisuals();
        } else {
          this.playing = false;
        }
      }
    }

    if (this.autoRotate) {
      this.controls.update();
    } else {
      this.controls.update();
    }
    this.renderer.render(this.scene, this.camera);
  };

  private clearGroup(group: THREE.Group): void {
    while (group.children.length > 0) {
      const obj = group.children.pop()!;
      group.remove(obj);
      if ((obj as THREE.Mesh).geometry) (obj as THREE.Mesh).geometry.dispose();
      const mat = (obj as THREE.Mesh).material;
      if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
      else if (mat) mat.dispose();
    }
  }

  setVisible(active: boolean): void {
    if (active) this.onResize();
  }

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.animId);
    window.removeEventListener("resize", this.onResize);
    this.renderer.domElement.removeEventListener("pointerdown", this.onPointerDown);
    this.renderer.domElement.removeEventListener("pointerup", this.onPointerUp);
    this.clearGroup(this.rootGroup);
    this.clearGroup(this.raceGroup);
    this.controls.dispose();
    this.renderer.dispose();
  }
}
