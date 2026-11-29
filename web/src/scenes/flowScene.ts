import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import {
  computeChamfer,
  computeStraightness,
  evalFlowVelocity,
  integrateFlowTrajectories,
  seededGaussianPairs,
  type OdeMethod,
} from "../engine/flowInference";
import type { FlowDatasetBundle, FlowOptKey } from "../types";

export interface FlowMetrics {
  chamfer: number;
  straightness: number;
  currentT: number;
}

export class FlowScene {
  private readonly scene = new THREE.Scene();
  private readonly camera: THREE.PerspectiveCamera;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly controls: OrbitControls;
  private readonly container: HTMLElement;
  private readonly flowGroup = new THREE.Group();
  private readonly fieldGroup = new THREE.Group();
  private readonly raycaster = new THREE.Raycaster();
  private readonly onMetrics: (m: FlowMetrics) => void;

  private bundle: FlowDatasetBundle | null = null;
  private optKey: FlowOptKey = "muon";
  private odeSteps = 16;
  private odeMethod: OdeMethod = "heun";
  private viewMode: "spacetime" | "flat2d" = "spacetime";
  private currentT = 1.0;
  private playing = true;
  private playDir = 1;

  private baseSeeds = seededGaussianPairs(180, 2026);
  private customSeeds: [number, number][] = [];
  private trajectories: [number, number][][] = [];
  private customTrajectories: [number, number][][] = [];

  private particlePoints: THREE.Points | null = null;
  private sliceRing: THREE.Mesh | null = null;
  private slicePlane: THREE.Mesh | null = null;
  private animId = 0;
  private lastTs = 0;
  private disposed = false;
  private downPos = { x: 0, y: 0 };

  private readonly xyScale = 1.25;
  private readonly tHeight = 3.4;

  constructor(container: HTMLElement, onMetrics: (m: FlowMetrics) => void) {
    this.container = container;
    this.onMetrics = onMetrics;

    const w = container.clientWidth || 960;
    const h = container.clientHeight || 640;

    this.camera = new THREE.PerspectiveCamera(44, w / h, 0.1, 100);
    this.camera.position.set(5.2, 4.0, 5.4);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(w, h);
    this.renderer.setClearColor(0x050811, 1);
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.target.set(0, 1.5, 0);

    this.scene.add(new THREE.AmbientLight(0x94a3b8, 1.0));
    const grid = new THREE.GridHelper(7.5, 18, 0x1e293b, 0x0f172a);
    grid.position.y = -0.02;
    this.scene.add(grid);

    this.scene.add(this.flowGroup);
    this.scene.add(this.fieldGroup);

    this.renderer.domElement.addEventListener("pointerdown", this.onPointerDown);
    this.renderer.domElement.addEventListener("pointerup", this.onPointerUp);
    window.addEventListener("resize", this.onResize);

    this.lastTs = performance.now();
    this.loop(this.lastTs);
  }

  setDataset(bundle: FlowDatasetBundle, optKey: FlowOptKey): void {
    this.bundle = bundle;
    this.optKey = optKey;
    this.recomputeFlow();
  }

  setOptimizer(optKey: FlowOptKey): void {
    this.optKey = optKey;
    this.recomputeFlow();
  }

  setOdeConfig(steps: number, method: OdeMethod): void {
    this.odeSteps = steps;
    this.odeMethod = method;
    this.recomputeFlow();
  }

  setViewMode(mode: "spacetime" | "flat2d"): void {
    this.viewMode = mode;
    if (mode === "flat2d") {
      this.camera.position.set(0, 7.6, 0.01);
      this.controls.target.set(0, 0, 0);
    } else {
      this.camera.position.set(5.2, 4.0, 5.4);
      this.controls.target.set(0, 1.5, 0);
    }
    this.controls.update();
    this.rebuildVisuals();
  }

  setT(t: number): void {
    this.currentT = Math.max(0, Math.min(1, t));
    this.updateSliceAndParticles();
    this.rebuildVectorField();
  }

  setPlaying(playing: boolean): void {
    this.playing = playing;
  }

  clearCustomProbes(): void {
    this.customSeeds = [];
    this.recomputeFlow();
  }

  resampleNoise(): void {
    this.baseSeeds = seededGaussianPairs(180, Math.floor(Math.random() * 100000));
    this.recomputeFlow();
  }

  private toWorld(x: number, y: number, t: number): THREE.Vector3 {
    const height = this.viewMode === "spacetime" ? t * this.tHeight : 0.04;
    return new THREE.Vector3(x * this.xyScale, height, y * this.xyScale);
  }

  private recomputeFlow(): void {
    if (!this.bundle) return;
    const ckpt = this.bundle.checkpoints[this.optKey];
    this.trajectories = integrateFlowTrajectories(ckpt.weights, this.baseSeeds, this.odeSteps, this.odeMethod);
    this.customTrajectories = integrateFlowTrajectories(
      ckpt.weights,
      this.customSeeds,
      this.odeSteps,
      this.odeMethod
    );

    const finals = this.trajectories.map((tr) => tr[tr.length - 1]);
    const chamfer = computeChamfer(finals, this.bundle.target_points);
    const straightness = computeStraightness(this.trajectories);
    this.onMetrics({ chamfer, straightness, currentT: this.currentT });

    this.rebuildVisuals();
  }

  private rebuildVisuals(): void {
    if (!this.bundle) return;
    this.clearGroup(this.flowGroup);

    // 1. Target manifold points at t=1
    const targetPositions = new Float32Array(this.bundle.target_points.length * 3);
    this.bundle.target_points.forEach(([x, y], i) => {
      const p = this.toWorld(x, y, 1.0);
      targetPositions[i * 3] = p.x;
      targetPositions[i * 3 + 1] = p.y - 0.02;
      targetPositions[i * 3 + 2] = p.z;
    });
    const tgtGeo = new THREE.BufferGeometry();
    tgtGeo.setAttribute("position", new THREE.BufferAttribute(targetPositions, 3));
    const tgtPts = new THREE.Points(
      tgtGeo,
      new THREE.PointsMaterial({ color: 0x10b981, size: 0.075, transparent: true, opacity: 0.55 })
    );
    this.flowGroup.add(tgtPts);

    // 2. Trajectory curves (subset of 95 base trajectories for crispness)
    const showCount = Math.min(95, this.trajectories.length);
    for (let i = 0; i < showCount; i++) {
      const tr = this.trajectories[i];
      const pts: THREE.Vector3[] = [];
      const cols: number[] = [];
      for (let s = 0; s < tr.length; s++) {
        const u = s / (tr.length - 1);
        pts.push(this.toWorld(tr[s][0], tr[s][1], u));
        cols.push(0.1 + 0.85 * u, 0.55 + 0.35 * u, 0.98 - 0.5 * u);
      }
      const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
      lineGeo.setAttribute("color", new THREE.Float32BufferAttribute(cols, 3));
      const line = new THREE.Line(
        lineGeo,
        new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.28 })
      );
      this.flowGroup.add(line);
    }

    // 3. Custom clicked user probe trajectories
    for (const tr of this.customTrajectories) {
      const pts = tr.map((pt, s) => this.toWorld(pt[0], pt[1], s / (tr.length - 1)));
      const line = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(pts),
        new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.95 })
      );
      this.flowGroup.add(line);
    }

    // 4. Advected glowing particles at currentT
    const totalParticles = this.trajectories.length + this.customTrajectories.length;
    const pPos = new Float32Array(totalParticles * 3);
    const pCol = new Float32Array(totalParticles * 3);
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute("position", new THREE.BufferAttribute(pPos, 3));
    pGeo.setAttribute("color", new THREE.BufferAttribute(pCol, 3));
    this.particlePoints = new THREE.Points(
      pGeo,
      new THREE.PointsMaterial({ size: 0.125, vertexColors: true })
    );
    this.flowGroup.add(this.particlePoints);

    // 5. Time-slice raycast plane + glowing perimeter frame
    const planeGeo = new THREE.PlaneGeometry(7.2, 7.2);
    planeGeo.rotateX(-Math.PI / 2);
    this.slicePlane = new THREE.Mesh(
      planeGeo,
      new THREE.MeshBasicMaterial({
        color: 0x00f0ff,
        transparent: true,
        opacity: 0.045,
        side: THREE.DoubleSide,
      })
    );
    const ringGeo = new THREE.EdgesGeometry(planeGeo);
    this.sliceRing = new THREE.LineSegments(
      ringGeo,
      new THREE.LineBasicMaterial({ color: 0x00f0ff, transparent: true, opacity: 0.4 })
    ) as unknown as THREE.Mesh;
    this.flowGroup.add(this.slicePlane, this.sliceRing);

    this.updateSliceAndParticles();
    this.rebuildVectorField();
  }

  private sampleTrajAt(traj: [number, number][], t: number): [number, number] {
    const f = t * (traj.length - 1);
    const i0 = Math.max(0, Math.min(traj.length - 2, Math.floor(f)));
    const alpha = f - i0;
    return [
      traj[i0][0] * (1 - alpha) + traj[i0 + 1][0] * alpha,
      traj[i0][1] * (1 - alpha) + traj[i0 + 1][1] * alpha,
    ];
  }

  private updateSliceAndParticles(): void {
    if (!this.particlePoints || !this.slicePlane || !this.sliceRing) return;
    const ySlice = this.viewMode === "spacetime" ? this.currentT * this.tHeight : 0.04;
    this.slicePlane.position.y = ySlice;
    this.sliceRing.position.y = ySlice;

    const posAttr = this.particlePoints.geometry.attributes.position as THREE.BufferAttribute;
    const colAttr = this.particlePoints.geometry.attributes.color as THREE.BufferAttribute;
    const allTrajs = [...this.trajectories, ...this.customTrajectories];
    for (let i = 0; i < allTrajs.length; i++) {
      const [px, py] = this.sampleTrajAt(allTrajs[i], this.currentT);
      const w = this.toWorld(px, py, this.currentT);
      posAttr.setXYZ(i, w.x, w.y + 0.015, w.z);
      if (i >= this.trajectories.length) {
        colAttr.setXYZ(i, 1.0, 0.72, 0.16);
      } else {
        colAttr.setXYZ(i, 0.0 + 0.15 * this.currentT, 0.85, 1.0 - 0.35 * this.currentT);
      }
    }
    posAttr.needsUpdate = true;
    colAttr.needsUpdate = true;
  }

  private rebuildVectorField(): void {
    if (!this.bundle) return;
    this.clearGroup(this.fieldGroup);
    const weights = this.bundle.checkpoints[this.optKey].weights;
    const gridN = 11;
    const bound = 2.2;
    const verts: number[] = [];
    const cols: number[] = [];
    const yPos = (this.viewMode === "spacetime" ? this.currentT * this.tHeight : 0.04) + 0.01;

    for (let ix = 0; ix < gridN; ix++) {
      for (let iy = 0; iy < gridN; iy++) {
        const x = -bound + (2 * bound * ix) / (gridN - 1);
        const y = -bound + (2 * bound * iy) / (gridN - 1);
        const [vx, vy] = evalFlowVelocity(weights, x, y, this.currentT);
        const mag = Math.hypot(vx, vy);
        const scale = Math.min(0.28, 0.09 * mag);
        const nx = mag > 1e-6 ? vx / mag : 0;
        const ny = mag > 1e-6 ? vy / mag : 0;
        const wx = x * this.xyScale;
        const wz = y * this.xyScale;
        verts.push(wx, yPos, wz, wx + nx * scale * this.xyScale, yPos, wz + ny * scale * this.xyScale);
        const heat = Math.min(1, mag / 3.0);
        cols.push(0.2, 0.55, 0.8, 0.2 + 0.8 * heat, 0.85 - 0.3 * heat, 1.0 - 0.6 * heat);
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(verts, 3));
    geo.setAttribute("color", new THREE.Float32BufferAttribute(cols, 3));
    this.fieldGroup.add(
      new THREE.LineSegments(
        geo,
        new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.72 })
      )
    );
  }

  private onPointerDown = (e: PointerEvent): void => {
    this.downPos = { x: e.clientX, y: e.clientY };
  };

  private onPointerUp = (e: PointerEvent): void => {
    if (!this.slicePlane || Math.hypot(e.clientX - this.downPos.x, e.clientY - this.downPos.y) > 5) return;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((e.clientX - rect.left) / rect.width) * 2 - 1,
      -((e.clientY - rect.top) / rect.height) * 2 + 1
    );
    this.raycaster.setFromCamera(ndc, this.camera);
    const hits = this.raycaster.intersectObject(this.slicePlane);
    if (hits.length > 0) {
      const pt = hits[0].point;
      this.customSeeds.push([pt.x / this.xyScale, pt.z / this.xyScale]);
      this.recomputeFlow();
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

    if (this.playing && this.bundle) {
      this.currentT += this.playDir * dt * 0.28;
      if (this.currentT >= 1.0) {
        this.currentT = 1.0;
        this.playDir = -1;
      } else if (this.currentT <= 0.0) {
        this.currentT = 0.0;
        this.playDir = 1;
      }
      this.updateSliceAndParticles();
      this.rebuildVectorField();
      this.onMetrics({
        chamfer: computeChamfer(
          this.trajectories.map((tr) => tr[tr.length - 1]),
          this.bundle.target_points
        ),
        straightness: computeStraightness(this.trajectories),
        currentT: this.currentT,
      });
    }

    this.controls.update();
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
    this.clearGroup(this.flowGroup);
    this.clearGroup(this.fieldGroup);
    this.controls.dispose();
    this.renderer.dispose();
  }
}
