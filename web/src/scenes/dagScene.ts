import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { DagNodeInfo, DagSnapshot } from "../engine/autograd";

interface NodeVisual {
  info: DagNodeInfo;
  pos: THREE.Vector3;
  mesh: THREE.Mesh;
  ring?: THREE.Mesh;
  labelEl: HTMLDivElement;
}

interface PulseParticle {
  mesh: THREE.Mesh;
  from: THREE.Vector3;
  ctrl: THREE.Vector3;
  to: THREE.Vector3;
  phase: "forward" | "backward";
  t0: number;
  t1: number;
}

export class DagScene {
  private readonly scene = new THREE.Scene();
  private readonly camera: THREE.PerspectiveCamera;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly controls: OrbitControls;
  private readonly container: HTMLElement;
  private readonly labelLayer: HTMLDivElement;
  private readonly graphGroup = new THREE.Group();
  private readonly pulseGroup = new THREE.Group();
  private readonly raycaster = new THREE.Raycaster();
  private readonly onSelectNode: (node: DagNodeInfo | null) => void;

  private nodeVisuals = new Map<string, NodeVisual>();
  private pulses: PulseParticle[] = [];
  private selectedId: string | null = null;
  private pulseTime = 0;
  private pulseDuration = 2.8;
  private pulseRunning = true;
  private animId = 0;
  private lastTs = 0;
  private disposed = false;
  private downPos = { x: 0, y: 0 };

  constructor(container: HTMLElement, onSelectNode: (node: DagNodeInfo | null) => void) {
    this.container = container;
    this.onSelectNode = onSelectNode;

    const width = container.clientWidth || 960;
    const height = container.clientHeight || 640;

    this.camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);
    this.camera.position.set(0, 1.4, 9.6);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(width, height);
    this.renderer.setClearColor(0x050811, 1);
    container.appendChild(this.renderer.domElement);

    this.labelLayer = document.createElement("div");
    this.labelLayer.className = "dag-label-layer";
    container.appendChild(this.labelLayer);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.minDistance = 4;
    this.controls.maxDistance = 18;

    this.scene.add(new THREE.AmbientLight(0x9cb3dc, 1.0));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.3);
    keyLight.position.set(3, 7, 6);
    this.scene.add(keyLight);

    const grid = new THREE.GridHelper(14, 28, 0x172554, 0x0b1224);
    grid.position.y = -2.6;
    this.scene.add(grid);

    this.scene.add(this.graphGroup);
    this.scene.add(this.pulseGroup);

    this.renderer.domElement.addEventListener("pointerdown", this.onPointerDown);
    this.renderer.domElement.addEventListener("pointerup", this.onPointerUp);
    window.addEventListener("resize", this.onResize);

    this.lastTs = performance.now();
    this.loop(this.lastTs);
  }

  loadSnapshot(snap: DagSnapshot): void {
    this.clearGroup(this.graphGroup);
    this.clearGroup(this.pulseGroup);
    this.nodeVisuals.clear();
    this.pulses = [];
    this.labelLayer.innerHTML = "";

    const maxDepth = Math.max(1, ...snap.nodes.map((n) => n.depth));
    const byDepth = new Map<number, DagNodeInfo[]>();
    for (const n of snap.nodes) {
      const list = byDepth.get(n.depth) ?? [];
      list.push(n);
      byDepth.set(n.depth, list);
    }

    const xSpan = 7.4;
    const positions = new Map<string, THREE.Vector3>();
    for (const [depth, list] of byDepth.entries()) {
      const x = -xSpan * 0.5 + (depth / maxDepth) * xSpan;
      const yStep = list.length > 1 ? 3.5 / Math.max(list.length - 1, 1) : 0;
      list.forEach((n, idx) => {
        const y = list.length > 1 ? 1.75 - idx * yStep : 0;
        const z = Math.sin((depth / maxDepth) * Math.PI) * 0.65 - (idx % 2) * 0.3;
        positions.set(n.id, new THREE.Vector3(x, y, z));
      });
    }

    const roleColor: Record<DagNodeInfo["role"], number> = {
      param: 0xa855f7,
      input: 0x38bdf8,
      op: 0x14b8a6,
      loss: 0xf59e0b,
    };

    for (const n of snap.nodes) {
      const pos = positions.get(n.id)!;
      const color = roleColor[n.role];
      const geom =
        n.role === "param"
          ? new THREE.OctahedronGeometry(0.24, 0)
          : n.role === "input"
          ? new THREE.BoxGeometry(0.36, 0.36, 0.36)
          : n.role === "loss"
          ? new THREE.SphereGeometry(0.3, 24, 24)
          : new THREE.SphereGeometry(0.2, 20, 20);

      const mat = new THREE.MeshStandardMaterial({
        color,
        emissive: color,
        emissiveIntensity: n.role === "loss" ? 0.65 : 0.3,
        roughness: 0.28,
        metalness: 0.15,
      });
      const mesh = new THREE.Mesh(geom, mat);
      mesh.position.copy(pos);
      mesh.userData.nodeId = n.id;
      this.graphGroup.add(mesh);

      let ring: THREE.Mesh | undefined;
      if (n.role === "param" || n.role === "loss") {
        ring = new THREE.Mesh(
          new THREE.TorusGeometry(0.35, 0.016, 12, 32),
          new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.5 })
        );
        ring.position.copy(pos);
        this.graphGroup.add(ring);
      }

      const labelEl = document.createElement("div");
      labelEl.className = `dag-node-badge role-${n.role}`;
      const gradStr = n.gradNorm > 0 ? ` · ∇${n.gradNorm.toFixed(2)}` : "";
      labelEl.innerHTML = `<span class="badge-name">${n.label}</span><span class="badge-meta">${n.shape[0]}×${n.shape[1]}${gradStr}</span>`;
      labelEl.addEventListener("click", () => this.selectNode(n.id));
      this.labelLayer.appendChild(labelEl);

      this.nodeVisuals.set(n.id, { info: n, pos, mesh, ring, labelEl });
    }

    const maxGrad = Math.max(0.01, ...snap.edges.map((e) => e.gradNorm));
    for (const edge of snap.edges) {
      const fromVis = this.nodeVisuals.get(edge.from)!;
      const toVis = this.nodeVisuals.get(edge.to)!;
      const mid = new THREE.Vector3()
        .addVectors(fromVis.pos, toVis.pos)
        .multiplyScalar(0.5)
        .add(new THREE.Vector3(0, 0.28, 0.32));

      const curve = new THREE.QuadraticBezierCurve3(fromVis.pos, mid, toVis.pos);
      const pts = curve.getPoints(24);
      const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
      const strength = Math.min(1, edge.gradNorm / maxGrad);
      const lineMat = new THREE.LineBasicMaterial({
        color: edge.gradNorm > 0 ? 0x60a5fa : 0x334155,
        transparent: true,
        opacity: 0.35 + 0.55 * strength,
      });
      this.graphGroup.add(new THREE.Line(lineGeo, lineMat));

      // Forward pulse particle
      const fwdMesh = new THREE.Mesh(
        new THREE.SphereGeometry(0.055, 12, 12),
        new THREE.MeshBasicMaterial({ color: 0x00f0ff })
      );
      const tStartFwd = (fromVis.info.depth / maxDepth) * 0.42;
      const tEndFwd = Math.min(0.49, (toVis.info.depth / maxDepth) * 0.48 + 0.05);
      this.pulseGroup.add(fwdMesh);
      this.pulses.push({
        mesh: fwdMesh,
        from: fromVis.pos,
        ctrl: mid,
        to: toVis.pos,
        phase: "forward",
        t0: tStartFwd,
        t1: tEndFwd,
      });

      // Backward gradient pulse particle (if gradient flows along this edge)
      if (edge.gradNorm > 1e-9) {
        const radius = 0.05 + 0.045 * strength;
        const bwdMesh = new THREE.Mesh(
          new THREE.SphereGeometry(radius, 12, 12),
          new THREE.MeshBasicMaterial({ color: 0xff7b39 })
        );
        const tStartBwd = 0.52 + ((maxDepth - toVis.info.depth) / maxDepth) * 0.4;
        const tEndBwd = Math.min(0.99, 0.52 + ((maxDepth - fromVis.info.depth) / maxDepth) * 0.44 + 0.05);
        this.pulseGroup.add(bwdMesh);
        this.pulses.push({
          mesh: bwdMesh,
          from: toVis.pos,
          ctrl: mid,
          to: fromVis.pos,
          phase: "backward",
          t0: tStartBwd,
          t1: tEndBwd,
        });
      }
    }

    const lossNode = snap.nodes.find((n) => n.role === "loss") ?? snap.nodes[snap.nodes.length - 1];
    this.selectNode(lossNode?.id ?? null);
    this.triggerPulse();
  }

  triggerPulse(): void {
    this.pulseTime = 0;
    this.pulseRunning = true;
  }

  private selectNode(id: string | null): void {
    this.selectedId = id;
    for (const [nid, vis] of this.nodeVisuals.entries()) {
      const selected = nid === id;
      vis.labelEl.classList.toggle("selected", selected);
      vis.mesh.scale.setScalar(selected ? 1.28 : 1.0);
    }
    this.onSelectNode(id ? this.nodeVisuals.get(id)?.info ?? null : null);
  }

  private onPointerDown = (e: PointerEvent): void => {
    this.downPos = { x: e.clientX, y: e.clientY };
  };

  private onPointerUp = (e: PointerEvent): void => {
    if (Math.hypot(e.clientX - this.downPos.x, e.clientY - this.downPos.y) > 5) return;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((e.clientX - rect.left) / rect.width) * 2 - 1,
      -((e.clientY - rect.top) / rect.height) * 2 + 1
    );
    this.raycaster.setFromCamera(ndc, this.camera);
    const meshes = Array.from(this.nodeVisuals.values()).map((v) => v.mesh);
    const hits = this.raycaster.intersectObjects(meshes);
    if (hits.length > 0) {
      const nodeId = hits[0].object.userData.nodeId as string;
      this.selectNode(nodeId);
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

  private evalQuadBezier(a: THREE.Vector3, b: THREE.Vector3, c: THREE.Vector3, u: number, out: THREE.Vector3): void {
    const inv = 1 - u;
    out.set(
      inv * inv * a.x + 2 * inv * u * b.x + u * u * c.x,
      inv * inv * a.y + 2 * inv * u * b.y + u * u * c.y,
      inv * inv * a.z + 2 * inv * u * b.z + u * u * c.z
    );
  }

  private loop = (ts: number): void => {
    if (this.disposed) return;
    this.animId = requestAnimationFrame(this.loop);
    const dt = Math.min(0.05, (ts - this.lastTs) / 1000);
    this.lastTs = ts;

    if (this.pulseRunning) {
      this.pulseTime = (this.pulseTime + dt / this.pulseDuration) % 1.0;
    }

    const tmp = new THREE.Vector3();
    for (const p of this.pulses) {
      const active = this.pulseTime >= p.t0 && this.pulseTime <= p.t1;
      p.mesh.visible = active;
      if (active) {
        const u = (this.pulseTime - p.t0) / Math.max(1e-4, p.t1 - p.t0);
        this.evalQuadBezier(p.from, p.ctrl, p.to, u, tmp);
        p.mesh.position.copy(tmp);
      }
    }

    const w = this.container.clientWidth || 960;
    const h = this.container.clientHeight || 640;
    for (const vis of this.nodeVisuals.values()) {
      if (vis.ring) {
        vis.ring.rotation.y += dt * 0.7;
        vis.ring.rotation.x += dt * 0.4;
      }
      if (vis.info.role === "param") {
        vis.mesh.rotation.y += dt * 0.45;
      }
      tmp.copy(vis.pos).add(new THREE.Vector3(0, -0.36, 0)).project(this.camera);
      const sx = (tmp.x * 0.5 + 0.5) * w;
      const sy = (-tmp.y * 0.5 + 0.5) * h;
      const visible = tmp.z < 1 && sx > -40 && sx < w + 40 && sy > -20 && sy < h + 20;
      vis.labelEl.style.display = visible ? "flex" : "none";
      vis.labelEl.style.transform = `translate(${sx.toFixed(1)}px, ${sy.toFixed(1)}px) translate(-50%, 0)`;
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
    this.labelLayer.style.display = active ? "block" : "none";
    if (active) this.onResize();
  }

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.animId);
    window.removeEventListener("resize", this.onResize);
    this.renderer.domElement.removeEventListener("pointerdown", this.onPointerDown);
    this.renderer.domElement.removeEventListener("pointerup", this.onPointerUp);
    this.clearGroup(this.graphGroup);
    this.clearGroup(this.pulseGroup);
    this.controls.dispose();
    this.renderer.dispose();
  }
}
