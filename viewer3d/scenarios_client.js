// Scenario gallery for the live 3D viewer (sim/scenarios.py on the server): the Scenario picker, opaque solid
// obstacles extruded through the whole slab (they write depth, so liquid the field smears into a solid is hidden behind
// its faces from every view through the glass, and water meets them flush; main.js swaps in its see-through looks), and
// oil / honey tints in the particles view (the liquid surface tints by material itself). Each frame header carries
// "scenario": {name, label, description,
// obstacles: [{kind: box|capsule, p: [a, b, c, d, e], style: solid|pipe|paddle}], materials: [[count, name], ...] | null,
// moving, recycle, settles, inlet, inlet_velocity, recycled} (null for a plain scene).
// main.js hooks (marked "scenarios"): installScenarios once, scenarioMessage on every text message, updateScenarios
// every frame after the tanks are updated.
import * as THREE from 'three/webgpu';

let ctx = null;          // {scene, views, send, tankHeight, slabDepth, ...}
let picker = null, about = null;
const state = new Map(); // view id -> {obstacleKey, poseKey, group, materialKey, material (Uint8Array)}

const PARTICLE_TINT = { oil: new THREE.Color(0xd9a21e), honey: new THREE.Color(0xa8610f) };
const MATERIAL_INDEX = { water: 0, oil: 1, honey: 2 };
const MATERIAL_NAME = ['water', 'oil', 'honey'];

const STYLES = {
  solid: new THREE.MeshStandardMaterial({ color: 0x4c565e, roughness: 0.62, metalness: 0.08 }),
  pipe: new THREE.MeshStandardMaterial({ color: 0xc3cad0, roughness: 0.38, metalness: 0.05 }),
  paddle: new THREE.MeshStandardMaterial({ color: 0x2f3a43, roughness: 0.4, metalness: 0.45 }),
};

export function installScenarios(context) {
  ctx = context;
  const sceneLabel = document.getElementById('scene')?.closest('label');
  const label = document.createElement('label');
  label.textContent = 'scenario ';
  picker = document.createElement('select');
  picker.id = 'scenario';
  label.appendChild(picker);
  about = document.createElement('div');
  about.className = 'note';
  about.style.cssText = 'white-space: normal; color: #5b6670; margin: -2px 0 6px;';
  if (sceneLabel) { sceneLabel.after(label); label.after(about); }
  picker.onchange = () => ctx.send({ cmd: 'set', scenario: picker.value });
}

export function scenarioMessage(msg) {
  if (!picker) return;
  if (msg.type === 'hello' && msg.scenarios) {
    picker.innerHTML = '';
    for (const [value, text] of [['none', '(none: plain scene)'], ...msg.scenarios]) {
      const o = document.createElement('option');
      o.value = value; o.textContent = text;
      picker.appendChild(o);
    }
  }
  if (msg.config) picker.value = msg.config.scenario ?? 'none';
}

// ------------------------------------------------------------------ geometry (tank coordinates, metres)
function outline(o) {   // closed 2D polygon of an obstacle
  const [a, b, c, d, e] = o.p;
  if (o.kind === 'box') {
    const cs = Math.cos(e), sn = Math.sin(e);
    return [[-c, -d], [c, -d], [c, d], [-c, d]].map(([x, y]) => [a + cs * x - sn * y, b + sn * x + cs * y]);
  }
  const t = Math.atan2(d - b, c - a), pts = [], N = 14;
  for (let k = 0; k <= N; k++) { const q = t - Math.PI / 2 - Math.PI * k / N; pts.push([c + e * Math.cos(q), d + e * Math.sin(q)]); }
  for (let k = 0; k <= N; k++) { const q = t + Math.PI / 2 - Math.PI * k / N; pts.push([a + e * Math.cos(q), b + e * Math.sin(q)]); }
  return pts.reverse();
}

function clip(poly, W, H) {   // Sutherland-Hodgman against the tank interior [0, W] x [0, H]
  const edges = [[(p) => p[0], 0, 1], [(p) => W - p[0], 0, 1], [(p) => p[1], 1, 1], [(p) => H - p[1], 1, 1]];
  for (const [inside] of edges) {
    const out = [];
    for (let i = 0; i < poly.length; i++) {
      const p = poly[i], q = poly[(i + 1) % poly.length], fp = inside(p), fq = inside(q);
      if (fp >= 0) out.push(p);
      if ((fp >= 0) !== (fq >= 0)) { const t = fp / (fp - fq); out.push([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]); }
    }
    poly = out;
    if (!poly.length) break;
  }
  return poly;
}

function buildObstacles(st, obstacles, W) {
  if (st.group) { ctx.scene.remove(st.group); st.group.traverse((m) => m.geometry?.dispose()); }
  const group = new THREE.Group();
  const D = ctx.slabDepth;
  for (const o of obstacles) {
    const poly = clip(outline(o), W, ctx.tankHeight);
    if (poly.length < 3) continue;
    const shape = new THREE.Shape(poly.map(([x, y]) => new THREE.Vector2(x, y)));
    const geometry = new THREE.ExtrudeGeometry(shape, { depth: D, bevelEnabled: false, curveSegments: 8 });
    geometry.translate(0, 0, -D / 2);
    const mesh = new THREE.Mesh(geometry, STYLES[o.style] ?? STYLES.solid);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    group.add(mesh);
  }
  ctx.scene.add(group);
  st.group = group;
}

// ------------------------------------------------------------------ per frame
function ensureState(view) {
  let st = state.get(view.id);
  if (!st) { st = {}; state.set(view.id, st); }
  return st;
}

function expandMaterials(runs, n) {
  const out = new Uint8Array(n);
  let k = 0;
  for (const [count, name] of runs) { out.fill(MATERIAL_INDEX[name] ?? 0, k, Math.min(n, k + count)); k += count; }
  return out;
}

export function updateScenarios(views, count, mode) {
  if (!ctx) return;
  if (picker && about) {
    const sc = views[0]?.header?.scenario;
    about.textContent = sc ? sc.description : '';
    about.hidden = !sc;
  }
  views.forEach((view, i) => {
    const st = ensureState(view);
    const sc = i < count && view.cur ? view.header?.scenario : null;
    const W = view.header?.tank_width;
    // obstacles
    const obstacles = sc?.obstacles ?? [];
    const obstacleKey = JSON.stringify(obstacles.map((o) => [o.kind, o.style, o.p.length]));
    const poseKey = JSON.stringify(obstacles.map((o) => o.p)) + W;
    if (obstacleKey !== st.obstacleKey || poseKey !== st.poseKey) {
      st.obstacleKey = obstacleKey; st.poseKey = poseKey; st.obstacles = obstacles;
      if (obstacles.length) buildObstacles(st, obstacles, W);
      else if (st.group) { ctx.scene.remove(st.group); st.group = null; }
    }
    if (st.group) {
      st.group.visible = !!sc;
      st.group.position.x = view.offsetX - W / 2;
    }
    // materials
    const n = view.cur?.n ?? 0;
    const materialKey = sc?.materials ? JSON.stringify(sc.materials) + n : '';
    if (materialKey !== st.materialKey) {
      st.materialKey = materialKey;
      st.material = materialKey ? expandMaterials(sc.materials, n) : null;
    }
    if (sc && st.material && mode === 'particles') tintParticles(view, st);
  });
}

function tintParticles(view, st) {
  const mesh = view.mesh, n = view.cur.n;
  if (!mesh || !n) return;
  const layers = Math.round(mesh.count / n), col = mesh.instanceColor.array;
  for (let i = 0; i < n; i++) {
    const tint = PARTICLE_TINT[MATERIAL_NAME[st.material[i]]];
    if (!tint || view.cur.comp[i] < 0) continue;
    for (let l = 0; l < layers; l++) { const k = 3 * (l * n + i); col[k] = tint.r; col[k + 1] = tint.g; col[k + 2] = tint.b; }
  }
  mesh.instanceColor.needsUpdate = true;
}
