// Drop tool for the live 3D viewer: pick an item (ball, stone, crate, log), click a tank, and the server drops a 2D
// rigid body into that tank (or every tank) that floats, sinks and tumbles with the learned fluid (server.py +
// bodies2d.py). Each frame header carries "objects": [{id, kind, shape, x, y, angle, size: [a, b], sub}] in sim metres;
// this module draws them as meshes through the slab depth, interpolated between frames like the particles.
// The ray-marched liquid surface is opaque, so each item also has an "underwater" copy drawn over the water (no depth
// test) below the local water line only, tinted by the water: a submerged or sunken item stays visible.
// main.js hooks (marked "objects (drop tool)"): installObjects once, dropItem on a click, updateObjects every frame.
import * as THREE from 'three/webgpu';
import { Fn, If, Discard, texture, uv, uniform, vec3, vec4, float, mix, max, dot, clamp, normalize, positionWorld, normalWorld }
  from 'three/tsl';

const KINDS = ['ball', 'stone', 'crate', 'log'];
const SAVED = 'nefo-viewer3d-objects';
const GLASS_GAP = 0.003;          // m between an item and the front / back glass
const INK = '#1e2a33';
const COLUMN = 0.02;              // m: water-line columns (as the server's bodies2d.COLUMN)
const DEEP = new THREE.Color(0x1550b0);   // the page's water blue (linear)

let ctx = null;                   // {scene, views, send, tankHeight, slabDepth}
let ui = null;                    // {item, target}
let looks = null;                 // kind -> {geometry, material}
const meshes = new Map();         // `${tank}:${id}` -> mesh

function canvasTexture(size, draw, repeat = null) {
  const canvas = document.createElement('canvas');
  canvas.width = size[0]; canvas.height = size[1];
  draw(canvas.getContext('2d'), size[0], size[1]);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  if (repeat) { texture.wrapS = texture.wrapT = THREE.RepeatWrapping; texture.repeat.set(...repeat); }
  return texture;
}

function rng(seed) {   // mulberry32
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeLooks(slabDepth) {
  const depth = slabDepth - 2 * GLASS_GAP;
  // ball: signal orange with an ink seam on the equator and one meridian, so its spin reads
  const ballMap = canvasTexture([512, 256], (g, w, h) => {
    g.fillStyle = '#e4572e'; g.fillRect(0, 0, w, h);
    g.fillStyle = INK;
    g.fillRect(0, h / 2 - 5, w, 10);
    g.fillRect(w / 4 - 4, 0, 8, h); g.fillRect((3 * w) / 4 - 4, 0, 8, h);
  });
  const ball = {
    geometry: new THREE.SphereGeometry(1, 40, 24),
    material: new THREE.MeshPhysicalMaterial({ map: ballMap, roughness: 0.38, clearcoat: 0.6, clearcoatRoughness: 0.25 }),
    scale: (a) => [a, a, Math.min(a, depth / 2)],
    under: { map: ballMap },
  };
  // stone: a lumpy grey pebble, stretched through the slab
  const stoneGeometry = new THREE.IcosahedronGeometry(1, 3);
  const pos = stoneGeometry.attributes.position, r = rng(11), bumps = [];
  for (let i = 0; i < 7; i++) bumps.push([r() * 2 - 1, r() * 2 - 1, r() * 2 - 1, 0.06 + 0.08 * r()]);
  const v = new THREE.Vector3();
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i).normalize();
    let k = 1;
    for (const [bx, by, bz, s] of bumps) k += s * Math.max(0, v.x * bx + v.y * by + v.z * bz) ** 3;
    v.multiplyScalar(k / 1.06);
    pos.setXYZ(i, v.x, v.y, v.z);
  }
  stoneGeometry.computeVertexNormals();
  const stone = {
    geometry: stoneGeometry,
    material: new THREE.MeshStandardMaterial({ color: 0x858b90, roughness: 0.88, metalness: 0.02, flatShading: true }),
    scale: (a) => [a, a, depth / 2],
    under: { color: new THREE.Color(0x858b90) },
  };
  // crate: warm wood planks in a frame with a diagonal brace
  const crateMap = canvasTexture([256, 256], (g, w, h) => {
    const wood = rng(5);
    g.fillStyle = '#b98550'; g.fillRect(0, 0, w, h);
    for (let i = 0; i < 90; i++) {   // grain
      g.strokeStyle = `rgba(110, 70, 35, ${0.08 + 0.12 * wood()})`;
      g.lineWidth = 1 + 2 * wood();
      const y = wood() * h;
      g.beginPath(); g.moveTo(0, y); g.bezierCurveTo(w / 3, y + 6 * (wood() - 0.5), (2 * w) / 3, y + 6 * (wood() - 0.5), w, y); g.stroke();
    }
    g.fillStyle = '#6e4626';
    for (const y of [h / 3, (2 * h) / 3]) g.fillRect(0, y - 3, w, 6);   // plank gaps
    g.strokeStyle = '#8e5c30'; g.lineWidth = 26; g.strokeRect(13, 13, w - 26, h - 26);   // frame
    g.strokeStyle = '#5e3b1f'; g.lineWidth = 3; g.strokeRect(27, 27, w - 54, h - 54); g.strokeRect(1.5, 1.5, w - 3, h - 3);
    g.save(); g.beginPath(); g.rect(27, 27, w - 54, h - 54); g.clip();
    g.strokeStyle = '#9a6535'; g.lineWidth = 22; g.beginPath(); g.moveTo(20, h - 20); g.lineTo(w - 20, 20); g.stroke();
    g.strokeStyle = '#5e3b1f'; g.lineWidth = 2;
    for (const o of [-12, 12]) { g.beginPath(); g.moveTo(20 + o, h - 20 + o); g.lineTo(w - 20 + o, 20 + o); g.stroke(); }
    g.restore();
    g.fillStyle = INK;   // nails
    for (const [x, y] of [[13, 13], [w - 13, 13], [13, h - 13], [w - 13, h - 13]]) { g.beginPath(); g.arc(x, y, 3, 0, 7); g.fill(); }
  });
  const crate = {
    geometry: new THREE.BoxGeometry(2, 2, 1),
    material: new THREE.MeshStandardMaterial({ map: crateMap, roughness: 0.72 }),
    scale: (a, b) => [a, b, depth],
    under: { map: crateMap },
  };
  // log: bark around, end grain with rings and a crack on both cut faces (the cut faces show its spin)
  const barkMap = canvasTexture([512, 128], (g, w, h) => {
    const b = rng(3);
    g.fillStyle = '#5b3d27'; g.fillRect(0, 0, w, h);
    for (let i = 0; i < 160; i++) {
      g.fillStyle = b() < 0.5 ? `rgba(35, 22, 12, ${0.3 + 0.4 * b()})` : `rgba(140, 105, 70, ${0.15 + 0.2 * b()})`;
      g.fillRect(b() * w, 0, 2 + 6 * b(), h);
    }
  });
  const endMap = canvasTexture([256, 256], (g, w, h) => {
    const e = rng(9), c = w / 2;
    g.fillStyle = '#5b3d27'; g.fillRect(0, 0, w, h);                       // bark rim
    g.fillStyle = '#d2a56c'; g.beginPath(); g.arc(c, c, c * 0.86, 0, 7); g.fill();
    for (let rr = c * 0.8; rr > 6; rr -= 7 + 6 * e()) {
      g.strokeStyle = `rgba(150, 100, 50, ${0.35 + 0.35 * e()})`; g.lineWidth = 1.5 + 1.5 * e();
      g.beginPath(); g.arc(c + 2 * (e() - 0.5), c + 2 * (e() - 0.5), rr, 0, 7); g.stroke();
    }
    g.strokeStyle = '#4a2f1a'; g.lineWidth = 4;                             // radial crack
    g.beginPath(); g.moveTo(c, c); g.lineTo(c + c * 0.62, c - c * 0.32); g.stroke();
  });
  const logGeometry = new THREE.CylinderGeometry(1, 1, 1, 32, 1);
  logGeometry.rotateX(Math.PI / 2);   // axis along z, through the slab
  const log = {
    geometry: logGeometry,
    material: [new THREE.MeshStandardMaterial({ map: barkMap, roughness: 0.95 }),
      new THREE.MeshStandardMaterial({ map: endMap, roughness: 0.8 }),
      new THREE.MeshStandardMaterial({ map: endMap, roughness: 0.8 })],
    scale: (a) => [a, a, depth],
    under: { color: new THREE.Color(0x7a5434) },
  };
  return { ball, stone, crate, log };
}

function injectUi() {
  const panel = document.getElementById('controls');
  const before = [...panel.querySelectorAll('h2')].find((h) => h.textContent.trim().startsWith('Tanks')) ?? null;
  const saved = (() => { try { return JSON.parse(localStorage.getItem(SAVED)) || {}; } catch { return {}; } })();
  const box = document.createElement('div');
  box.innerHTML = `<h2>Items</h2>
    <label>item <select id="obj-item"><option value="none">none (click splashes)</option>
      ${KINDS.map((k) => `<option value="${k}">${k}</option>`).join('')}</select></label>
    <label>drop on <select id="obj-target"><option value="tank">the tank I click</option>
      <option value="all">all tanks</option></select></label>
    <div class="buttons"><button id="obj-clear">Clear items</button></div>`;
  panel.insertBefore(box, before);
  const item = box.querySelector('#obj-item'), target = box.querySelector('#obj-target');
  if (KINDS.includes(saved.item)) item.value = saved.item;
  if (saved.target === 'all') target.value = 'all';
  const save = () => localStorage.setItem(SAVED, JSON.stringify({ item: item.value, target: target.value }));
  item.addEventListener('change', save);
  target.addEventListener('change', save);
  box.querySelector('#obj-clear').addEventListener('click', () => ctx.send({ cmd: 'clear_objects' }));
  return { item, target };
}

// The underwater copy: drawn over the liquid below the water line (lerped between the levels either side of the item),
// darker and bluer with depth. water = (x left, level left, x right, level right) in world metres.
function underwaterMaterial(under) {
  const water = uniform(new THREE.Vector4(0, -1, 1, -1));
  const material = new THREE.MeshBasicNodeMaterial({ depthTest: false, depthWrite: false, transparent: true });
  material.colorNode = Fn(() => {
    const t = clamp(positionWorld.x.sub(water.x).div(max(water.z.sub(water.x), 1e-4)), 0, 1);
    const below = mix(water.y, water.w, t).sub(positionWorld.y);
    If(below.lessThan(0), () => { Discard(); });
    const base = under.map ? texture(under.map, uv()).rgb : vec3(under.color.r, under.color.g, under.color.b);
    const light = float(0.55).add(max(dot(normalWorld, normalize(vec3(0.3, 0.8, 0.5))), 0).mul(0.45));
    const seen = base.mul(light).mul(vec3(0.6, 0.78, 0.92));
    return vec4(mix(seen, vec3(DEEP.r, DEEP.g, DEEP.b), clamp(below.mul(2.2).add(0.22), 0, 0.75)), 1);
  })();
  return { material, water };
}

// Water height per COLUMN-wide column of one frame: liquid (non-spray) particles below the tank top x s^2 / width.
function columnHeights(view, tankHeight) {
  const frame = view.cur;
  if (frame.columns) return frame.columns;
  const { pos, comp, n, header } = frame;
  const columns = new Float32Array(Math.ceil(header.tank_width / COLUMN));
  for (let i = 0; i < n; i++) {
    if (comp[i] < 0 || pos[2 * i + 1] >= tankHeight) continue;
    columns[Math.min(columns.length - 1, Math.max(0, Math.floor(pos[2 * i] / COLUMN)))] += 1;
  }
  const area = header.spacing * header.spacing / COLUMN;
  for (let c = 0; c < columns.length; c++) columns[c] *= area;
  frame.columns = columns;
  return columns;
}

function flankLevel(columns, from, to) {   // mean height over columns [from, to), clipped to the tank; null if empty
  from = Math.max(0, from); to = Math.min(columns.length, to);
  if (to <= from) return null;
  let sum = 0;
  for (let c = from; c < to; c++) sum += columns[c];
  return sum / (to - from);
}

export function installObjects({ scene, views, send, tankHeight = 1.1, slabDepth = 0.1 }) {
  ctx = { scene, views, send, tankHeight, slabDepth };
  looks = makeLooks(slabDepth);
  ui = injectUi();
}

function waterTop(view, x) {   // highest liquid (non-spray) particle within 3 cm of x, in sim metres
  const { pos, comp, n } = view.cur;
  let top = -Infinity;
  for (let i = 0; i < n; i++) {
    const y = pos[2 * i + 1];
    if (comp[i] >= 0 && Math.abs(pos[2 * i] - x) < 0.03 && y > top && y < ctx.tankHeight) top = y;
  }
  return top;
}

// A click (no drag) at {x, y} sim metres, {world} point. Returns true if it dropped an item (main.js then skips its
// splash). Above the water the item drops from just above the click; in the water, from near the top of the tank.
export function dropItem(click) {
  const kind = ui?.item.value;
  if (!KINDS.includes(kind)) return false;
  const view = ctx.views.find((v) => v.cur && v.tank?.visible
    && Math.abs(click.world.x - v.offsetX) <= v.cur.header.tank_width / 2 + 0.02);
  if (!view) return false;
  const inWater = click.y < waterTop(view, click.x) + 0.01;
  const y = inWater ? ctx.tankHeight - 0.15 : Math.min(click.y + 0.06, ctx.tankHeight - 0.1);
  ctx.send({ cmd: 'drop', kind, x: click.x, y, tank: ui.target.value === 'all' ? 'all' : view.id });
  return true;
}

function lerpAngle(a, b, t) {
  let d = b - a;
  d -= 2 * Math.PI * Math.round(d / (2 * Math.PI));
  return a + d * t;
}

// Every render frame: place each tank's items at the interpolated pose between its last two frames.
export function updateObjects(views, count) {
  if (!ctx) return;
  const seen = new Set();
  const now = performance.now() / 1000;
  const surfaceView = document.getElementById('view')?.value !== 'particles';   // the liquid hides what is under it
  views.forEach((view, i) => {
    if (i >= count || !view.cur || !view.tank?.visible) return;
    const h = view.cur.header, list = h.objects;
    if (!list?.length) return;
    const previous = view.prev && view.prev !== view.cur ? new Map((view.prev.header.objects ?? []).map((o) => [o.id, o])) : null;
    const a = h.paused ? 1 : Math.min(1, (now - view.arrival) / view.interval);
    const x0 = view.offsetX - h.tank_width / 2;
    for (const o of list) {
      const key = `${view.id}:${o.id}`;
      let mesh = meshes.get(key);
      if (!mesh) {
        const look = looks[o.kind];
        if (!look) continue;
        mesh = new THREE.Mesh(look.geometry, look.material);
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        mesh.scale.set(...look.scale(o.size[0], o.size[1]));
        const { material, water } = underwaterMaterial(look.under);
        const under = new THREE.Mesh(look.geometry, material);
        under.renderOrder = 1;   // after the liquid, before the front glass
        mesh.add(under);
        mesh.userData = { under, water };
        ctx.scene.add(mesh);
        meshes.set(key, mesh);
      }
      const p = previous?.get(o.id) ?? o;
      const x = p.x + (o.x - p.x) * a;
      mesh.position.set(x0 + x, p.y + (o.y - p.y) * a, 0);
      mesh.rotation.z = lerpAngle(p.angle, o.angle, a);
      const { under, water } = mesh.userData;
      under.visible = surfaceView;
      if (surfaceView) {
        const columns = columnHeights(view, ctx.tankHeight);
        const reach = o.shape === 'box' ? Math.hypot(o.size[0], o.size[1]) : o.size[0];
        const a0 = Math.floor((x - reach) / COLUMN), b0 = Math.floor((x + reach) / COLUMN) + 1;
        const left = flankLevel(columns, a0 - 3, a0), right = flankLevel(columns, b0, b0 + 3);
        water.value.set(x0 + (a0 - 1.5) * COLUMN, left ?? right ?? -1, x0 + (b0 + 1.5) * COLUMN, right ?? left ?? -1);
      }
      seen.add(key);
    }
  });
  for (const [key, mesh] of meshes) {
    if (seen.has(key)) continue;
    ctx.scene.remove(mesh);
    mesh.userData.under.material.dispose();
    meshes.delete(key);
  }
}
