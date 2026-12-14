import * as THREE from "three";

const COLORS = { learned: "#4fc3f7", jacobi: "#ffb74d", pbf: "#ef5350", lbfgs: "#ba68c8", ref: "#81c784" };
const CONVERGENCE_NAMES = { learned: "Learned optimizer", jacobi: "Jacobi (same energy)", lbfgs: "L-BFGS + line search" };

const stage = document.getElementById("stage");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
renderer.setScissorTest(true);
stage.appendChild(renderer.domElement);

let current = null;        // loaded scene
let frame = 0;
let playing = true;
let lastTime = performance.now();
let convIndex = 0;
let convAxis = "iterations";

function methodColor(id) {
  if (id.startsWith("learned")) return id.endsWith("100") ? COLORS.ref : COLORS.learned;
  if (id.startsWith("jacobi")) return COLORS.jacobi;
  if (id.startsWith("pbf")) return COLORS.pbf;
  return "#ffffff";
}

function halfToFloat(h) {
  const s = (h & 0x8000) ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + f / 1024);
}

async function fetchBinary(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return response.arrayBuffer();
}

const vertexShader = `
  attribute float compression;
  uniform float pointSize;
  varying float vCompression;
  void main() {
    vCompression = compression;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = pointSize;
  }`;
const fragmentShader = `
  uniform float range;
  varying float vCompression;
  void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(p, p);
    if (r2 > 1.0) discard;
    float t = clamp(vCompression / range, -1.0, 1.0);
    vec3 rest = vec3(0.86, 0.93, 1.0);
    vec3 sparse = vec3(0.16, 0.47, 0.85);
    vec3 squeezed = vec3(0.95, 0.22, 0.2);
    vec3 color = t < 0.0 ? mix(rest, sparse, -t) : mix(rest, squeezed, t);
    color *= 0.82 + 0.18 * sqrt(1.0 - r2);
    gl_FragColor = vec4(color, 1.0);
  }`;

async function loadScene(name) {
  const base = `data/${name}/`;
  const meta = await (await fetch(base + "meta.json")).json();
  const n = meta.scene.particles;
  const panels = [];
  for (const method of meta.methods) {
    const positions = new Float32Array(await fetchBinary(`${base}${method.id}.pos.f32`));
    const halves = new Uint16Array(await fetchBinary(`${base}${method.id}.c.f16`));
    const compression = new Float32Array(halves.length);
    for (let i = 0; i < halves.length; i++) compression[i] = halfToFloat(halves[i]);

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    geometry.setAttribute("compression", new THREE.BufferAttribute(new Float32Array(n), 1));
    const material = new THREE.ShaderMaterial({
      vertexShader, fragmentShader,
      uniforms: { pointSize: { value: 4 }, range: { value: 0.02 } },
    });
    const scene = new THREE.Scene();
    scene.add(new THREE.Points(geometry, material));
    scene.add(tankLines(meta.scene.tank_width));
    const label = document.createElement("div");
    label.className = "label";
    label.innerHTML = `<b style="color:${methodColor(method.id)}">${method.label}</b><span></span>`;
    stage.appendChild(label);
    panels.push({ method, positions, compression, geometry, material, scene, label });
  }
  return { name, meta, panels, n };
}

function tankLines(width) {
  const height = 1.4;
  const points = [0, height, 0, 0, 0, 0, 0, 0, 0, width, 0, 0, width, 0, 0, width, height, 0];
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(points, 3));
  return new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ color: 0x55606e }));
}

function layout() {
  const width = stage.clientWidth;
  const height = stage.clientHeight;
  renderer.setSize(width, height, false);
  if (!current) return [];
  const count = current.panels.length;
  const cols = count > 2 ? 2 : count;
  const rows = Math.ceil(count / cols);
  const cells = [];
  const tank = current.meta.scene.tank_width;
  const worldW = tank + 0.1;
  const worldH = 1.25;
  current.panels.forEach((panel, index) => {
    const col = index % cols;
    const row = Math.floor(index / cols);
    const cw = width / cols;
    const ch = height / rows;
    const x = col * cw;
    const y = row * ch;
    const scale = Math.min(cw / worldW, (ch - 28) / worldH);
    const camera = new THREE.OrthographicCamera(
      -0.05 - (cw / scale - worldW) / 2, tank + 0.05 + (cw / scale - worldW) / 2,
      worldH, worldH - ch / scale, -1, 1);
    camera.position.z = 0.5;
    panel.material.uniforms.pointSize.value = Math.max(1.5, current.meta.scene.spacing * scale * 1.15 * renderer.getPixelRatio());
    panel.label.style.left = `${x}px`;
    panel.label.style.top = `${y}px`;
    cells.push({ panel, camera, x, y: height - y - ch, w: cw, h: ch });
  });
  return cells;
}

let cells = [];
window.addEventListener("resize", () => { cells = layout(); drawCharts(); });

function updateFrame() {
  const { n, panels, meta } = current;
  for (const panel of panels) {
    const pos = panel.geometry.attributes.position.array;
    const comp = panel.geometry.attributes.compression.array;
    const offset = frame * n;
    for (let i = 0; i < n; i++) {
      pos[3 * i] = panel.positions[2 * (offset + i)];
      pos[3 * i + 1] = panel.positions[2 * (offset + i) + 1];
      comp[i] = panel.compression[offset + i];
    }
    panel.geometry.attributes.position.needsUpdate = true;
    panel.geometry.attributes.compression.needsUpdate = true;
    const step = Math.min(frame * meta.record_every, panel.method.mean_compression.length - 1);
    const failedAt = panel.method.diverged_at;
    const t = step * meta.scene.dt;
    panel.label.querySelector("span").textContent = failedAt != null && t >= failedAt
      ? `DIVERGED at t = ${failedAt.toFixed(2)} s (frozen)`
      : `density error ${(100 * panel.method.mean_compression[step]).toFixed(3)}%  ·  ${panel.method.ms_per_step.toFixed(1)} ms/step`;
  }
  const t = frame * meta.record_every * meta.scene.dt;
  document.getElementById("time").textContent = `t = ${t.toFixed(2)} s  ·  ${n} particles`;
  document.getElementById("scrub").value = frame;
}

function render(now) {
  requestAnimationFrame(render);
  if (!current) return;
  const { meta } = current;
  const speed = parseFloat(document.getElementById("speed").value);
  const frameSeconds = meta.record_every * meta.scene.dt / speed;
  if (playing && now - lastTime >= frameSeconds * 1000) {
    frame = (frame + 1) % meta.frames;
    lastTime = now;
    updateFrame();
    drawErrorChart();
  }
  renderer.setClearColor(0x0d1117);
  for (const cell of cells) {
    renderer.setViewport(cell.x, cell.y, cell.w, cell.h);
    renderer.setScissor(cell.x, cell.y, cell.w, cell.h);
    renderer.render(cell.panel.scene, cell.camera);
  }
}

// ---------------------------------------------------------------- charts (2D canvas)

function setupCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * ratio;
  canvas.height = canvas.clientHeight * ratio;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { ctx, w: canvas.clientWidth, h: canvas.clientHeight };
}

function logAxes(ctx, w, h, xMax, yMin, yMax, xLabel, yFormat) {
  const pad = { l: 52, r: 10, t: 8, b: 26 };
  const px = (x) => pad.l + (x / xMax) * (w - pad.l - pad.r);
  const py = (y) => pad.t + (Math.log10(yMax) - Math.log10(Math.max(y, yMin))) / (Math.log10(yMax) - Math.log10(yMin)) * (h - pad.t - pad.b);
  ctx.strokeStyle = "#2a3340";
  ctx.fillStyle = "#8b96a5";
  ctx.font = "11px system-ui";
  ctx.lineWidth = 1;
  for (let e = Math.ceil(Math.log10(yMin)); e <= Math.floor(Math.log10(yMax)); e++) {
    const y = py(10 ** e);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillText(yFormat(e), 4, y + 4);
  }
  for (let i = 0; i <= 4; i++) {
    const x = (xMax * i) / 4;
    ctx.fillText(Number.isInteger(x) ? x : x.toFixed(1), px(x) - 8, h - 8);
  }
  ctx.fillText(xLabel, w - pad.r - ctx.measureText(xLabel).width, h - 8);
  return { px, py };
}

function polyline(ctx, xs, ys, px, py, color, dashed) {
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.8;
  ctx.setLineDash(dashed ? [5, 4] : []);
  ctx.beginPath();
  xs.forEach((x, i) => (i ? ctx.lineTo(px(x), py(ys[i])) : ctx.moveTo(px(x), py(ys[i]))));
  ctx.stroke();
  ctx.setLineDash([]);
}

function drawErrorChart() {
  const canvas = document.getElementById("errorChart");
  const { ctx, w, h } = setupCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const { meta } = current;
  const dt = meta.scene.dt;
  const duration = (meta.methods[0].mean_compression.length - 1) * dt;
  const yMin = 1e-4, yMax = 1e-1;
  const { px, py } = logAxes(ctx, w, h, duration, yMin, yMax, "time (s)", (e) => `${(100 * 10 ** e).toPrecision(1)}%`);
  for (const method of meta.methods) {
    const ys = method.mean_compression.map((v) => Math.max(v, yMin));
    polyline(ctx, ys.map((_, i) => i * dt), ys, px, py, methodColor(method.id), method.id.endsWith("100"));
  }
  const t = frame * meta.record_every * dt;
  ctx.strokeStyle = "#d8dee6";
  ctx.beginPath(); ctx.moveTo(px(t), 8); ctx.lineTo(px(t), h - 26); ctx.stroke();
  document.getElementById("errorLegend").innerHTML = meta.methods
    .map((m) => `<span><i style="background:${methodColor(m.id)}"></i>${m.label}</span>`).join("");
}

function drawConvergenceChart() {
  const canvas = document.getElementById("convChart");
  const { ctx, w, h } = setupCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const bench = current.meta.convergence;
  if (!bench.length) { ctx.fillStyle = "#8b96a5"; ctx.fillText("No convergence benchmark for this scene.", 20, 30); return; }
  const entry = bench[convIndex];
  const useTime = convAxis === "ms";
  const curves = Object.entries(entry.curves);
  const xMax = useTime
    ? Math.max(...curves.map(([name, c]) => (name === "lbfgs" ? c.ms[c.ms.length - 1] : c.ms[c.ms.length - 1])))
    : entry.curves.learned.gap.length - 1;
  const { px, py } = logAxes(ctx, w, h, xMax, 1e-8, 1, useTime ? "wall time (ms)" : "iteration", (e) => `1e${e}`);
  for (const [name, c] of curves) {
    const xs = useTime ? c.ms : c.gap.map((_, i) => i);
    polyline(ctx, xs, c.gap, px, py, COLORS[name], false);
  }
  document.getElementById("convLegend").innerHTML = curves
    .map(([name]) => `<span><i style="background:${COLORS[name]}"></i>${CONVERGENCE_NAMES[name]}</span>`).join("")
    + `<span><button id="axisToggle">x: ${useTime ? "wall time" : "iterations"}</button></span>`;
  document.getElementById("axisToggle").onclick = () => { convAxis = useTime ? "iterations" : "ms"; drawConvergenceChart(); };
}

function convergenceTabs() {
  const tabs = document.getElementById("convTabs");
  const titles = ["just released", "hitting the wall", "settled pool"];
  tabs.innerHTML = "";
  current.meta.convergence.forEach((entry, i) => {
    const button = document.createElement("button");
    button.textContent = `t = ${entry.time.toFixed(2)} s (${titles[i] ?? ""})`;
    button.className = i === convIndex ? "active" : "";
    button.onclick = () => { convIndex = i; convergenceTabs(); drawConvergenceChart(); };
    tabs.appendChild(button);
  });
}

function drawCharts() {
  if (!current) return;
  drawErrorChart();
  convergenceTabs();
  drawConvergenceChart();
}

// ---------------------------------------------------------------- wiring

document.getElementById("play").onclick = () => {
  playing = !playing;
  document.getElementById("play").textContent = playing ? "Pause" : "Play";
};
document.getElementById("scrub").oninput = (event) => {
  frame = parseInt(event.target.value, 10);
  updateFrame();
  drawErrorChart();
};

async function show(name) {
  if (current) current.panels.forEach((p) => p.label.remove());
  current = await loadScene(name);
  frame = 0;
  convIndex = 0;
  document.getElementById("scrub").max = current.meta.frames - 1;
  cells = layout();
  updateFrame();
  drawCharts();
}

async function main() {
  const response = await fetch("data/index.json").catch(() => null);
  const available = response && response.ok ? await response.json() : [];
  if (!available.length) {
    document.getElementById("error").textContent = "No data yet: run sim/bench.py to export rollouts into viewer/data/.";
    return;
  }
  const select = document.getElementById("sceneSelect");
  select.innerHTML = available.map((n) => `<option value="${n}">${n === "big" ? "Large tank (unseen size)" : "Dam break"}</option>`).join("");
  select.onchange = () => show(select.value);
  await show(available[0]);
  requestAnimationFrame(render);
}

main().catch((error) => { document.getElementById("error").textContent = error.message; });
