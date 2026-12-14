// Public 2D water-tank demo: the learned fluid step (FluidEngine, shaders/fluid*.wgsl + extras.wgsl) at 60 Hz on
// WebGPU, drawn as water straight from the GPU particle buffer. No CPU readback per frame: the step time comes from
// GPU timestamps and the spray fraction is read back asynchronously every few steps.
// The default "model" is the classical PBF reference (PBFEngine, shaders/pbf.wgsl): working water to compare against.
// URL parameters (all optional): model, k, j, n (particles), scene, limit=1, damp=1, f16=1 (fluid_f16.wgsl), sg=0;
// for PBF: sub (substeps), it (constraint iterations), vort (vorticity confinement eps).
import { FluidEngine, PBFEngine, PBF_EX_NB, PBF_NB_FIELDS, loadPBFSource, loadShaderSources, loadWeights } from "./fluid.js";

const HZ = 60;
const BUDGET_MS = 4.0;
const DAMP = 0.99;
const MODELS = {   // the classical reference, then the top 3 of the 10 s energy bench (no limiter) with their K / J
  pbf: { classical: true, label: "Classical PBF (reference)" },
  "e5-b3-long": { K: 5, J: 1, label: "e5-b3-long" },
  "e5-b35-long-j1": { K: 5, J: 1, label: "e5-b35-long-j1" },
  "e5-b3-long-3lvl": { K: 3, J: 1, label: "e5-b3-long-3lvl (3 levels)" },
};
// tank 1.6 m wide; blocks (x0, y0, w, h, vx, vy) as sim/energy_bench.py (dam break, pool, drop) and sim/train.py (double)
// wave tank and U-tube as sim/scenarios.py (solid boxes [cx, cy, half_w, half_h, angle, sway_dx, period, phase]);
// the WGSL learned engine has no obstacles yet, so those two run on the classical solver only
const SCENES = {
  dam: { label: "dam break", jitter: 0.05, blocks: [[0, 0, 0.4, 0.8, 0, 0]] },
  pool: { label: "still pool", jitter: 0.01, blocks: [[0, 0, 1.6, 0.25, 0, 0]] },
  drop: { label: "drop", jitter: 0.01, blocks: [[0, 0, 1.6, 0.15, 0, 0], [0.55, 0.45, 0.5, 0.2, 0, -1]] },
  double: { label: "double dam break", jitter: 0.05, blocks: [[0, 0, 0.3, 0.6, 0, 0], [1.3, 0, 0.3, 0.6, 0, 0]] },
  wave: { label: "wave tank", jitter: 0.05, tank: 1.8, classical: true, blocks: [[0.17, 0, 1.63, 0.24, 0, 0]],
    obstacles: [[0.08, 0.31, 0.03, 0.31, 0, 0.10, 1.2, 0], [1.5, 0, 0.62, 0.2, Math.atan2(0.4, 0.8)]] },
  utube: { label: "U-tube", jitter: 0.05, tank: 0.9, classical: true,
    blocks: [[0, 0, 0.3, 0.6, 0, 0], [0.3, 0, 0.3, 0.13, 0, 0], [0.6, 0, 0.3, 0.15, 0, 0]],
    obstacles: [[0.45, 0.615, 0.15, 0.485]] },
};
const COUNTS = [1800, 5000, 10000];
const TANK_TOP = 0.9;                       // drawn glass height (m)
const ASPECT = 1.74 / 1.04;                 // canvas aspect (demo.html)
let VIEW = [-0.07, -0.07, 1.67, 0.97];      // sim-space window (x0, y0, x1, y1), metres: viewFor(tank width)
const POKE_RADIUS = 0.09;

const params = new URLSearchParams(location.search);
const $ = (id) => document.getElementById(id);

// fluid scene with ~`count` particles: spacing from the fluid area; stiffness ratios of the 200 Hz dam break,
// rescaled to the step (fluid.js sceneFor)
function sceneOf(name, count) {
  const def = SCENES[name];
  const area = def.blocks.reduce((a, b) => a + b[2] * b[3], 0);
  const factor = (HZ / 200) ** 2;
  return { tank_width: def.tank ?? 1.6, blocks: def.blocks, spacing: Math.sqrt(area / count), dt: 1 / HZ,
    stiffness_ratio: 3.0e3 * factor, wall_ratio: 1.0e3 * factor, viscosity: 0.0, jitter: def.jitter,
    obstacles: def.obstacles ?? [] };
}

// the tank plus a 7 cm margin, centred, at the canvas aspect
function viewFor(tw) {
  const w = Math.max(tw + 0.14, (TANK_TOP + 0.14) * ASPECT), x0 = tw / 2 - w / 2;
  return [x0, -0.07, x0 + w, -0.07 + w / ASPECT];
}

// ------------------------------------------------------------------------------------------------- device

async function createDevice() {
  if (!navigator.gpu) throw Object.assign(new Error("no navigator.gpu"), { noWebGPU: true });
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw Object.assign(new Error("no WebGPU adapter"), { noWebGPU: true });
  const f = adapter.features;
  const sg32 = f.has("subgroups") && adapter.info?.subgroupMinSize === 32 && adapter.info?.subgroupMaxSize === 32;
  const useSG = sg32 && params.get("sg") !== "0";
  const want = ["timestamp-query"];
  if (params.get("f16") === "1") want.push("shader-f16");   // opt-in: the f16 module compiles ~10x slower
  const requiredFeatures = want.filter((x) => f.has(x));
  if (useSG) requiredFeatures.push("subgroups");
  const L = adapter.limits;
  if (L.maxComputeWorkgroupStorageSize < 32768 || L.maxStorageBuffersPerShaderStage < 8) {
    throw Object.assign(new Error("this GPU's WebGPU limits are too small (needs 32 KB workgroup memory, 8 storage buffers)"), { noWebGPU: true });
  }
  const device = await adapter.requestDevice({
    requiredFeatures,
    requiredLimits: {
      maxComputeWorkgroupStorageSize: 32768, maxStorageBuffersPerShaderStage: 8,
      maxStorageBufferBindingSize: L.maxStorageBufferBindingSize, maxBufferSize: L.maxBufferSize,
    },
  });
  const info = adapter.info ?? {};
  return { device, useSG, timestamps: device.features.has("timestamp-query"),
    gpu: [info.vendor, info.architecture, info.description].filter(Boolean).join(" ") || "unknown GPU" };
}

// ------------------------------------------------------------------------------------------------- render
// Pass 1 splats every particle (radius SPLAT spacings, kernel (1 - r^2)^2) additively into a float texture:
// r = density, g = density-weighted speed. Pass 2 thresholds the density into a water body, tints it by the water
// above each pixel (depth), adds a surface rim and foam on fast water, and draws the glass tank.

const SPLAT = 1.8;       // splat radius in particle spacings
const THRESHOLD = 0.7;   // water surface iso-level (an isolated particle peaks at 1, the bulk at ~3.4)

const SPLAT_WGSL = `
struct SU { view: vec4f, radius: f32, n: u32, pad: vec2f }
@group(0) @binding(0) var<uniform> su: SU;
@group(0) @binding(1) var<storage, read> P: array<vec2f>;
struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) speed: f32 }
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  var corners = array<vec2f, 6>(vec2f(-1, -1), vec2f(1, -1), vec2f(-1, 1), vec2f(-1, 1), vec2f(1, -1), vec2f(1, 1));
  let c = corners[vi];
  let p = P[ii] + c * su.radius;
  let q = (p - su.view.xy) / (su.view.zw - su.view.xy);
  var o: VO;
  o.pos = vec4f(q * 2.0 - 1.0, 0.0, 1.0);
  o.uv = c;
  o.speed = length(P[su.n + ii]);
  return o;
}
@fragment fn fs(i: VO) -> @location(0) vec4f {
  let r2 = dot(i.uv, i.uv);
  if (r2 >= 1.0) { discard; }
  let w = (1.0 - r2) * (1.0 - r2);
  return vec4f(w, w * i.speed, 0.0, 0.0);
}`;

const COMPOSITE_WGSL = `
struct CU { view: vec4f, px: vec4f, ptr: vec4f, tank: vec4f, info: vec4f, ob: array<vec4f, 8> }
@group(0) @binding(0) var<uniform> cu: CU;
@group(0) @binding(1) var dens: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
@vertex fn vs(@builtin(vertex_index) vi: u32) -> VO {
  let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
  var o: VO;
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2f(p.x, 1.0 - p.y);
  return o;
}
fn band(d: f32, w: f32) -> f32 { return 1.0 - smoothstep(0.0, w, abs(d)); }
fn obstacle_sdf(o: u32, p: vec2f, t: f32) -> f32 {   // shaders/pbf.wgsl obstacle()
  let a = cu.ob[2u * o];
  let b = cu.ob[2u * o + 1u];
  var c = a.xy;
  if (b.z > 0.0) { c.x += b.y * sin(6.283185307 * t / b.z + b.w); }
  let r = p - c;
  let l = vec2f(cos(b.x) * r.x + sin(b.x) * r.y, -sin(b.x) * r.x + cos(b.x) * r.y);
  let q = abs(l) - a.zw;
  return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0);
}
@fragment fn fs(i: VO) -> @location(0) vec4f {
  let thr = cu.px.z;
  let tw = cu.tank.x;
  let top = cu.tank.y;
  let wall = cu.tank.z;
  let ppm = cu.px.x / (cu.view.z - cu.view.x);        // pixels per metre
  let aa = 1.2 / ppm;
  let p = vec2f(mix(cu.view.x, cu.view.z, i.uv.x), mix(cu.view.w, cu.view.y, i.uv.y));
  // backdrop: dark room, slightly lit back pane inside the tank
  var col = mix(vec3f(0.035, 0.045, 0.06), vec3f(0.075, 0.09, 0.115), i.uv.y);
  let inside = step(0.0, p.x) * step(p.x, tw) * step(0.0, p.y) * step(p.y, top);
  col = mix(col, vec3f(0.10, 0.125, 0.16) + 0.04 * (1.0 - i.uv.y), inside);
  // water
  let s = textureSampleLevel(dens, samp, i.uv, 0.0);
  let d = s.r;
  let mask = smoothstep(thr * 0.8, thr * 1.2, d) * smoothstep(-aa, 0.0, p.x) * smoothstep(-aa, 0.0, tw - p.x) * smoothstep(-aa, 0.0, p.y);
  var above = 0.0;   // water in the 12 cm above the pixel (lighter just under the surface) ...
  for (var k = 1; k <= 10; k++) {
    let dy = f32(k) * 0.012 / (cu.view.w - cu.view.y);
    let dx = 0.008 / (cu.view.z - cu.view.x);   // two columns: softer streaks under surface ripples
    above += smoothstep(0.2 * thr, 1.6 * thr, textureSampleLevel(dens, samp, i.uv - vec2f(dx, dy), 0.0).r);
    above += smoothstep(0.2 * thr, 1.6 * thr, textureSampleLevel(dens, samp, i.uv - vec2f(-dx, dy), 0.0).r);
  }
  let depth = 0.3 * above / 10.0 + 0.4 * (1.0 - clamp(p.y / 0.8, 0.0, 1.0));   // ... and darker towards the floor
  var water = mix(vec3f(0.33, 0.74, 0.95), vec3f(0.04, 0.23, 0.52), smoothstep(0.0, 1.0, depth));
  water += vec3f(0.02, 0.04, 0.06) * (1.0 - i.uv.y);
  let rim = 1.0 - smoothstep(thr, thr * 2.4, d);
  water = mix(water, vec3f(0.78, 0.93, 1.0), 0.55 * rim * mask);
  let speed = s.g / max(d, 1e-4);
  water = mix(water, vec3f(0.92, 0.97, 1.0), 0.45 * smoothstep(1.6, 4.0, speed) * mask);
  col = mix(col, water, mask * 0.94);
  // glass tank: walls of thickness 'wall' outside [0, tw] x [0, top], open at the top
  let gx = max(max(-p.x, p.x - tw), 0.0);
  let inWall = (p.x < 0.0 && p.x > -wall && p.y > -wall && p.y < top) || (p.x > tw && p.x < tw + wall && p.y > -wall && p.y < top)
    || (p.y < 0.0 && p.y > -wall && p.x > -wall && p.x < tw + wall);
  if (inWall) { col = mix(col, vec3f(0.55, 0.70, 0.78), 0.22); }
  // solid obstacles (paddle, beach, divider), clipped to the tank
  for (var o = 0u; o < u32(cu.info.x); o++) {
    let sd = obstacle_sdf(o, p, cu.tank.w);
    let clip = step(-wall, p.x) * step(p.x, tw + wall) * step(-wall, p.y) * step(p.y, top);
    let fillv = (1.0 - smoothstep(-aa, aa, sd)) * clip;
    col = mix(col, vec3f(0.30, 0.33, 0.36) + 0.05 * (1.0 - i.uv.y), fillv);
    col = mix(col, vec3f(0.80, 0.90, 0.96), 0.5 * band(sd, 1.2 * aa) * clip);
  }
  let edges = max(max(band(p.x, aa) * step(-wall, p.y) * step(p.y, top), band(p.x - tw, aa) * step(-wall, p.y) * step(p.y, top)),
    band(p.y, aa) * step(0.0, p.x) * step(p.x, tw));
  let outer = max(max(band(p.x + wall, aa) * step(-wall, p.y) * step(p.y, top), band(p.x - tw - wall, aa) * step(-wall, p.y) * step(p.y, top)),
    band(p.y + wall, aa) * step(-wall, p.x) * step(p.x, tw + wall));
  let caps = band(p.y - top, aa) * (step(-wall, p.x) * step(p.x, 0.0) + step(tw, p.x) * step(p.x, tw + wall));
  col = mix(col, vec3f(0.80, 0.90, 0.96), 0.55 * max(edges, caps) + 0.8 * outer);
  // pointer ring
  if (cu.ptr.w > 0.0) {
    let r = length(p - cu.ptr.xy);
    col = mix(col, vec3f(1.0, 0.85, 0.45), 0.7 * band(r - cu.ptr.z, 1.5 * aa) * cu.ptr.w);
  }
  return vec4f(col, 1.0);
}`;

class WaterRenderer {
  constructor(device, canvas) {
    this.device = device;
    this.canvas = canvas;
    this.ctx = canvas.getContext("webgpu");
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx.configure({ device, format: this.format, alphaMode: "opaque" });
    const splat = device.createShaderModule({ code: SPLAT_WGSL });
    this.splatPipe = device.createRenderPipeline({
      layout: "auto", vertex: { module: splat, entryPoint: "vs" },
      fragment: { module: splat, entryPoint: "fs", targets: [{ format: "rgba16float",
        blend: { color: { srcFactor: "one", dstFactor: "one", operation: "add" }, alpha: { srcFactor: "one", dstFactor: "one", operation: "add" } } }] },
      primitive: { topology: "triangle-list" },
    });
    const comp = device.createShaderModule({ code: COMPOSITE_WGSL });
    this.compPipe = device.createRenderPipeline({
      layout: "auto", vertex: { module: comp, entryPoint: "vs" },
      fragment: { module: comp, entryPoint: "fs", targets: [{ format: this.format }] }, primitive: { topology: "triangle-list" },
    });
    this.sampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
    this.splatU = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.compU = device.createBuffer({ size: 208, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.time = 0;
    this.pointer = [0, 0, POKE_RADIUS, 0];
  }

  attach(engine) {
    this.engine = engine;
    const b = new ArrayBuffer(32), f = new Float32Array(b), u = new Uint32Array(b);
    f.set(VIEW, 0);
    f[4] = SPLAT * engine.scene.spacing;
    u[5] = engine.n;
    this.device.queue.writeBuffer(this.splatU, 0, b);
    this.splatBind = this.device.createBindGroup({ layout: this.splatPipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: this.splatU } },
      { binding: 1, resource: { buffer: engine.bufs.PS, offset: 0, size: 16 * engine.n } }] });
  }

  _resize() {
    const c = this.canvas;
    const w = Math.max(1, Math.round(c.clientWidth * devicePixelRatio)), h = Math.max(1, Math.round(c.clientHeight * devicePixelRatio));
    if (c.width !== w || c.height !== h || !this.tex) {
      c.width = w; c.height = h;
      this.tex?.destroy();
      this.tex = this.device.createTexture({ size: [w, h], format: "rgba16float",
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
      this.texView = this.tex.createView();
      this.compBind = this.device.createBindGroup({ layout: this.compPipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.compU } }, { binding: 1, resource: this.texView },
        { binding: 2, resource: this.sampler }] });
    }
  }

  encode(enc) {
    this._resize();
    const f = new Float32Array(52);
    const obs = this.engine?.scene.obstacles ?? [];
    f.set(VIEW, 0);
    f.set([this.canvas.width, this.canvas.height, THRESHOLD, 0], 4);
    f.set(this.pointer, 8);
    f.set([this.engine?.scene.tank_width ?? 1.6, TANK_TOP, 0.022, this.time], 12);
    f[16] = Math.min(obs.length, 4);
    obs.slice(0, 4).forEach((o, i) => f.set([...o, 0, 0, 0, 0, 0].slice(0, 8), 20 + 8 * i));
    this.device.queue.writeBuffer(this.compU, 0, f);
    let pass = enc.beginRenderPass({ colorAttachments: [{ view: this.texView, clearValue: { r: 0, g: 0, b: 0, a: 0 },
      loadOp: "clear", storeOp: "store" }] });
    if (this.engine) {
      pass.setPipeline(this.splatPipe);
      pass.setBindGroup(0, this.splatBind);
      pass.draw(6, this.engine.n);
    }
    pass.end();
    pass = enc.beginRenderPass({ colorAttachments: [{ view: this.ctx.getCurrentTexture().createView(),
      clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: "clear", storeOp: "store" }] });
    pass.setPipeline(this.compPipe);
    pass.setBindGroup(0, this.compBind);
    pass.draw(3);
    pass.end();
  }
}

// ------------------------------------------------------------------------------------------------- GPU timing

class StepTimer {   // timestamp pair per step pass, a ring of readback buffers (no stall)
  constructor(device, slots = 4) {
    this.qs = device.createQuerySet({ type: "timestamp", count: 2 * slots });
    this.resolve = device.createBuffer({ size: 256 * slots, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    this.slots = Array.from({ length: slots }, () => ({ buf: device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), busy: false }));
    this.i = 0;
  }
  writes() {
    if (this.slots[this.i].busy) return undefined;
    return { querySet: this.qs, beginningOfPassWriteIndex: 2 * this.i, endOfPassWriteIndex: 2 * this.i + 1 };
  }
  finish(enc) {
    const s = this.slots[this.i], i = this.i;
    enc.resolveQuerySet(this.qs, 2 * i, 2, this.resolve, 256 * i);   // destination offsets must be 256-aligned
    enc.copyBufferToBuffer(this.resolve, 256 * i, s.buf, 0, 16);
    s.busy = true;
    this.i = (this.i + 1) % this.slots.length;
    return s;
  }
  async collect(s) {
    await s.buf.mapAsync(GPUMapMode.READ);
    const t = new BigUint64Array(s.buf.getMappedRange().slice(0));
    s.buf.unmap();
    s.busy = false;
    return Number(t[1] - t[0]) * 1e-6;
  }
}

function median(a) { const b = [...a].sort((x, y) => x - y); return b.length ? b[b.length >> 1] : NaN; }

// ------------------------------------------------------------------------------------------------- UI helpers

function segmented(id, options, value, onChange) {
  const root = $(id);
  root.replaceChildren();
  for (const [v, label] of options) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = label;
    b.dataset.value = String(v);
    b.setAttribute("aria-pressed", String(String(v) === String(value)));
    b.onclick = () => { set(v); onChange(v); };
    root.append(b);
  }
  const set = (v) => { for (const b of root.children) b.setAttribute("aria-pressed", String(b.dataset.value === String(v))); };
  return set;
}

function fail(title, detail) {
  $("fallback").hidden = false;
  $("fallback-title").textContent = title;
  $("fallback-detail").textContent = detail;
  $("status").textContent = "";
}

// ------------------------------------------------------------------------------------------------- demo

async function main() {
  let gpu;
  try {
    gpu = await createDevice();
  } catch (e) {
    if (e.noWebGPU) {
      fail("WebGPU is not available here",
        "This demo runs a neural network and a particle solver on your GPU through WebGPU. Try a recent desktop Chrome or Edge, " +
        "Safari 26 or later, or Firefox with WebGPU enabled. (" + e.message + ")");
    } else {
      fail("Could not start the GPU", String(e.message ?? e));
    }
    return;
  }
  const { device } = gpu;
  device.lost.then((e) => fail("The GPU device was lost", (e.message || e.reason || "") + " Reload the page to restart."));
  device.addEventListener?.("uncapturederror", (ev) => console.error("WebGPU error:", ev.error?.message));

  const st = {
    model: MODELS[params.get("model")] ? params.get("model") : "pbf",
    scene: SCENES[params.get("scene")] ? params.get("scene") : "dam",
    count: COUNTS.includes(+params.get("n")) ? +params.get("n") : 1800,
    K: 5, J: 1,
    limit: params.get("limit") === "1", damp: params.get("damp") === "1",
    paused: false,
    sub: [2, 3, 4].includes(+params.get("sub")) ? +params.get("sub") : 4,
    it: [2, 3, 4, 6, 8].includes(+params.get("it")) ? +params.get("it") : 6,
    vort: params.has("vort") ? Math.max(+params.get("vort") || 0, 0) : 0,
  };
  const classical = () => !!MODELS[st.model].classical;
  if (SCENES[st.scene].classical && !classical()) st.scene = "dam";
  st.K = MODELS[st.model].K ?? 5; st.J = MODELS[st.model].J ?? 1;
  if (params.has("k")) st.K = Math.min(Math.max(+params.get("k") || st.K, 1), 10);
  if (params.has("j")) st.J = Math.min(Math.max(+params.get("j") || 0, 0), 2);

  $("status").textContent = "loading shaders...";
  const [src, pbfSrc] = await Promise.all([loadShaderSources("shaders/"), loadPBFSource("shaders/")]);
  const renderer = new WaterRenderer(device, $("tank"));
  const timer = gpu.timestamps ? new StepTimer(device) : null;
  const nets = {};
  let engine = null, building = null, samples = [], steps = 0, spray = NaN, energy = NaN, meanY = NaN, vmax = NaN, statsBusy = false;
  let nb = null;   // PBF neighbour counters (fluid.js PBF_NB_FIELDS)
  const statsBuf = device.createBuffer({ size: 4 * (PBF_EX_NB + 8), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

  const pbfOpts = () => ({ substeps: st.sub, iterations: st.it, vorticity: st.vort });
  async function rebuild() {
    const want = `${st.model}|${st.scene}|${st.count}`;
    building = want;
    $("status").textContent = `loading ${st.model}...`;
    if (!classical()) nets[st.model] ??= await loadWeights(`weights/${st.model}`);
    if (building !== want) return;
    $("status").textContent = "compiling...";
    const scene = sceneOf(st.scene, st.count);
    const t0 = performance.now();
    const e = classical() ? new PBFEngine(device, pbfSrc, scene, pbfOpts())
      : new FluidEngine(device, nets[st.model], src, scene, { useSG: gpu.useSG, useF16: params.get("f16") === "1" ? null : false });
    await e.compile();
    if (building !== want) { e.destroy(); return; }
    engine?.destroy();
    engine = e;
    window.__engine = engine;   // console / measurement access (engine.state() reads positions and velocities)
    if (!classical()) engine.setControls({ limit: st.limit, damp: st.damp ? DAMP : 1 });
    VIEW = viewFor(scene.tank_width);
    document.querySelector(".stats").classList.toggle("right", st.scene === "wave");   // keep the paddle in view
    renderer.time = 0;
    renderer.attach(engine);
    samples = []; steps = 0; spray = NaN; energy = NaN; meanY = NaN; vmax = NaN; nb = null;
    building = null;
    $("status").textContent = "";
    console.info(`engine ready: ${engine.n} particles, ${(performance.now() - t0).toFixed(0)} ms to build, f16 ${engine.useF16}, subgroups ${gpu.useSG}`);
  }

  // controls
  const setK = segmented("k", [2, 3, 4, 5, 6, 8].map((k) => [k, String(k)]), st.K, (v) => { st.K = +v; samples = []; });
  const setJ = segmented("j", [[0, "0"], [1, "1"], [2, "2"]], st.J, (v) => { st.J = +v; samples = []; });
  segmented("np", COUNTS.map((c) => [c, c.toLocaleString("en-US")]), st.count, (v) => { st.count = +v; rebuild(); });
  const setScene = segmented("scene", Object.entries(SCENES).map(([k, s]) => [k, s.label]), st.scene, (v) => { st.scene = v; rebuild(); });
  segmented("sub", [2, 3, 4].map((v) => [v, String(v)]), st.sub, (v) => { st.sub = +v; engine?.setSolver?.(pbfOpts()); samples = []; });
  segmented("it", [2, 3, 4, 6, 8].map((v) => [v, String(v)]), st.it, (v) => { st.it = +v; engine?.setSolver?.(pbfOpts()); samples = []; });
  // classical-only scenes are disabled for the learned models; learned-only controls hide for the classical solver
  const modeUI = () => {
    for (const el of document.querySelectorAll(".learned-only")) el.hidden = classical();
    for (const el of document.querySelectorAll(".classical-only")) el.hidden = !classical();
    for (const b of $("scene").children) {
      b.disabled = !classical() && !!SCENES[b.dataset.value].classical;
      b.title = b.disabled ? "classical solver only: the WebGPU learned engine has no solid obstacles yet" : "";
    }
  };
  const modelSel = $("model");
  for (const [k, m] of Object.entries(MODELS)) modelSel.add(new Option(m.label, k, false, k === st.model));
  modelSel.onchange = () => {
    st.model = modelSel.value;
    st.K = MODELS[st.model].K ?? st.K; st.J = MODELS[st.model].J ?? st.J;
    setK(st.K); setJ(st.J);
    if (SCENES[st.scene].classical && !classical()) { st.scene = "dam"; setScene(st.scene); }
    modeUI();
    rebuild();
  };
  modeUI();
  const controls = () => { if (!classical()) engine?.setControls({ limit: st.limit, damp: st.damp ? DAMP : 1 }); };
  $("limit").checked = st.limit; $("damp").checked = st.damp;
  $("limit").onchange = () => { st.limit = $("limit").checked; controls(); };
  $("damp").onchange = () => { st.damp = $("damp").checked; controls(); };
  const pause = (p) => { st.paused = p; $("pause").textContent = p ? "Resume" : "Pause"; $("pause").setAttribute("aria-pressed", String(p)); };
  $("pause").onclick = () => pause(!st.paused);
  $("reset").onclick = () => rebuild();
  addEventListener("keydown", (e) => {
    if (e.target instanceof HTMLSelectElement || e.target instanceof HTMLInputElement) return;
    if (e.code === "Space") { e.preventDefault(); pause(!st.paused); }
    if (e.key === "r" || e.key === "R") rebuild();
  });

  // pointer: press = outward splash, drag = pull the water along with the cursor
  const canvas = $("tank");
  const ptr = { down: false, x: 0, y: 0, vx: 0, vy: 0, t: 0, burst: false, inside: false };
  const toSim = (e) => {
    const r = canvas.getBoundingClientRect();
    return [VIEW[0] + (e.clientX - r.left) / r.width * (VIEW[2] - VIEW[0]), VIEW[3] - (e.clientY - r.top) / r.height * (VIEW[3] - VIEW[1])];
  };
  canvas.addEventListener("pointerdown", (e) => {
    try { canvas.setPointerCapture(e.pointerId); } catch { /* synthetic or already released pointer */ }
    [ptr.x, ptr.y] = toSim(e);
    Object.assign(ptr, { down: true, vx: 0, vy: 0, t: performance.now(), burst: true });
  });
  canvas.addEventListener("pointermove", (e) => {
    const [x, y] = toSim(e), t = performance.now();
    ptr.inside = true;
    if (ptr.down) {
      const dt = Math.max((t - ptr.t) / 1000, 1 / 240);
      ptr.vx = 0.6 * ptr.vx + 0.4 * (x - ptr.x) / dt;
      ptr.vy = 0.6 * ptr.vy + 0.4 * (y - ptr.y) / dt;
    }
    Object.assign(ptr, { x, y, t });
  });
  const up = () => { ptr.down = false; ptr.vx = ptr.vy = 0; };
  canvas.addEventListener("pointerup", up);
  canvas.addEventListener("pointercancel", up);
  canvas.addEventListener("pointerleave", () => { ptr.inside = false; });

  await rebuild();

  let lastStep = 0, frames = 0, fpsT = performance.now(), fps = 0;
  function frame(now) {
    requestAnimationFrame(frame);
    frames++;
    if (now - fpsT > 500) { fps = frames * 1000 / (now - fpsT); frames = 0; fpsT = now; }
    renderer.pointer = [ptr.x, ptr.y, POKE_RADIUS, ptr.down ? 1 : ptr.inside ? 0.35 : 0];
    const enc = device.createCommandEncoder();
    let pending = null;
    if (engine && !building && !st.paused && now - lastStep >= 1000 / HZ - 2) {
      lastStep = now;
      // decay the drag velocity when the pointer stops moving
      if (now - ptr.t > 60) { ptr.vx *= 0.5; ptr.vy *= 0.5; }
      let plan = [];
      const cls = engine instanceof PBFEngine;
      if (ptr.down || ptr.burst) {   // a click shorter than a frame still splashes
        const sp = Math.hypot(ptr.vx, ptr.vy), cap = Math.min(1, 4 / Math.max(sp, 1e-6));
        engine.setPoke(ptr.x, ptr.y, POKE_RADIUS, ptr.vx * cap, ptr.vy * cap, sp > 0.05 ? 0.4 : 0, ptr.burst ? 2.5 : 0);
        ptr.burst = false;
        plan = plan.concat(engine.planPoke());
      }
      if (cls) {
        plan = plan.concat(engine.planFrame());
      } else {
        if (st.limit) plan = plan.concat(engine.planEnergyStart());
        plan = plan.concat(engine.planStep(st.K, st.J), engine.planEnergyEnd(st.limit || st.damp));
      }
      const tw = timer?.writes();
      engine.encode(enc, plan, tw);
      if (tw) pending = timer.finish(enc);
      steps++;
      renderer.time = steps / HZ;
      if (steps % 10 === 0 && !statsBusy) {
        enc.copyBufferToBuffer(engine.bufs.F, 4 * engine.fo.ex, statsBuf, 0, cls ? 4 * (PBF_EX_NB + 8) : 32);
        statsBusy = true;
        const eng = engine;
        queueMicrotask(() => statsBuf.mapAsync(GPUMapMode.READ).then(() => {
          const v = new Float32Array(statsBuf.getMappedRange().slice(0));
          statsBuf.unmap();
          statsBusy = false;
          if (eng === engine) {
            spray = v[4]; energy = v[2] + 9.81 * v[3]; meanY = v[3]; vmax = eng instanceof PBFEngine ? v[5] : NaN;
            nb = eng instanceof PBFEngine ? Object.fromEntries(PBF_NB_FIELDS.map((k, i) => [k, v[PBF_EX_NB + i]])) : null;
          }
        }).catch(() => { statsBusy = false; }));
      }
    }
    renderer.encode(enc);
    const cpuT0 = performance.now();
    device.queue.submit([enc.finish()]);
    if (pending) timer.collect(pending).then(push);
    else if (!timer && engine && steps && lastStep === now) device.queue.onSubmittedWorkDone().then(() => push(performance.now() - cpuT0));
    show();
  }
  function push(ms) { samples.push(ms); if (samples.length > 90) samples.shift(); }

  const fmt = (x, d = 2) => (Number.isFinite(x) ? x.toFixed(d) : "–");
  function show() {
    if (!engine) return;
    const med = median(samples), pct = 100 * med / BUDGET_MS;
    $("s-ms").textContent = fmt(med);
    $("s-pct").textContent = Number.isFinite(pct) ? `${pct.toFixed(0)}%` : "–";
    $("s-bar").style.width = `${Math.min(100, Number.isFinite(pct) ? pct : 0)}%`;
    $("s-bar").classList.toggle("over", pct > 100);
    $("s-src").textContent = timer ? "GPU timestamps" : "CPU timed (no timestamp-query)";
    const cls = engine instanceof PBFEngine;
    $("s-model").textContent = cls ? "classical PBF" : st.model;
    $("s-kj").textContent = cls ? `${st.sub} substeps × ${st.it}` : `K ${st.K} · J ${st.J}`;
    $("s-n").textContent = engine.n.toLocaleString("en-US");
    $("s-spray").textContent = Number.isFinite(spray) ? `${(100 * spray).toFixed(1)}%` : "–";
    $("s-fps").textContent = fps.toFixed(0);
    $("s-t").textContent = `${(steps / HZ).toFixed(1)} s`;
    $("s-stab").textContent = cls ? "none needed" : [st.limit && "limiter", st.damp && "damping"].filter(Boolean).join(" + ") || "off";
    $("s-nb").textContent = cls && nb ? `${nb.max} / ${engine.maxn} · over ${nb.overflow} · stale ${nb.stale}` : "–";
    window.__demo = { ms_median: med, ms_min: Math.min(...samples), pct_budget: pct, fps, particles: engine.n, model: st.model,
      K: st.K, J: st.J, limit: st.limit, damp: st.damp, spray, energy, steps, scene: st.scene, f16: engine.useF16, subgroups: gpu.useSG, gpu: gpu.gpu,
      substeps: st.sub, iterations: st.it, mean_y: meanY, vmax, neighbours: nb };
  }
  $("gpu").textContent = gpu.gpu;
  requestAnimationFrame(frame);
}

main().catch((e) => { console.error(e); fail("Something went wrong", String(e.stack ?? e)); });
