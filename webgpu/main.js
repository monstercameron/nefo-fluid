// Demo page: steps the learned fluid at 60 Hz on WebGPU and draws the particles straight from the GPU position
// buffer. URL modes: ?bench=1 (benchmark table), ?xcheck=1 (trajectory vs the native wgpu run in testdata/).
import { FluidEngine, initialState, loadShaderSources, loadWeights, sceneFor } from "./fluid.js";

const HZ = 60;
const BUDGET_MS = 4.0;
const params = new URLSearchParams(location.search);
const $ = (id) => document.getElementById(id);
const out = (s) => { $("out").textContent += s + "\n"; };

async function createDevice() {
  if (!navigator.gpu) throw new Error("WebGPU not available");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  const f = adapter.features;
  const sg32 = f.has("subgroups") && adapter.info?.subgroupMinSize === 32 && adapter.info?.subgroupMaxSize === 32;
  const useSG = sg32 && params.get("sg") !== "0";
  const requiredFeatures = ["timestamp-query", "shader-f16"].filter((x) => f.has(x));
  if (useSG) requiredFeatures.push("subgroups");
  const L = adapter.limits;
  const device = await adapter.requestDevice({
    requiredFeatures,
    requiredLimits: {
      maxComputeWorkgroupStorageSize: 32768, maxStorageBuffersPerShaderStage: 8,
      maxStorageBufferBindingSize: L.maxStorageBufferBindingSize, maxBufferSize: L.maxBufferSize,
    },
  });
  device.lost.then((e) => out("device lost: " + e.message));
  const features = {
    adapter: `${adapter.info?.vendor ?? "?"} ${adapter.info?.architecture ?? ""} ${adapter.info?.description ?? ""}`.trim(),
    subgroups: useSG, timestamps: device.features.has("timestamp-query"),
    shader_f16: device.features.has("shader-f16"), f16_storage: "pack2x16float",
  };
  return { device, features, useSG };
}

const RENDER_WGSL = `
struct R { n: u32, pad: u32, radius: vec2f, vmax: f32, pad2: f32, pad3: vec2f }
@group(0) @binding(0) var<uniform> r: R;
@group(0) @binding(1) var<storage, read> P: array<vec2f>;
struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) col: vec3f }
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  var corners = array<vec2f, 6>(vec2f(-1, -1), vec2f(1, -1), vec2f(-1, 1), vec2f(-1, 1), vec2f(1, -1), vec2f(1, 1));
  let c = corners[vi];
  let x = P[ii];
  let v = P[r.n + ii];
  let s = clamp(length(v) / r.vmax, 0.0, 1.0);
  var o: VO;
  o.pos = vec4f(x.x / 1.6 * 2.0 - 1.0 + c.x * r.radius.x, x.y / 0.9 * 2.0 - 1.0 + c.y * r.radius.y, 0.0, 1.0);
  o.uv = c;
  o.col = mix(vec3f(0.10, 0.35, 0.85), vec3f(0.85, 0.95, 1.0), s);
  return o;
}
@fragment fn fs(i: VO) -> @location(0) vec4f {
  if (dot(i.uv, i.uv) > 1.0) { discard; }
  return vec4f(i.col, 1.0);
}`;

class Renderer {
  constructor(device, canvas) {
    this.device = device;
    this.ctx = canvas.getContext("webgpu");
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx.configure({ device, format: this.format, alphaMode: "opaque" });
    const module = device.createShaderModule({ code: RENDER_WGSL });
    this.pipeline = device.createRenderPipeline({
      layout: "auto", vertex: { module, entryPoint: "vs" },
      fragment: { module, entryPoint: "fs", targets: [{ format: this.format }] }, primitive: { topology: "triangle-list" },
    });
    this.ubuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }
  attach(engine) {
    const buf = new ArrayBuffer(32), u = new Uint32Array(buf), f = new Float32Array(buf);
    u[0] = engine.n;
    const rad = 0.55 * engine.scene.spacing;
    f[2] = rad / 1.6 * 2; f[3] = rad / 0.9 * 2; f[4] = 3.0;
    this.device.queue.writeBuffer(this.ubuf, 0, buf);
    this.n = engine.n;
    this.bind = this.device.createBindGroup({ layout: this.pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: this.ubuf } },
      { binding: 1, resource: { buffer: engine.bufs.PS, offset: 0, size: 16 * engine.n } }] });
  }
  encode(enc) {
    const canvas = this.ctx.canvas;
    const w = Math.round(canvas.clientWidth * devicePixelRatio), h = Math.round(canvas.clientHeight * devicePixelRatio);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: this.ctx.getCurrentTexture().createView(),
      clearValue: { r: 0.02, g: 0.03, b: 0.05, a: 1 }, loadOp: "clear", storeOp: "store" }] });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bind);
    pass.draw(6, this.n);
    pass.end();
  }
}

class GpuTimer {   // timestamp pair per step, ring of readback buffers (no stall)
  constructor(device, slots = 4) {
    this.device = device;
    this.qs = device.createQuerySet({ type: "timestamp", count: 2 * slots });
    this.resolve = device.createBuffer({ size: 256 * slots, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    this.read = Array.from({ length: slots }, () => ({ buf: device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), busy: false }));
    this.slot = 0;
  }
  writes() {
    const s = this.read[this.slot];
    if (s.busy) return null;
    return { querySet: this.qs, beginningOfPassWriteIndex: 2 * this.slot, endOfPassWriteIndex: 2 * this.slot + 1 };
  }
  finish(enc) {
    const s = this.read[this.slot], i = this.slot;
    enc.resolveQuerySet(this.qs, 2 * i, 2, this.resolve, 256 * i);   // resolve offsets must be 256-aligned
    enc.copyBufferToBuffer(this.resolve, 256 * i, s.buf, 0, 16);
    s.busy = true;
    this.slot = (this.slot + 1) % this.read.length;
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

// ------------------------------------------------------------------------------------------------- demo
async function demo() {
  const { device, features, useSG } = await createDevice();
  $("feat").textContent = Object.entries(features).map(([k, v]) => `${k}: ${v}`).join("  |  ");
  const src = await loadShaderSources();
  const renderer = new Renderer(device, $("c"));
  const timer = features.timestamps ? new GpuTimer(device) : null;
  let engine = null, K = +$("k").value, paused = false, samples = [], steps = 0, building = false;
  const nets = {};

  async function rebuild() {
    building = true;
    const w = $("w").value;
    nets[w] ??= await loadWeights(`weights/${w}`);
    engine?.destroy();
    engine = null;
    const e = new FluidEngine(device, nets[w], src, sceneFor(+$("np").value, HZ), { useSG });
    await e.compile();
    engine = e;
    renderer.attach(engine);
    samples = []; steps = 0;
    building = false;
  }
  $("np").onchange = rebuild; $("w").onchange = rebuild; $("reset").onclick = rebuild;
  $("k").onchange = () => { K = +$("k").value; samples = []; };
  $("pause").onclick = () => { paused = !paused; $("pause").textContent = paused ? "resume" : "pause"; };
  await rebuild();

  let lastStep = 0, frames = 0, fpsT = performance.now(), fps = 0;
  async function frame(now) {
    requestAnimationFrame(frame);
    if (!engine || building) return;
    frames++;
    if (now - fpsT > 1000) { fps = frames * 1000 / (now - fpsT); frames = 0; fpsT = now; }
    const enc = device.createCommandEncoder();
    let pending = null, cpuT0 = 0;
    const stepNow = !paused && now - lastStep >= 1000 / HZ - 2;
    if (stepNow) {
      lastStep = now;
      const tw = timer?.writes() ?? undefined;
      engine.encodeStep(enc, K, tw);
      if (tw) pending = timer.finish(enc);
      steps++;
    }
    renderer.encode(enc);
    if (stepNow && !timer) cpuT0 = performance.now();
    device.queue.submit([enc.finish()]);
    if (pending) timer.collect(pending).then((ms) => push(ms));
    else if (stepNow && !timer) device.queue.onSubmittedWorkDone().then(() => push(performance.now() - cpuT0));
    show();
  }
  function push(ms) { samples.push(ms); if (samples.length > 120) samples.shift(); }
  function show() {
    const med = median(samples), min = Math.min(...samples);
    const pct = 100 * med / BUDGET_MS;
    $("stats").innerHTML = "";
    const txt = document.createElement("div");
    txt.textContent =
      `fluid step (${timer ? "GPU timestamps" : "CPU+onSubmittedWorkDone"}): ${med.toFixed(2)} ms median, ${min.toFixed(2)} min (last ${samples.length})\n` +
      `= ${pct.toFixed(0)}% of the ${BUDGET_MS} ms fluid budget\n` +
      `particles ${engine.n}   K ${K}   ${HZ} Hz step   weights ${$("w").value}\n` +
      `steps ${steps}   sim time ${(steps / HZ).toFixed(2)} s   display ${fps.toFixed(0)} fps`;
    const bar = document.createElement("div"); bar.id = "budget";
    const fill = document.createElement("div"); fill.style.width = `${Math.min(100, pct)}%`;
    if (pct > 100) fill.style.background = "#f85149";
    bar.appendChild(fill);
    $("stats").append(txt, bar);
    window.__fluidStats = { median_ms: med, min_ms: min, pct_budget: pct, particles: engine.n, K, steps, fps, features };
  }
  requestAnimationFrame(frame);
}

// ------------------------------------------------------------------------------------------------- bench
async function timeBurst(device, engine, K, steps, repeats, x, v) {
  const qs = device.createQuerySet({ type: "timestamp", count: 2 });
  const resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const rb = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const plan = [];
  for (let s = 0; s < steps; s++) plan.push(...engine.planStep(K));
  const times = [];
  for (let r = 0; r < repeats; r++) {
    engine.loadState(x, v);
    let enc = device.createCommandEncoder();
    engine.encode(enc, plan);                       // untimed burst: clocks up
    device.queue.submit([enc.finish()]);
    engine.loadState(x, v);
    enc = device.createCommandEncoder();
    engine.encode(enc, plan, { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 });
    enc.resolveQuerySet(qs, 0, 2, resolve, 0);
    enc.copyBufferToBuffer(resolve, 0, rb, 0, 16);
    device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const t = new BigUint64Array(rb.getMappedRange().slice(0));
    rb.unmap();
    times.push(Number(t[1] - t[0]) * 1e-6 / steps);
  }
  qs.destroy(); resolve.destroy(); rb.destroy();
  return { min: Math.min(...times), median: median(times), raw: times };
}

// per-stage ms of the first learned iteration (as bench.py): from the same state run the earlier stages untimed, then
// time one pass with the stage repeated `reps` times; min over repeats / reps. Chrome quantizes timestamps (~65.5 us
// steps), hence the repetition.
async function breakdown(device, engine, repeats, x, v, reps = 10) {
  const stages = [...engine.planBegin(), ...engine.planIteration(), ...engine.planFinish()];
  const res = {};
  for (let i = 0; i < stages.length; i++) {
    let best = Infinity;
    for (let r = 0; r < repeats; r++) {
      engine.loadState(x, v);
      if (i) { const enc = device.createCommandEncoder(); engine.encode(enc, stages.slice(0, i)); device.queue.submit([enc.finish()]); }
      best = Math.min(best, await timePass(device, engine, Array(reps).fill(stages[i])));
      // finish the iteration: only k_apply resets the coarse member counters a repeated encode inflates
      const enc = device.createCommandEncoder(); engine.encode(enc, stages.slice(i + 1)); device.queue.submit([enc.finish()]);
    }
    res[stages[i][0]] = +(best / reps).toFixed(4);
  }
  return res;
}

async function timePass(device, engine, stages) {
  const qs = device.createQuerySet({ type: "timestamp", count: 2 });
  const resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const rb = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  engine.encode(enc, stages, { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 });
  enc.resolveQuerySet(qs, 0, 2, resolve, 0);
  enc.copyBufferToBuffer(resolve, 0, rb, 0, 16);
  device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const t = new BigUint64Array(rb.getMappedRange().slice(0));
  rb.unmap();
  qs.destroy(); resolve.destroy(); rb.destroy();
  return Number(t[1] - t[0]) * 1e-6;
}

async function bench() {
  const { device, features, useSG } = await createDevice();
  if (!features.timestamps) { out("bench needs timestamp-query"); return; }
  const src = await loadShaderSources();
  const net = await loadWeights(`weights/${params.get("weights") ?? "v5-ms-20k"}`);
  const sizes = (params.get("sizes") ?? "1800,10000,50000,100000").split(",").map(Number);
  const ks = (params.get("ks") ?? "3,5,10").split(",").map(Number);
  const repeats = +(params.get("repeats") ?? 9);
  const steps = +(params.get("steps") ?? 10);
  const results = { features, hz: HZ, steps_per_burst: steps, repeats, rows: [] };
  out(JSON.stringify({ bench: "start", features }));
  for (const np of sizes) {
    const scene = sceneFor(np, HZ);
    const { x, v } = initialState(scene);
    const engine = await new FluidEngine(device, net, src, scene, { useSG, x, v }).compile();
    const row = { particles: engine.n, ms_per_step: {}, ms_per_step_median: {} };
    for (const K of ks) {
      const t = await timeBurst(device, engine, K, steps, repeats, x, v);
      row.ms_per_step[K] = +t.min.toFixed(4);
      row.ms_per_step_median[K] = +t.median.toFixed(4);
    }
    if (params.get("breakdown") !== "0" && (np === 10000 || np === 100000)) row.breakdown_ms = await breakdown(device, engine, repeats, x, v);
    out(JSON.stringify(row));
    results.rows.push(row);
    engine.destroy();
  }
  window.__bench = results;
  out("BENCH_DONE " + JSON.stringify(results));
}

// ------------------------------------------------------------------------------------------------- xcheck
async function xcheck() {
  const { device, features, useSG } = await createDevice();
  const src = await loadShaderSources();
  const meta = await fetch("testdata/xcheck.json").then((r) => r.json());
  const f32 = (name) => fetch("testdata/" + name).then((r) => r.arrayBuffer()).then((b) => new Float32Array(b));
  const [x0, v0, ref] = await Promise.all([f32("xcheck_x0.bin"), f32("xcheck_v0.bin"), f32("xcheck_native.bin")]);
  const net = await loadWeights(`weights/${meta.weights}`);
  const engine = await new FluidEngine(device, net, src, meta.scene, { useSG, x: x0, v: v0 }).compile();
  const n = engine.n, s = meta.scene.spacing, rows = [];
  for (let step = 1; step <= meta.steps; step++) {
    const enc = device.createCommandEncoder();
    engine.encodeStep(enc, meta.iterations);
    device.queue.submit([enc.finish()]);
    const xb = await engine.positions();
    let mx = 0, se = 0;
    for (let i = 0; i < n; i++) {
      const dx = xb[2 * i] - ref[(step - 1) * 2 * n + 2 * i], dy = xb[2 * i + 1] - ref[(step - 1) * 2 * n + 2 * i + 1];
      mx = Math.max(mx, Math.abs(dx), Math.abs(dy)); se += dx * dx + dy * dy;
    }
    rows.push({ step, max_err_spacing: mx / s, rmse_spacing: Math.sqrt(se / n) / s });
  }
  const res = { xcheck: "browser vs native", features, particles: n, iterations: meta.iterations, weights: meta.weights,
    native: meta.native, rows };
  window.__xcheck = res;
  out("XCHECK_DONE " + JSON.stringify(res));
}

const mode = params.has("bench") ? bench : params.has("xcheck") ? xcheck : demo;
mode().catch((e) => { out("ERROR " + (e.stack ?? e)); console.error(e); });
