// PBF audit harness (webgpu/PBF_AUDIT.md): scripted stepping of PBFEngine (fluid.js, shaders/pbf.wgsl) with GPU
// readback, in a browser with WebGPU. Serve webgpu/ over http, open any page of it, then in the console:
//   const A = await import("./pbf_audit.js"); const ctx = await A.setup();
//   await A.neighbourAudit(ctx, "dam", 1800, { skin: 0 }, 2);   // missing pairs against brute force
//   await A.quality(ctx, 1800, { substeps: 4, iterations: 6 });    // still pool, wave tank, U-tube, dam break
//   await A.timing(ctx, 5000, { substeps: 4, iterations: 6 });     // GPU ms per frame (timestamps)
// Scenes are the demo's (demo.js SCENES, sceneOf).
import { PBFEngine, PBF_EX_NB, PBF_NB_FIELDS, loadPBFSource } from "./fluid.js";

const HZ = 60;
export const SCENES = {
  dam: { jitter: 0.05, blocks: [[0, 0, 0.4, 0.8, 0, 0]] },
  pool: { jitter: 0.01, blocks: [[0, 0, 1.6, 0.25, 0, 0]] },
  wave: { jitter: 0.05, tank: 1.8, blocks: [[0.17, 0, 1.63, 0.24, 0, 0]],
    obstacles: [[0.08, 0.31, 0.03, 0.31, 0, 0.10, 1.2, 0], [1.5, 0, 0.62, 0.2, Math.atan2(0.4, 0.8)]] },
  utube: { jitter: 0.05, tank: 0.9, blocks: [[0, 0, 0.3, 0.6, 0, 0], [0.3, 0, 0.3, 0.13, 0, 0], [0.6, 0, 0.3, 0.15, 0, 0]],
    obstacles: [[0.45, 0.615, 0.15, 0.485]] },
};

export function sceneOf(name, count) {
  const def = SCENES[name];
  const area = def.blocks.reduce((a, b) => a + b[2] * b[3], 0);
  return { tank_width: def.tank ?? 1.6, blocks: def.blocks, spacing: Math.sqrt(area / count), dt: 1 / HZ,
    jitter: def.jitter, obstacles: def.obstacles ?? [] };
}

export async function setup(base = "shaders/") {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  const device = await adapter.requestDevice({ requiredFeatures: adapter.features.has("timestamp-query") ? ["timestamp-query"] : [] });
  return { device, src: await loadPBFSource(base) };
}

export async function engine(ctx, scene, count, opts) {
  return new PBFEngine(ctx.device, ctx.src, sceneOf(scene, count), opts).compile();
}

// frames without readback, in batches of one submit
export function advance(e, frames) {
  const enc = e.device.createCommandEncoder();
  for (let f = 0; f < frames; f++) e.encode(enc, e.planFrame());
  e.device.queue.submit([enc.finish()]);
}

const sum = (a) => a.reduce((s, x) => s + x, 0);
const mean = (a) => (a.length ? sum(a) / a.length : NaN);
function pct(a, p) { const b = Float64Array.from(a).sort(); return b.length ? b[Math.min(b.length - 1, Math.floor(p / 100 * b.length))] : NaN; }
const rd = (x, d = 4) => (Number.isFinite(x) ? +x.toFixed(d) : null);
const sig = (x) => (Number.isFinite(x) ? +x.toPrecision(3) : null);

async function readF(e, offset, words) { return new Float32Array(await e.read("F", 4 * offset, 4 * words)); }
async function counters(e) {
  const v = await readF(e, e.fo.ex + PBF_EX_NB, 8);
  return Object.fromEntries(PBF_NB_FIELDS.map((k, i) => [k, v[i]]));
}
async function diagSums(e) {   // sums of the 8 accumulator fields of k_diag_pairs / k_viscous; field 5 is a max
  const n = e.n, d = await readF(e, e.fo.diag, 8 * n), out = [];
  for (let f = 0; f < 8; f++) {
    let s = 0;
    for (let i = 0; i < n; i++) s = f === 5 ? Math.max(s, d[f * n + i]) : s + d[f * n + i];
    out.push(s);
  }
  return out;
}

// --------------------------------------------------------------------------------------------- 1. neighbours

// frames with the brute-force pair check before every lambda: missing pairs and kernel weight against the true
// neighbours within h at the current positions, the true max count, list asymmetry, and the solver's counters
export async function neighbourAudit(ctx, scene, count, opts, seconds) {
  const e = await engine(ctx, scene, count, { ...opts, diag: "pairs" });
  const frames = Math.round(seconds * HZ);
  for (let f = 0; f < frames; f += 10) { advance(e, Math.min(10, frames - f)); await counters(e); }
  const [tp, miss, tw, missW, asym, maxTrue] = await diagSums(e);
  const c = await counters(e);
  e.destroy();
  return { scene, n: e.n, opts, seconds, pairs: tp, missing_frac: sig(miss / tp), missing_w_frac: sig(missW / tw),
    asym_frac: sig(asym / tp), max_true: maxTrue, list_max: c.maxAll, overflow: c.overflow, dropped: c.dropped,
    stale: c.stale, rebuilds: c.rebuilds };
}

// --------------------------------------------------------------------------------------------- 3 / 4. quality

// bulk = particles with 2+ neighbours within 1.5 spacings at depth > h below their column's top (columns h wide)
function bulkMask(x, close, h) {
  const n = close.length, top = new Map(), col = (xx) => Math.floor(xx / h), mask = new Uint8Array(n);
  for (let i = 0; i < n; i++) if (close[i] >= 2) { const c = col(x[2 * i]); top.set(c, Math.max(top.get(c) ?? -1e9, x[2 * i + 1])); }
  for (let i = 0; i < n; i++) mask[i] = close[i] >= 2 && x[2 * i + 1] < (top.get(col(x[2 * i])) ?? -1e9) - h ? 1 : 0;
  return mask;
}

async function stateMetrics(e) {   // k_diag_state of the last frame + positions: bulk compression, nearest neighbour
  const n = e.n, s = e.scene.spacing;
  const [{ x }, d] = await Promise.all([e.state(), readF(e, e.fo.dstate, 4 * n)]);
  const C = d.subarray(0, n), dmin = d.subarray(n, 2 * n), close = d.subarray(2 * n, 3 * n);
  const m = bulkMask(x, close, e.h), cb = [];
  for (let i = 0; i < n; i++) if (m[i]) cb.push(C[i]);
  const nn = Array.from(dmin, (v) => v / s);
  return { bulk: cb.length, c_mean: mean(cb), c_p99: pct(cb, 99), nn_p1: pct(nn, 1), nn_p5: pct(nn, 5), nn_p50: pct(nn, 50) };
}

function gauge(x, station, hw = 0.05) {   // p95 height of the particles within hw of x = station (sim/energy_bench.py)
  const ys = [];
  for (let i = 0; i < x.length; i += 2) if (Math.abs(x[i] - station) < hw) ys.push(x[i + 1]);
  return ys.length >= 5 ? pct(ys, 95) : 0;
}

function rmsSpeed(v) { let s = 0; for (let i = 0; i < v.length; i++) s += v[i] * v[i]; return Math.sqrt(s / (v.length / 2)); }

// still pool 0-10 s, over 7-10 s: RMS speed after XSPH (stored) and before it (position-derived, (x* - x) / dt, from
// the k_viscous energy sums; slots are re-sorted every substep, so frame-to-frame position differences are not
// per-particle), XSPH energy change per substep, bulk compression and nearest-neighbour distances (every 0.5 s)
export async function pool(ctx, count, opts) {
  const e = await engine(ctx, "pool", count, { ...opts, diag: "state" });
  advance(e, 420);
  const d0 = await diagSums(e);
  const rms = [], st = [];
  for (let f = 421; f <= 600; f++) {
    advance(e, 1);
    rms.push(rmsSpeed((await e.state()).v));
    if (f % 30 === 0) st.push(await stateMetrics(e));
  }
  const d1 = await diagSums(e);
  const substeps = 180 * e.opts.substeps;
  e.destroy();
  return { n: e.n, rms: rd(mean(rms), 5), rms_pre: rd(Math.sqrt(2 * (d1[7] - d0[7]) / (e.n * substeps)), 5),
    xsph_dk: rd((d1[6] - d0[6]) / (e.n * substeps), 8), xsph_dk_frac: rd((d1[6] - d0[6]) / Math.max(d1[7] - d0[7], 1e-30), 4),
    c_mean: rd(mean(st.map((s) => s.c_mean)), 5), c_p99: rd(mean(st.map((s) => s.c_p99)), 5),
    nn_p1: rd(mean(st.map((s) => s.nn_p1)), 3), nn_p5: rd(mean(st.map((s) => s.nn_p5)), 3), nn_p50: rd(mean(st.map((s) => s.nn_p50)), 3) };
}

// wave tank 0-8 s: gauges at 0.30 and 0.75 m from 2 s; amplitude sqrt(2) std, phase of the paddle-period harmonic
export async function wave(ctx, count, opts, seconds = 8) {
  const e = await engine(ctx, "wave", count, opts);
  advance(e, 2 * HZ);
  const near = [], mid = [];
  for (let f = 2 * HZ + 1; f <= seconds * HZ; f++) {
    advance(e, 1);
    const { x } = await e.state();
    near.push(gauge(x, 0.30)); mid.push(gauge(x, 0.75));
  }
  e.destroy();
  const amp = (s) => { const m = mean(s); return Math.SQRT2 * Math.sqrt(mean(s.map((y) => (y - m) ** 2))); };
  const phase = (s) => {   // degrees of the 1/1.2 Hz component, t from 2 s
    let c = 0, q = 0;
    s.forEach((y, k) => { const t = (2 * HZ + 1 + k) / HZ, w = 2 * Math.PI * t / 1.2; c += y * Math.cos(w); q += y * Math.sin(w); });
    return Math.atan2(q, c) * 180 / Math.PI;
  };
  return { n: e.n, amp_near: rd(amp(near), 5), amp_mid: rd(amp(mid), 5), phase_mid: rd(phase(mid), 1),
    level_mid: rd(mean(mid), 4) };
}

// U-tube 0-6 s: d(t) = left arm - right arm (p95 heights). Crossings with hysteresis (d must reach 2% of |d0| on the
// other side; the time is the last sign change before that): first crossing, period 2 (c2 - c1), overshoot = first
// extremum / d0, decay = second extremum / first, mean |d| over the last second
export async function utube(ctx, count, opts, seconds = 6) {
  const e = await engine(ctx, "utube", count, opts);
  const arm = (x, c, hw) => gauge(x, c, hw);
  const d = [];
  for (let f = 0; f <= seconds * HZ; f++) {
    if (f > 0) advance(e, 1);
    const { x } = await e.state();
    d.push(arm(x, 0.15, 0.13) - arm(x, 0.75, 0.13));
  }
  e.destroy();
  const cross = [], band = 0.02 * Math.abs(d[0]);
  let side = Math.sign(d[0]), flip = 0;
  for (let k = 1; k < d.length; k++) {
    if (Math.sign(d[k]) !== Math.sign(d[k - 1])) flip = k;
    if (Math.sign(d[k]) === -side && Math.abs(d[k]) > band) { cross.push(flip / HZ); side = -side; }
  }
  const ext = [];   // signed extremum after each crossing
  for (let c = 0; c < cross.length; c++) {   // after the last crossing: up to the end of the run
    let best = 0;
    const end = c + 1 < cross.length ? Math.round(cross[c + 1] * HZ) : d.length;
    for (let k = Math.round(cross[c] * HZ); k < end; k++) if (Math.abs(d[k]) > Math.abs(best)) best = d[k];
    ext.push(best);
  }
  return { n: e.n, d0: rd(d[0], 4), cross_s: cross.length ? rd(cross[0], 3) : null,
    period_s: cross.length > 1 ? rd(2 * (cross[1] - cross[0]), 3) : null, crossings: cross.length,
    overshoot: ext.length ? rd(Math.abs(ext[0] / d[0]), 3) : 0, decay: ext.length > 1 ? rd(Math.abs(ext[1] / ext[0]), 3) : null,
    final: rd(mean(d.slice(-HZ).map(Math.abs)), 4) };
}

// dam break 0-2 s: front = p98 of x over particles with y < 0.1 m at 0.3 / 0.4 / 0.5 s; mass arrival = first time
// 5% of the mass has x > 0.9 tank width (sim/energy_bench.py phase_a); spray (isolated fraction) peak and mean;
// bulk compression peak (every 0.1 s)
export async function dam(ctx, count, opts, seconds = 2) {
  const e = await engine(ctx, "dam", count, { ...opts, diag: "state" });
  const tw = e.scene.tank_width, front = {}, spray = [], comp = [];
  let arrival = null;
  for (let f = 1; f <= seconds * HZ; f++) {
    advance(e, 1);
    const [{ x }, ex] = await Promise.all([e.state(), readF(e, e.fo.ex, 8)]);
    spray.push(ex[4]);
    let far = 0;
    const low = [];
    for (let i = 0; i < x.length; i += 2) { if (x[i] > 0.9 * tw) far++; if (x[i + 1] < 0.1) low.push(x[i]); }
    if (arrival === null && far / e.n >= 0.05) arrival = f / HZ;
    if (f === 18 || f === 24 || f === 30) front[`front_${f / HZ}`] = rd(pct(low, 98), 3);
    if (f % 6 === 0) comp.push(await stateMetrics(e));
  }
  e.destroy();
  return { n: e.n, ...front, arrival_s: rd(arrival, 4), spray_max: rd(Math.max(...spray), 4), spray_mean: rd(mean(spray), 4),
    c_mean_max: rd(Math.max(...comp.map((s) => s.c_mean)), 4), c_p99_max: rd(Math.max(...comp.map((s) => s.c_p99)), 4) };
}

export async function quality(ctx, count, opts) {
  return { opts, pool: await pool(ctx, count, opts), wave: await wave(ctx, count, opts), utube: await utube(ctx, count, opts),
    dam: await dam(ctx, count, opts) };
}

// GPU ms per frame (timestamps around the frame pass) on the dam break in flow: frames 31-150, median, p95, max
export async function timing(ctx, count, opts, scene = "dam") {
  const dev = ctx.device, e = await engine(ctx, scene, count, opts), frames = 120;
  advance(e, 30);
  const qs = dev.createQuerySet({ type: "timestamp", count: 2 * frames });
  const res = dev.createBuffer({ size: 16 * frames, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const out = dev.createBuffer({ size: 16 * frames, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  for (let f = 0; f < frames; f++) {   // one submit per frame, as the demo
    const enc = dev.createCommandEncoder();
    e.encode(enc, e.planFrame(), { querySet: qs, beginningOfPassWriteIndex: 2 * f, endOfPassWriteIndex: 2 * f + 1 });
    dev.queue.submit([enc.finish()]);
  }
  const enc = dev.createCommandEncoder();
  enc.resolveQuerySet(qs, 0, 2 * frames, res, 0);
  enc.copyBufferToBuffer(res, 0, out, 0, 16 * frames);
  dev.queue.submit([enc.finish()]);
  await out.mapAsync(GPUMapMode.READ);
  const t = new BigUint64Array(out.getMappedRange().slice(0));
  out.unmap();
  const ms = [];
  for (let f = 0; f < frames; f++) ms.push(Number(t[2 * f + 1] - t[2 * f]) * 1e-6);
  const c = await counters(e);
  e.destroy(); qs.destroy(); res.destroy(); out.destroy();
  return { n: e.n, opts, median: rd(pct(ms, 50), 3), p95: rd(pct(ms, 95), 3), max: rd(Math.max(...ms), 3),
    dispatches: e.planFrame()[0][1].length, stale: c.stale, rebuilds: c.rebuilds, overflow: c.overflow };
}
