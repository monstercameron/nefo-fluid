// Dumps pressure systems from the live WGSL FLIP tank (webgpu/tank3d_flip.html, its window.tank API) to
// flip/dump_server.py. Load it in the tank page served by that server:
//   const D = await import("/flip/dump_driver.js"); await D.generate({ sizes: [20000] });
// One dump is one ordinary 60 Hz frame (the same dispatch list as Sim.plan()) with buffer copies inserted in the last
// substep: after k_rhs (the whole G buffer and the F scalar + body block: the system with its warm start), after SOR
// sweep 1, 5 and the last (q), after the residual reduction (the F scalars), and after k_project (face velocities).
// The simulation continues exactly as it would have without the copies.

const EXN = 56, NBODY = 8, BSTRIDE = 32;
let shaderHash = null;

async function sha256(text) {
  const b = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(b)].map((x) => x.toString(16).padStart(2, "0")).join("");
}

function meta(sim) {
  const L = sim.L, o = sim.opts;
  return { n: sim.n, nx: L.nx, ny: L.ny, nz: L.nz, hx: L.hx, hy: L.hy, hz: L.hz, dt: sim.dt, kappa: o.kappa,
    band: o.band, theta_min: o.thetaMin, omega: o.omega, iterations: o.iterations, gravity: o.gravity,
    wall_glass: o.wallGlass, wall_floor: o.wallFloor, mode: o.mode, flip: o.flip, substeps: o.substeps,
    shader_sha256: shaderHash };
}

// one frame with the checkpoint copies; returns the dumped arrays
export async function dumpFrame(name, extra = {}) {
  const tank = window.tank, sim = tank.sim, d = sim.device;
  if (!shaderHash) shaderHash = await sha256(await (await fetch("/webgpu/shaders/flip3d.wgsl")).text());
  const ops = sim.plan();
  const its = sim.opts.iterations;
  // the last substep's rhs op and what follows it
  let iRhs = -1;
  ops.forEach(([k], i) => { if (k === "rhs") iRhs = i; });
  const cps = new Map();   // op index -> [[label, buffer, byte offset, bytes]]
  const add = (i, label, buf, off, bytes) => { if (!cps.has(i)) cps.set(i, []); cps.get(i).push([label, buf, off, bytes]); };
  const G = sim.bufs.G, F = sim.bufs.F;
  const fBytes = 4 * (EXN + NBODY * BSTRIDE);
  add(iRhs, "G_rhs", G, 0, 4 * sim.gWords);
  add(iRhs, "F_rhs", F, 4 * sim.fo.ex, fBytes);
  for (const s of [1, 5, its]) add(iRhs + 2 * s, `q_sor${s}`, G, 4 * sim.go.q, 4 * sim.nc);
  const iRes = ops.findIndex(([k], i) => i > iRhs && k === "resid_total");
  add(iRes, "F_res", F, 4 * sim.fo.ex, 4 * EXN);
  const iProj = ops.findIndex(([k], i) => i > iRhs && k === "project");
  add(iProj, "vel_proj", G, 0, 4 * sim.nf);

  const enc = d.createCommandEncoder();
  const staging = [];
  let pass = enc.beginComputePass();
  pass.setBindGroup(0, sim.bindGroup);
  ops.forEach(([key, groups], i) => {
    pass.setPipeline(sim.pipelines[key]);
    pass.dispatchWorkgroups(groups);
    if (!cps.has(i)) return;
    pass.end();
    for (const [label, buf, off, bytes] of cps.get(i)) {
      const st = d.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      enc.copyBufferToBuffer(buf, off, st, 0, bytes);
      staging.push([label, st]);
    }
    pass = enc.beginComputePass();
    pass.setBindGroup(0, sim.bindGroup);
  });
  pass.end();
  d.queue.submit([enc.finish()]);
  const arrays = [];
  for (const [label, st] of staging) {
    await st.mapAsync(GPUMapMode.READ);
    arrays.push([label, new Float32Array(st.getMappedRange()).slice()]);
    st.unmap(); st.destroy();
  }
  const header = { ...meta(sim), ...extra, name, arrays: arrays.map(([l, a]) => [l, a.length]) };
  const hb = new TextEncoder().encode(JSON.stringify(header));
  const lenb = new Uint32Array([hb.length]);
  const r = await fetch(`/dump/${name}`, { method: "POST", body: new Blob([lenb, hb, ...arrays.map(([, a]) => a)]) });
  if (!r.ok) throw new Error(`dump ${name}: ${r.status}`);
  return header;
}

// GPU time of N red-black SOR sweeps on the current system (timestamp queries around one compute pass), median of reps
export async function timeSweeps(counts = [0, 1, 10, 40, 80], reps = 30) {
  const sim = window.tank.sim, d = sim.device;
  const qs = d.createQuerySet({ type: "timestamp", count: 2 });
  const rb = d.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const out = {};
  const Cc = Math.ceil(sim.nc / 256);
  for (const n of counts) {
    const v = [];
    for (let r = 0; r < reps; r++) {
      const rr = d.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const enc = d.createCommandEncoder();
      const pass = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });
      pass.setBindGroup(0, sim.bindGroup);
      for (let i = 0; i < n; i++) {
        pass.setPipeline(sim.pipelines.sor0); pass.dispatchWorkgroups(Cc);
        pass.setPipeline(sim.pipelines.sor1); pass.dispatchWorkgroups(Cc);
      }
      pass.end();
      enc.resolveQuerySet(qs, 0, 2, rb, 0);
      enc.copyBufferToBuffer(rb, 0, rr, 0, 16);
      d.queue.submit([enc.finish()]);
      await rr.mapAsync(GPUMapMode.READ);
      const t = new BigInt64Array(rr.getMappedRange());
      v.push(Number(t[1] - t[0]) / 1e6);
      rr.unmap(); rr.destroy();
    }
    v.sort((a, b) => a - b);
    out[n] = { median_ms: v[Math.floor(v.length / 2)], min_ms: v[0] };
  }
  qs.destroy(); rb.destroy();
  return { n: sim.n, grid: [sim.L.nx, sim.L.ny, sim.L.nz], cells: sim.nc, sweeps: out };
}

function rng(seed) {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
}

const step = (frames) => (frames > 0 ? window.tank.run(frames, { render: false }) : null);

// the scenario families of the training / benchmark set at one particle count; dumps every `every`-th listed frame
export async function generate({ sizes = [20000, 35000, 50000], seed = 1, scale = 1, log = console.log } = {}) {
  const tank = window.tank;
  tank.pause(true);
  const R = rng(seed);
  const done = [];
  const X = () => 0.15 + 0.7 * R(), Z = () => 0.08 + 0.26 * R();
  for (const n of sizes) {
    const tag = `n${n}`;
    let k = 0;
    const dump = async (family) => { done.push(await dumpFrame(`${tag}_${family}_${String(k++).padStart(3, "0")}`, { family })); };
    const at = async (family, frames) => {   // dump at these frame offsets from now (ascending)
      let t = 0;
      for (const f of frames) { await step(f - t - 1); await dump(family); t = f; }
    };
    await tank.reset({ n });
    await step(150);
    await at("rest", [1, 40, 80].slice(0, Math.max(1, Math.round(3 * scale))));
    for (const a of [0.01, 0.03]) {
      await tank.reset({ n, slosh: a });
      await at("slosh", [2, 12, 23, 35, 50, 70].slice(0, Math.max(2, Math.round(6 * scale))));
    }
    await tank.reset({ n });
    await step(60);
    for (let p = 0; p < 3; p++) {
      tank.act("poke", X(), Z());
      await at("poke", [2, 6, 14]);
    }
    for (let p = 0; p < 2; p++) {
      tank.act("splash", X(), Z());
      await at("splash", [1, 2, 3, 5, 8, 14, 24].slice(0, Math.max(3, Math.round(7 * scale))));
      await step(60);
    }
    for (const kind of ["ball", "crate", "stone"]) {
      tank.act(kind, X(), Z());
      await at(`drop_${kind}`, [8, 14, 20, 30, 50, 90].slice(0, Math.max(3, Math.round(6 * scale))));
    }
    // everything at once: bodies riding a strong slosh with a splash
    await tank.reset({ n, slosh: 0.04 });
    for (const kind of ["ball", "crate", "stone", "ball"]) tank.act(kind, X(), Z());
    await step(40);
    tank.act("splash", X(), Z());
    await at("mixed", [2, 6, 15, 40, 80].slice(0, Math.max(2, Math.round(5 * scale))));
    log(`${tag}: ${k} dumps`);
  }
  return done.map((h) => h.name);
}
