// Real-time 3D glass fish tank, MAC-grid FLIP / APIC version: a staggered-grid hybrid liquid (shaders/flip3d.wgsl)
// with a ghost-fluid free surface and a warm-started red-black SOR pressure solve, drawn by a copy of the PBF tank's
// analytic ray-traced renderer (shaders/tank3d_flip_render.wgsl). Same tank, bodies, poke and splash tools as
// tank3d.html (Position Based Fluids), which stays the benchmark.

const $ = (id) => document.getElementById(id);

// ------------------------------------------------------------------------------------------- tank + solver settings

export const TANK = {
  W: 1.0,         // interior length (x), m
  D: 0.42,        // interior depth (z), m
  H0: 0.2543,     // water depth, m: the PBF tank's measured depth, so the slosh theory is the same (T1 = 1.390 s)
  top: 0.44,      // glass top above the gravel, m
  glass: 0.010,
  gravel: 0.04,
  trim: 0.024,
};
const GRID_TOP = 0.5;     // the grid reaches this high (splashes above the glass top fly on)
const PPC = 5.5;          // particles per liquid cell the grid is sized for
const HF_NX = 160, HF_NZ = 68;
const BAR_GLOSS = 0.35;
const NBODY = 8, BSTRIDE = 32, EXN = 56, HIST = 16384;
const EX = { KE: 0, MY: 1, VMAX: 2, DENS: 3, SPRAY: 4, HRMS: 11, HMIN: 12, HMAX: 13, HMEAN: 14, FOAM: 15, POKE: 16,
  HSLOPE: 25, RIPPLE: 26, RES_MAX: 30, RES_RMS: 31, RHS_MAX: 32, FINT: 33, HL: 34, HR: 35, A1: 36, HCOL: 37, LIQ: 38,
  FMAX: 39, FORCE: 40, VOCC: 41, SLAP: 42, HCOLI: 50, RIPM: 51, CROWN: 52 };

export const DEFAULTS = {
  mode: "flip",        // "flip" (FLIP/PIC blend) or "apic" (affine particle-in-cell)
  flip: 0.99,          // FLIP fraction of the blend
  substeps: 2,         // per 60 Hz frame
  iterations: 40,      // red-black SOR sweeps per substep (warm-started)
  omega: 1.7,          // SOR relaxation
  kappa: 0.1,          // volume correction: rhs -= kappa (f - 1) / dt in interior cells (Ando / Kugelstadt style)
  band: 0,             // dead band of the volume correction and the anti-clustering shift (0.05 let the interior
                       // compress by ~1% in 20 s of slosh)
  gamma: 0.1,          // anti-clustering shift: dx = -gamma h^2 grad max(f - 1 - band, 0)
  thetaMin: 0.05,      // ghost-fluid fraction floor
  maxSpeed: 6.0,
  gravity: 9.81,
  foamV0: 0.55, foamV1: 1.3, foamTau: 1.2,
  bodyDrag: 4.0,       // body drag toward the water around it (1/s, times the submerged fraction)
  angDrag: 2.5,        // body angular drag (1/s)
  addedMass: 0.5,      // body coupling stabiliser: m_a = c rho V_submerged
  restSpeed: 0.03,     // a sinking body on the floor slower than this (m/s) is held by static friction
  wallGlass: 1.0e-3,   // sub-grid wall friction speed of the glass (m/s): u_t loses c / h_n per second next to it
  wallFloor: 2.8e-3,   // and of the gravel floor
  sprayFrac: 0.35,     // a particle a cell above the surface with less water than this around it flies as spray
  detail: 0.5,         // gain of the particle detail (finer than a column) on the drawn surface
  ripBody: 1.0,        // ripple kicks from body waterlines (gain)
  ripDrop: 5.0e-4,     // ripple dent of a landing droplet per m/s of fall (m)
  blur: 1.0,           // blur of the particle surface detail, Gaussian sigma in spacings (finer shows the seeding lattice)
  bulkDens: 0.33,      // volume fraction below which a grid particle is drawn as a droplet
  jitter: 0.02,        // random offset of the starting lattice, sub-spacings
};

const cdiv = (a, b) => Math.ceil(a / b);

// Grid and seeding for ~n particles: cells sized for PPC particles each; particles 2 x 2 per cell column in x-z (so the
// trilinear column sums are exact at rest) and L layers in y, the four sub-columns offset by a quarter layer.
export function layout(nTarget) {
  const { W, D, H0 } = TANK;
  const c0 = Math.cbrt((W * D * H0 * PPC) / nTarget);
  const nx = Math.round(W / c0), nz = Math.round(D / c0);
  const hx = W / nx, hz = D / nz, hy = Math.sqrt(hx * hz);
  const L = Math.floor(nTarget / (4 * nx * nz));
  const n = 4 * nx * nz * L;
  const ny = Math.ceil(GRID_TOP / hy);
  return { nx, ny, nz, hx, hy, hz, L, n, sy: H0 / L, s: Math.cbrt((W * D * H0) / n) };
}

// ------------------------------------------------------------------------------------------- simulation

export class Sim {
  constructor(device, source, nTarget, opts = {}) {
    this.device = device;
    this.opts = { ...DEFAULTS, ...opts };
    const L = (this.L = layout(nTarget));
    const n = (this.n = L.n);
    this.s = L.s;
    this.H0 = TANK.H0;
    const { nx, ny, nz } = L;
    this.nc = nx * ny * nz;
    this.nu = (nx + 1) * ny * nz; this.nv = nx * (ny + 1) * nz; this.nw = nx * ny * (nz + 1);
    this.nf = this.nu + this.nv + this.nw;
    this.ncol = nx * nz;
    this.pwg = cdiv(n, 256);
    this.nxz = HF_NX * HF_NZ;
    const nf = this.nf, nc = this.nc;
    // G (f32): velocity, u_old, q, volume fraction, rhs, cell type, face type, mark, column heights (solver, without
    // covered columns, drawn)
    const go = (this.go = {});
    let cur = 0;
    for (const [k, size] of [["vel", nf], ["vel0", nf], ["q", nc], ["frac", nc], ["rhs", nc], ["ctype", nc],
      ["ftype", nf], ["mark", nf], ["colh", this.ncol], ["colfree", this.ncol], ["coldraw", this.ncol]]) { go[k] = cur; cur += size; }
    this.gWords = cur;
    // A (i32 atomics): sum w u, sum w, cell volume, counters
    this.ao = { w: nf, m: 2 * nf, cnt: 2 * nf + nc };
    this.aWords = this.ao.cnt + 8;
    const fo = (this.fo = {});
    cur = 0;
    for (const [k, size] of [["ex", EXN], ["bodies", NBODY * BSTRIDE], ["bulk", n], ["dens", n], ["part", 6 * this.pwg],
      ["hist", 4 * HIST], ["resid", 6 * cdiv(nc, 256)]]) { fo[k] = cur; cur += size; cur = (cur + 3) & ~3; }
    this.fWords = cur;
    const d = device, ST = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const buf = (size, usage = ST) => d.createBuffer({ size: Math.max(256, Math.ceil(size / 256) * 256), usage });
    this.ubuf = buf(4 * 88, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    this.bufs = { PS: buf(5 * 16 * n), G: buf(4 * this.gWords), A: buf(4 * this.aWords), F: buf(4 * this.fWords),
      HFA: buf(4 * 5 * this.nxz), HF: buf(16 * 6 * this.nxz) };
    const C = GPUShaderStage.COMPUTE;
    this.bgl = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: C, buffer: { type: "uniform" } },
      ...[1, 2, 3, 4, 5, 6].map((binding) => ({ binding, visibility: C, buffer: { type: "storage" } }))] });
    const b = this.bufs;
    this.bindGroup = d.createBindGroup({ layout: this.bgl, entries: [this.ubuf, b.PS, b.G, b.A, b.F, b.HFA, b.HF]
      .map((buffer, binding) => ({ binding, resource: { buffer } })) });
    this.layout = d.createPipelineLayout({ bindGroupLayouts: [this.bgl] });
    this.module = d.createShaderModule({ code: source });
    this.bodySlot = 0;
    this.pokeFrames = 0;
    this.crownFrames = 0;
    this.setSolver();
    this.reset();
  }

  // solver settings (any DEFAULTS key); takes effect on the next frame
  setSolver(opts = {}) {
    Object.assign(this.opts, opts);
    const o = this.opts, L = this.L, n = this.n;
    const dt = 1 / (60 * o.substeps);
    this.dt = dt;
    this.bulkThr = o.bulkDens;
    const u = new Uint32Array(88), f = new Float32Array(u.buffer);
    const go = this.go, ao = this.ao, fo = this.fo;
    u.set([n, this.pwg, o.substeps, o.mode === "apic" ? 1 : 0,
      L.nx, L.ny, L.nz, this.nc,
      this.nu, this.nv, this.nw, this.nf,
      go.vel0, go.q, go.frac, go.rhs,
      go.ctype, go.ftype, go.mark, go.colh,
      ao.w, ao.m, 0, ao.cnt,
      fo.ex, fo.bodies, fo.bulk, fo.dens,
      fo.part, fo.hist, HIST, fo.resid]);
    const cx = TANK.W / HF_NX, cz = TANK.D / HF_NZ;
    const sigmaCells = (o.blur * this.s) / cx;
    u.set([HF_NX, HF_NZ, Math.ceil(2.5 * sigmaCells), this.ncol], 32);
    const cellVol = L.hx * L.hy * L.hz, Vp = (TANK.W * TANK.D * TANK.H0) / n;
    f.set([L.hx, L.hy, L.hz, dt,
      1 / L.hx, 1 / L.hy, 1 / L.hz, 1 / dt,
      o.gravity, o.flip, o.omega, Vp / cellVol,
      TANK.W, TANK.D, o.maxSpeed, o.kappa,
      o.gamma, o.band, o.thetaMin, L.ny * L.hy,
      this.s, TANK.H0, 1 / n, TANK.top,
      o.foamV0, 1 / (o.foamV1 - o.foamV0), Math.exp(-dt / o.foamTau), this.bulkThr,
      o.bodyDrag, o.angDrag, o.addedMass, 1000,
      cx, cz, 0.95 * this.s, sigmaCells,
      0.5 * L.sy, 1 / 1.33, 5.0, this.s], 36);
    u.set([go.colfree, go.coldraw, 0, 0], 76);
    f.set([o.restSpeed, o.sprayFrac, o.detail, L.hx / cx, o.wallGlass, o.wallFloor, o.ripBody, o.ripDrop], 80);
    this.device.queue.writeBuffer(this.ubuf, 0, u);
  }

  async compile() {
    const info = await this.module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === "error");
    if (errors.length) throw new Error(errors.map((m) => `flip3d.wgsl ${m.lineNum}:${m.linePos} ${m.message}`).join("\n"));
    const list = { poke: "k_poke", crown: "k_crown", bpredict: "k_body_predict", clear: "k_clear", p2g: "k_p2g", normf: "k_norm_faces",
      normc: "k_norm_cells", columns: "k_columns", colfill: "k_col_fill", faces: "k_face_prep", rhs: "k_rhs", sor0: ["k_sor", { COLOR: 0 }],
      sor1: ["k_sor", { COLOR: 1 }], resid: "k_resid", resid_total: "k_resid_total", project: "k_project",
      extrap1: ["k_extrap", { LAYER: 1 }], extrap2: ["k_extrap", { LAYER: 2 }], g2p: "k_g2p", bresolve: "k_body_resolve",
      stats_part: "k_stats_part", stats_total: "k_stats_total", probe: "k_probe", hf_clear: "k_hf_clear",
      hf_splat: "k_hf_splat", hf_bx: "k_hf_blur_x", hf_bz: "k_hf_blur_z", hf_grad: "k_hf_grad",
      hf_caustic: "k_hf_caustic", ripple_kick: "k_ripple_kick", ripple_step: "k_ripple_step", ripple_drops: "k_ripple_drops",
      ripple_swap: "k_ripple_swap", hf_stats: "k_hf_stats" };
    this.pipelines = {};
    await Promise.all(Object.entries(list).map(([key, e]) => {
      const [entryPoint, constants] = Array.isArray(e) ? e : [e, {}];
      return this.device.createComputePipelineAsync({ layout: this.layout, compute: { module: this.module, entryPoint, constants } })
        .then((p) => { this.pipelines[key] = p; });
    }));
    return this;
  }

  // the dispatch list of one 60 Hz frame
  plan() {
    const pw = this.pwg, o = this.opts, m = cdiv(this.nxz, 256);
    const F = cdiv(this.nf, 256), Cc = cdiv(this.nc, 256);
    const ops = [];
    if (this.pokeFrames > 0) { ops.push(["poke", pw]); this.pokeFrames--; }
    if (this.crownFrames > 0) { ops.push(["crown", pw]); this.crownFrames--; }
    for (let k = 0; k < o.substeps; k++) {
      ops.push(["bpredict", 1], ["clear", cdiv(2 * this.nf + this.nc, 256)], ["p2g", pw], ["normf", F], ["normc", Cc],
        ["columns", cdiv(this.ncol, 64)], ["faces", F], ["rhs", Cc]);
      for (let it = 0; it < o.iterations; it++) ops.push(["sor0", Cc], ["sor1", Cc]);
      if (k === o.substeps - 1) ops.push(["resid", Cc], ["resid_total", 1]);
      ops.push(["project", F], ["extrap1", F], ["extrap2", F], ["g2p", pw], ["bresolve", 1]);
    }
    ops.push(["stats_part", pw], ["stats_total", 1], ["probe", 1], ["colfill", cdiv(this.ncol, 64)],
      ["hf_clear", cdiv(4 * this.nxz, 256)], ["hf_splat", pw], ["hf_bx", m], ["hf_bz", m], ["ripple_drops", m]);
    if (this.rippleKick) { ops.push(["ripple_kick", m]); this.rippleKick = false; }
    for (let k = 0; k < 2; k++) ops.push(["ripple_step", m], ["ripple_swap", m]);
    ops.push(["hf_grad", m], ["hf_caustic", m], ["hf_stats", 1]);
    return ops;
  }

  encode(encoder, timestampWrites) {
    const pass = encoder.beginComputePass(timestampWrites ? { timestampWrites } : {});
    pass.setBindGroup(0, this.bindGroup);
    for (const [key, groups] of this.plan()) {
      pass.setPipeline(this.pipelines[key]);
      pass.dispatchWorkgroups(groups);
    }
    pass.end();
  }

  // the rest lattice (tiny jitter), zero velocity, no bodies, counters cleared. slosh = a (m): start with the linear
  // first-mode velocity field of end amplitude a (the surface flat, the velocity at its peak: a tilted surface released
  // a quarter period earlier)
  reset({ slosh = 0 } = {}) {
    const { nx, nz, L: layers, hx, hz, sy, n } = this.L;
    const { W, H0 } = TANK;
    const x = new Float32Array(4 * n), v = new Float32Array(4 * n);
    let seed = 12345;
    const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296 - 0.5; };
    const k = Math.PI / W, om = Math.sqrt(this.opts.gravity * k * Math.tanh(k * H0));
    const B = (slosh * om) / Math.sinh(k * H0);   // B k of the potential B cos(kx) cosh(ky)
    const j = this.opts.jitter;
    let i = 0;
    for (let iz = 0; iz < nz; iz++) for (let ix = 0; ix < nx; ix++) for (let m = 0; m < 4; m++) {
      const sx = m & 1, sz = m >> 1;
      const px = (ix + 0.25 + 0.5 * sx + 0.5 * j * rnd()) * hx, pz = (iz + 0.25 + 0.5 * sz + 0.5 * j * rnd()) * hz;
      const phase = [0, 2, 3, 1][m];
      for (let l = 0; l < layers; l++) {
        const py = (l + (phase + 0.5) / 4 + 0.25 * j * rnd()) * sy;
        x.set([px, py, pz, 0], 4 * i);
        v.set([-B * Math.sin(k * px) * Math.cosh(k * py), B * Math.cos(k * px) * Math.sinh(k * py), 0, 0], 4 * i);
        i++;
      }
    }
    const q = this.device.queue, ps = this.bufs.PS;
    q.writeBuffer(ps, 0, x);
    q.writeBuffer(ps, 16 * n, v);
    q.writeBuffer(ps, 32 * n, new Float32Array(12 * n));
    q.writeBuffer(this.bufs.G, 0, new Float32Array(this.gWords));
    q.writeBuffer(this.bufs.F, 0, new Float32Array(this.fWords));
    q.writeBuffer(this.bufs.A, 0, new Int32Array(this.aWords));
    q.writeBuffer(this.bufs.HF, 16 * 5 * this.nxz, new Float32Array(4 * this.nxz));
    q.writeBuffer(this.bufs.HFA, 16 * this.nxz, new Uint32Array(this.nxz));
    this.bodySlot = 0;
    this.bodies = [];
  }

  // push the water in a ball of radius R around c toward speed along dir plus an outward burst (m/s), for `frames`
  poke(c, R, dir, speed, burst, frames = 1) {
    this.device.queue.writeBuffer(this.bufs.F, 4 * (this.fo.ex + EX.POKE),
      new Float32Array([c[0], c[1], c[2], R, dir[0], dir[1], dir[2], speed, burst]));
    this.pokeFrames = frames;
  }

  // a kinematic solid sphere (a hand, a finger): centre c, radius R, velocity v (m/s), for `time` s, then gone
  slap(c, R, v, time) {
    this.device.queue.writeBuffer(this.bufs.F, 4 * (this.fo.ex + EX.SLAP), new Float32Array([...c, R, ...v, time]));
  }

  // launch a splash crown around a cavity of radius R at (x, z) (speed m/s), for `frames` frames
  crown(x, z, R, speed, frames = 2) {
    this.device.queue.writeBuffer(this.bufs.F, 4 * (this.fo.ex + EX.CROWN), new Float32Array([x, z, R, speed]));
    this.crownFrames = frames;
  }

  ripple(x, z, R, depth) {
    this.device.queue.writeBuffer(this.bufs.F, 4 * (this.fo.ex + EX.RIPPLE), new Float32Array([x, z, R, depth]));
    this.rippleKick = true;
  }

  // drop a rigid body: kind "ball" (floats high), "crate" (floats low, tilts), "stone" (sinks) (as the PBF tank)
  drop(kind, x, y, z) {
    const spec = {
      ball: { type: 1, r: 0.05, rho: 180, k: 0 },
      crate: { type: 2, he: [0.07, 0.045, 0.05], rho: 520, k: 1 },
      stone: { type: 1, r: 0.04, rho: 2500, k: 2 },
    }[kind];
    let m, ii, r, he = [0, 0, 0];
    if (spec.type === 1) {
      r = spec.r;
      m = spec.rho * (4 / 3) * Math.PI * r ** 3;
      const I = (kind === "ball" ? 2 / 3 : 2 / 5) * m * r * r;
      ii = [1 / I, 1 / I, 1 / I];
    } else {
      he = spec.he;
      m = spec.rho * 8 * he[0] * he[1] * he[2];
      r = Math.hypot(...he);
      ii = [3 / (m * (he[1] ** 2 + he[2] ** 2)), 3 / (m * (he[0] ** 2 + he[2] ** 2)), 3 / (m * (he[0] ** 2 + he[1] ** 2))];
    }
    const ax = (Math.random() - 0.5) * 0.5, az = (Math.random() - 0.5) * 0.5;
    const qx = Math.sin(ax / 2), qz = Math.sin(az / 2), qw = Math.cos(ax / 2) * Math.cos(az / 2);
    const qn = Math.hypot(qx, qz, qw);
    const q = [qx / qn, 0, qz / qn, qw / qn];
    const B = new Float32Array(BSTRIDE);
    // inside the tank, whatever the caller asks (a non-finite coordinate drops at the middle)
    const fin = (v, d) => (Number.isFinite(v) ? v : d);
    const cx = Math.min(Math.max(fin(x, TANK.W / 2), r + 0.01), TANK.W - r - 0.01);
    const cz = Math.min(Math.max(fin(z, TANK.D / 2), r + 0.01), TANK.D - r - 0.01);
    y = Math.min(Math.max(fin(y, TANK.top), r + 0.01), GRID_TOP);
    B.set([cx, y, cz, spec.type, 0, -0.2, 0, 1 / m, ...q, 0, 0, 0, r, ...he, spec.k, ...ii, 0, cx, y, cz, 0, ...q]);
    const slot = this.bodySlot % NBODY;
    this.bodySlot++;
    this.device.queue.writeBuffer(this.bufs.F, 4 * (this.fo.bodies + BSTRIDE * slot), B);
    this.bodies[slot] = { kind, m, r };
    return slot;
  }

  // the slosh history ring (one row per frame: frame, left end height, right end height, mode-1 amplitude), oldest
  // first, for frames since reset
  async history() {
    const d = this.device;
    const b = d.createBuffer({ size: 16 * HIST, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.bufs.F, 4 * this.fo.hist, b, 0, 16 * HIST);
    d.queue.submit([enc.finish()]);
    await b.mapAsync(GPUMapMode.READ);
    const a = new Float32Array(b.getMappedRange()).slice();
    b.unmap(); b.destroy();
    const rows = [];
    for (let r = 0; r < HIST; r++) if (a[4 * r] > 0 || r === 0) rows.push([a[4 * r], a[4 * r + 1], a[4 * r + 2], a[4 * r + 3]]);
    rows.sort((p, q) => p[0] - q[0]);
    return rows.map(([f, hl, hr, a1]) => ({ t: f / 60, hl, hr, a1 }));
  }

  // diagnostics: a copy of the particle positions and velocities
  async particles() {
    const n = this.n, d = this.device;
    const b = d.createBuffer({ size: 32 * n, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.bufs.PS, 0, b, 0, 32 * n);
    d.queue.submit([enc.finish()]);
    await b.mapAsync(GPUMapMode.READ);
    const a = new Float32Array(b.getMappedRange()).slice();
    b.unmap(); b.destroy();
    return a;
  }

  destroy() {
    for (const b of Object.values(this.bufs)) b.destroy();
    this.ubuf.destroy();
  }
}

// Slosh fit of a mode-1 series [{t, a1}]: the period from the mean spacing of the interpolated zero crossings, and
// the e-fold time tau from a log-linear fit of the peak |a1| per half cycle
export function fitSlosh(rows, t0 = 0) {
  const s = rows.filter((r) => r.t >= t0);
  const zc = [];
  for (let i = 1; i < s.length; i++) {
    const a = s[i - 1].a1, b = s[i].a1;
    if ((a < 0) !== (b < 0)) zc.push(s[i - 1].t + (a / (a - b)) * (s[i].t - s[i - 1].t));
  }
  const peaks = [];
  for (let k = 1; k < zc.length; k++) {
    let best = null;
    for (const r of s) if (r.t > zc[k - 1] && r.t < zc[k] && (!best || Math.abs(r.a1) > Math.abs(best.a1))) best = r;
    if (best) peaks.push({ t: best.t, a: Math.abs(best.a1) });
  }
  let T = NaN, tau = NaN;
  if (zc.length > 2) T = (2 * (zc[zc.length - 1] - zc[0])) / (zc.length - 1);
  if (peaks.length > 2) {
    const n = peaks.length, mt = peaks.reduce((q, p) => q + p.t, 0) / n, ml = peaks.reduce((q, p) => q + Math.log(p.a), 0) / n;
    let sxy = 0, sxx = 0;
    for (const p of peaks) { sxy += (p.t - mt) * (Math.log(p.a) - ml); sxx += (p.t - mt) ** 2; }
    tau = -1 / (sxy / sxx);
  }
  return { T, tau, a0: peaks[0]?.a, aEnd: peaks[peaks.length - 1]?.a, cycles: (zc.length - 1) / 2, peaks: peaks.length };
}

// ------------------------------------------------------------------------------------------- math

const m4 = {
  perspective(fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, far * nf, -1, 0, 0, near * far * nf, 0]);
  },
  lookAt(eye, at, up) {
    const z = norm(sub(eye, at)), x = norm(cross(up, z)), y = cross(z, x);
    return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0,
      -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]);
  },
  mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
      o[c * 4 + r] = s;
    }
    return o;
  },
  invert(m) {
    const inv = new Float64Array(16);
    inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
    inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
    inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
    inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
    inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
    inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
    inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
    inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
    inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
    inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
    inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
    inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
    inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
    inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
    inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
    inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];
    const det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
    const o = new Float32Array(16);
    for (let i = 0; i < 16; i++) o[i] = inv[i] / det;
    return o;
  },
};
function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function norm(a) { const l = Math.hypot(...a); return [a[0] / l, a[1] / l, a[2] / l]; }

// ------------------------------------------------------------------------------------------- renderer
// (as tank3d.js; the sim supplies n, s, H0, bulkThr, nxz and the F offsets bodies / bulk / ex)

export class Renderer {
  constructor(device, canvas, source, format) {
    this.device = device;
    this.canvas = canvas;
    this.format = format;
    this.ctx = canvas.getContext("webgpu");
    this.ctx.configure({ device, format, alphaMode: "opaque" });
    this.module = device.createShaderModule({ code: source });
    this.ubuf = device.createBuffer({ size: 384, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    this.bgl0 = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: VF, buffer: { type: "uniform" } },
      { binding: 1, visibility: VF, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: VF, buffer: { type: "read-only-storage" } },
      { binding: 3, visibility: VF, buffer: { type: "read-only-storage" } }] });
    const tex = (binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float" } });
    this.bglFilter = device.createBindGroupLayout({ entries: [tex(0)] });
    this.bglComp = device.createBindGroupLayout({ entries: [tex(1), tex(2)] });
    this.debug = 0;
    this.exposure = 1.0;
    this.scale = 1;
  }

  async compile() {
    const info = await this.module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === "error");
    if (errors.length) throw new Error(errors.map((m) => `tank3d_flip_render.wgsl ${m.lineNum}:${m.linePos} ${m.message}`).join("\n"));
    const d = this.device, mod = this.module;
    const L0 = d.createPipelineLayout({ bindGroupLayouts: [this.bgl0] });
    const LF = d.createPipelineLayout({ bindGroupLayouts: [this.bgl0, this.bglFilter] });
    const LC = d.createPipelineLayout({ bindGroupLayouts: [this.bgl0, this.bglComp] });
    const [spray, fx, fy, comp] = await Promise.all([
      d.createRenderPipelineAsync({ layout: L0, vertex: { module: mod, entryPoint: "vs_spray" },
        fragment: { module: mod, entryPoint: "fs_spray", targets: [{ format: "r32float" }, { format: "r16float" }] },
        depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less" },
        primitive: { topology: "triangle-list" } }),
      ...[0, 1].map((dir) => d.createRenderPipelineAsync({ layout: LF, vertex: { module: mod, entryPoint: "vs_full" },
        fragment: { module: mod, entryPoint: "fs_filter", targets: [{ format: "r32float" }], constants: { FDIR: dir } } })),
      d.createRenderPipelineAsync({ layout: LC, vertex: { module: mod, entryPoint: "vs_full" },
        fragment: { module: mod, entryPoint: "fs_composite", targets: [{ format: this.format }] } }),
    ]);
    Object.assign(this, { pSpray: spray, pFx: fx, pFy: fy, pComp: comp });
    return this;
  }

  bindSim(sim) {
    this.sim = sim;
    this.bg0 = this.device.createBindGroup({ layout: this.bgl0, entries: [
      { binding: 0, resource: { buffer: this.ubuf } }, { binding: 1, resource: { buffer: sim.bufs.PS } },
      { binding: 2, resource: { buffer: sim.bufs.F } }, { binding: 3, resource: { buffer: sim.bufs.HF } }] });
  }

  resize() {
    const dpr = Math.min(devicePixelRatio || 1, 1.5) * this.scale;
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr)), h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (this.w === w && this.h === h) return;
    this.w = w; this.h = h;
    this.canvas.width = w; this.canvas.height = h;
    for (const t of [this.tRaw, this.tTmp, this.tFilt, this.tFoam, this.tDepth]) t?.destroy();
    const d = this.device, U = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    const mk = (format, usage = U) => d.createTexture({ size: [w, h], format, usage });
    this.tRaw = mk("r32float"); this.tTmp = mk("r32float"); this.tFilt = mk("r32float"); this.tFoam = mk("r16float");
    this.tDepth = mk("depth32float", GPUTextureUsage.RENDER_ATTACHMENT);
    this.bgFx = d.createBindGroup({ layout: this.bglFilter, entries: [{ binding: 0, resource: this.tRaw.createView() }] });
    this.bgFy = d.createBindGroup({ layout: this.bglFilter, entries: [{ binding: 0, resource: this.tTmp.createView() }] });
    this.bgComp = d.createBindGroup({ layout: this.bglComp, entries: [{ binding: 1, resource: this.tFilt.createView() },
      { binding: 2, resource: this.tFoam.createView() }] });
  }

  writeUniforms(cam) {
    const sim = this.sim, s = sim.s, w = this.w, h = this.h;
    const proj = m4.perspective(cam.fovy, w / h, 0.03, 30);
    const view = m4.lookAt(cam.eye, cam.target, [0, 1, 0]);
    const vp = m4.mul(proj, view);
    const inv = m4.invert(vp);
    const fwd = norm(sub(cam.target, cam.eye));
    const f = new Float32Array(96), u = new Uint32Array(f.buffer);
    f.set(inv, 0); f.set(proj, 16); f.set(view, 32);
    f.set([...cam.eye, 0, ...fwd, 0, w, h, 1 / w, 1 / h], 48);
    const tableY = -TANK.gravel - TANK.glass - 0.012;
    f.set([TANK.W, TANK.top, TANK.D, TANK.glass, TANK.gravel, TANK.trim, tableY, -0.34], 60);
    f.set([HF_NX, HF_NZ, TANK.W / HF_NX, TANK.D / HF_NZ, 0, BAR_GLOSS, sim.H0, s], 68);
    f.set([0.04, TANK.W - 0.04, TANK.top + 0.006, TANK.D * 0.42], 76);
    const bulk = this.debug === 4 ? 1e9 : sim.bulkThr;
    f.set([0.62 * s, bulk, 1.0, this.exposure, 0.45 * s, 1.5 * s, 10, 1.7], 80);
    u.set([sim.n, sim.fo.bodies, sim.nxz, sim.fo.bulk, this.debug, sim.n, sim.fo.ex, 0], 88);
    this.device.queue.writeBuffer(this.ubuf, 0, f);
    this.vp = vp; this.inv = inv; this.cam = cam;
  }

  encode(encoder, timestampWrites) {
    const view = this.ctx.getCurrentTexture().createView();
    const tw = (begin, end) => (timestampWrites ? { timestampWrites: { querySet: timestampWrites.querySet,
      ...(begin ? { beginningOfPassWriteIndex: timestampWrites.begin } : {}), ...(end ? { endOfPassWriteIndex: timestampWrites.end } : {}) } } : {});
    let p = encoder.beginRenderPass({ ...tw(true, false),
      colorAttachments: [{ view: this.tRaw.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 1e9, g: 0, b: 0, a: 0 } },
        { view: this.tFoam.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
      depthStencilAttachment: { view: this.tDepth.createView(), depthLoadOp: "clear", depthStoreOp: "discard", depthClearValue: 1 } });
    p.setPipeline(this.pSpray); p.setBindGroup(0, this.bg0); p.draw(6, this.sim.n); p.end();
    for (const [pipe, bg, target] of [[this.pFx, this.bgFx, this.tTmp], [this.pFy, this.bgFy, this.tFilt]]) {
      p = encoder.beginRenderPass({ colorAttachments: [{ view: target.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 1e9, g: 0, b: 0, a: 0 } }] });
      p.setPipeline(pipe); p.setBindGroup(0, this.bg0); p.setBindGroup(1, bg); p.draw(3); p.end();
    }
    p = encoder.beginRenderPass({ ...tw(false, true), colorAttachments: [{ view, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
    p.setPipeline(this.pComp); p.setBindGroup(0, this.bg0); p.setBindGroup(1, this.bgComp); p.draw(3); p.end();
  }

  ray(cx, cy) {
    const x = (cx / this.canvas.clientWidth) * 2 - 1, y = 1 - (cy / this.canvas.clientHeight) * 2;
    const m = this.inv;
    const w = [m[0] * x + m[4] * y + m[8] + m[12], m[1] * x + m[5] * y + m[9] + m[13], m[2] * x + m[6] * y + m[10] + m[14],
      m[3] * x + m[7] * y + m[11] + m[15]];
    return { o: this.cam.eye, d: norm(sub([w[0] / w[3], w[1] / w[3], w[2] / w[3]], this.cam.eye)) };
  }
}

// ------------------------------------------------------------------------------------------- app

class Stats {
  constructor(n = 300) { this.n = n; this.v = []; }
  push(x) { this.v.push(x); if (this.v.length > this.n) this.v.shift(); }
  mean() { return this.v.length ? this.v.reduce((a, b) => a + b, 0) / this.v.length : NaN; }
  p95() { if (!this.v.length) return NaN; const s = [...this.v].sort((a, b) => a - b); return s[Math.min(s.length - 1, Math.floor(0.95 * s.length))]; }
  clear() { this.v = []; }
}

async function main() {
  const fail = (title, detail) => {
    $("fallback-title").textContent = title;
    $("fallback-detail").textContent = detail;
    $("fallback").hidden = false;
  };
  if (!navigator.gpu) return fail("WebGPU is not available", "This page needs a browser with WebGPU (recent Chrome, Edge or Safari).");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) return fail("No WebGPU adapter", "The browser exposes WebGPU but found no usable GPU.");
  const hasTs = adapter.features.has("timestamp-query");
  const device = await adapter.requestDevice({ requiredFeatures: hasTs ? ["timestamp-query"] : [],
    requiredLimits: { maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 256 << 20),
      maxBufferSize: Math.min(adapter.limits.maxBufferSize, 256 << 20) } });
  device.lost.then((info) => fail("The GPU device was lost", info.message || "Reload the page to start again."));
  const params = new URLSearchParams(location.search);
  const [simSrc, renderSrc] = await Promise.all(["shaders/flip3d.wgsl", "shaders/tank3d_flip_render.wgsl"]
    .map((p) => fetch(p, { cache: "no-cache" }).then((r) => r.text())));
  const canvas = $("view");
  const renderer = await new Renderer(device, canvas, renderSrc, navigator.gpu.getPreferredCanvasFormat()).compile();
  if (params.has("scale")) renderer.scale = Math.max(0.25, Math.min(1, +params.get("scale")));

  let sim = null;
  const sizes = [20000, 35000, 50000];
  let nTarget = sizes.includes(+params.get("n")) ? +params.get("n") : 35000;
  const timings = { sim: new Stats(), render: new Stats(), frame: new Stats(), simAll: new Stats(2000), renderAll: new Stats(2000), frameAll: new Stats(2000) };
  let latest = null;
  let base = null;   // the render-surface mean shortly after a reset, the reference of the volume drift
  let paused = false, driving = false;
  const opts = readOpts();

  async function build(n) {
    $("status").textContent = `building ${n.toLocaleString()} particles...`;
    const old = sim;
    sim = await new Sim(device, simSrc, n, opts).compile();
    renderer.bindSim(sim);
    old?.destroy();
    for (const t of Object.values(timings)) t.clear();
    latest = null; base = null;
    $("status").textContent = "";
    $("s-n").textContent = sim.n.toLocaleString();
    $("s-grid").textContent = `${sim.L.nx}×${sim.L.ny}×${sim.L.nz}`;
    $("mode").value = sim.opts.mode;
  }
  function readOpts() {
    const o = {};
    for (const k of ["substeps", "iterations", "omega", "flip", "kappa", "band", "gamma", "thetaMin", "blur", "addedMass"]) {
      if (params.has(k)) o[k] = +params.get(k);
    }
    if (params.has("mode")) o.mode = params.get("mode");
    return o;
  }
  const doReset = (o) => { sim.reset(o); latest = null; base = null; };

  let qs = null, qResolve = null, qRead = null, qBusy = false;
  if (hasTs) {
    qs = device.createQuerySet({ type: "timestamp", count: 4 });
    qResolve = device.createBuffer({ size: 32, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    qRead = device.createBuffer({ size: 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  }
  const statRead = device.createBuffer({ size: 4 * (EXN + NBODY * BSTRIDE + 4), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  let statBusy = false, statAge = 0;
  const copyStats = (enc, dst) => {
    enc.copyBufferToBuffer(sim.bufs.F, 4 * sim.fo.ex, dst, 0, 4 * EXN);
    enc.copyBufferToBuffer(sim.bufs.F, 4 * sim.fo.bodies, dst, 4 * EXN, 4 * NBODY * BSTRIDE);
    enc.copyBufferToBuffer(sim.bufs.A, 4 * sim.ao.cnt, dst, 4 * (EXN + NBODY * BSTRIDE), 16);
  };

  const cam = { yaw: 0.0, pitch: 0.32, dist: 1.62, target: [TANK.W / 2, 0.17, TANK.D / 2], fovy: (36 * Math.PI) / 180, eye: [0, 0, 0] };
  const updateCam = () => {
    cam.pitch = Math.min(Math.max(cam.pitch, -0.12), 1.35);
    cam.dist = Math.min(Math.max(cam.dist, 0.75), 3.2);
    const cp = Math.cos(cam.pitch);
    cam.eye = [cam.target[0] + cam.dist * cp * Math.sin(cam.yaw), cam.target[1] + cam.dist * Math.sin(cam.pitch),
      cam.target[2] + cam.dist * cp * Math.cos(cam.yaw)];
  };
  updateCam();

  let tool = "poke";
  for (const b of document.querySelectorAll("[data-tool]")) b.addEventListener("click", () => {
    tool = b.dataset.tool;
    for (const o of document.querySelectorAll("[data-tool]")) o.setAttribute("aria-pressed", String(o === b));
  });
  const surfaceY = () => (latest ? latest.hmean : TANK.H0);
  // the point of the water surface (or of the front glass below it) under a canvas pixel, or null
  function waterPoint(cx, cy) {
    const { o, d } = renderer.ray(cx, cy);
    const y = surfaceY();
    if (Math.abs(d[1]) < 1e-4) return null;
    let t = (y - o[1]) / d[1];
    let p = [o[0] + d[0] * t, y, o[2] + d[2] * t];
    if (t < 0 || p[0] < 0 || p[0] > TANK.W || p[2] < 0 || p[2] > TANK.D) {
      t = (TANK.D - o[2]) / d[2];
      const q = [o[0] + d[0] * t, o[1] + d[1] * t, TANK.D];
      if (t < 0 || q[0] < 0 || q[0] > TANK.W || q[1] < 0 || q[1] > y) return null;
      p = [q[0], y, TANK.D * 0.5];
    }
    return p;
  }
  function act(cx, cy, kind = tool) {
    const p = waterPoint(cx, cy);
    if (p) api.act(kind, p[0], p[2]);
  }
  const api = {
    act(kind, x, z) {
      const y = surfaceY();
      if (kind === "poke") { sim.poke([x, y, z], 0.045, [0, -1, 0], 0.35, 0.0, 5); sim.ripple(x, z, 0.02, 0.006); }
      // a hand slap: a solid ball driven down through the surface for 40 ms (9.6 cm), then gone: the crater, and the
      // rebound jet when it collapses. The crown sheet it throws is thinner than a cell, so it is launched directly
      // (a 55-degree ring at the free surface around the cavity)
      else if (kind === "splash") {
        sim.slap([x, y + 0.055, z], 0.055, [0, -2.4, 0], 0.04); sim.crown(x, z, 0.055, 2.2, 2); sim.ripple(x, z, 0.06, 0.01);
      }
      else if (kind !== "stir") sim.drop(kind, x, y + 0.13, z);
    },
    stats: () => latest,
    speed: () => speed,
    timings: () => ({ sim_ms_mean: timings.simAll.mean(), sim_ms_p95: timings.simAll.p95(), render_ms_mean: timings.renderAll.mean(),
      render_ms_p95: timings.renderAll.p95(), frame_ms_mean: timings.frameAll.mean(), frame_ms_p95: timings.frameAll.p95(),
      samples: timings.frameAll.v.length }),
    clearTimings() { for (const t of Object.values(timings)) t.clear(); },
    // reset (optionally to n particles, a solver option set, and a mode-1 slosh of end amplitude `slosh` m)
    reset: async (o = {}) => {
      if (o.opts) Object.assign(opts, o.opts);
      if ((o.n && o.n !== sim.n && o.n !== nTarget) || o.opts) { nTarget = o.n || nTarget; await build(nTarget); }
      doReset({ slosh: o.slosh || 0 });
    },
    setSolver(o) { Object.assign(opts, o); sim.setSolver(o); },
    camera(yaw, pitch, dist) { if (yaw !== undefined) cam.yaw = yaw; if (pitch !== undefined) cam.pitch = pitch; if (dist !== undefined) cam.dist = dist; updateCam(); },
    view(mode) { renderer.debug = mode; },
    chrome(on) { for (const el of document.querySelectorAll(".panel, .hint")) el.style.display = on ? "" : "none"; },
    get sim() { return sim; },
    pause(p) { paused = p; },
    fit: fitSlosh,
    history: () => sim.history(),
    // render the current state once and return it as a PNG blob (copied in the same task, before presentation)
    capture() {
      renderer.resize();
      renderer.writeUniforms(cam);
      const enc = device.createCommandEncoder();
      renderer.encode(enc, null);
      device.queue.submit([enc.finish()]);
      const c2 = document.createElement("canvas");
      c2.width = canvas.width; c2.height = canvas.height;
      c2.getContext("2d").drawImage(canvas, 0, 0);
      return new Promise((resolve) => c2.toBlob(resolve, "image/png"));
    },
    // advance `frames` 60 Hz frames back to back (sim + render each, paced by onSubmittedWorkDone), with per-frame
    // GPU timestamps: a measurement driver that works in a hidden tab
    async run(frames, o = {}) {
      const render = o.render !== false;
      driving = true;
      const per = [], wall = [];
      const rq = hasTs ? device.createQuerySet({ type: "timestamp", count: 4 * 64 }) : null;
      const rb = hasTs ? device.createBuffer({ size: 8 * 4 * 64, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }) : null;
      const rr = hasTs ? device.createBuffer({ size: 8 * 4 * 64, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }) : null;
      try {
        for (let f0 = 0; f0 < frames; f0 += 64) {
          const k = Math.min(64, frames - f0);
          for (let j = 0; j < k; j++) {
            const t0 = performance.now();
            if (o.each) o.each(f0 + j);
            renderer.resize();
            renderer.writeUniforms(cam);
            const enc = device.createCommandEncoder();
            sim.encode(enc, rq ? { querySet: rq, beginningOfPassWriteIndex: 4 * j, endOfPassWriteIndex: 4 * j + 1 } : null);
            if (render) renderer.encode(enc, rq ? { querySet: rq, begin: 4 * j + 2, end: 4 * j + 3 } : null);
            device.queue.submit([enc.finish()]);
            await device.queue.onSubmittedWorkDone();
            wall.push(performance.now() - t0);
          }
          if (rq) {
            const enc = device.createCommandEncoder();
            enc.resolveQuerySet(rq, 0, 4 * k, rb, 0);
            enc.copyBufferToBuffer(rb, 0, rr, 0, 8 * 4 * k);
            device.queue.submit([enc.finish()]);
            await rr.mapAsync(GPUMapMode.READ);
            const t = new BigInt64Array(rr.getMappedRange().slice(0, 8 * 4 * k));
            rr.unmap();
            for (let j = 0; j < k; j++) per.push([Number(t[4 * j + 1] - t[4 * j]) / 1e6, render ? Number(t[4 * j + 3] - t[4 * j + 2]) / 1e6 : 0]);
          }
        }
      } finally { driving = false; rq?.destroy(); rb?.destroy(); rr?.destroy(); }
      const pct = (a, q) => { const v = [...a].sort((x, y) => x - y); return v[Math.min(v.length - 1, Math.floor(q * v.length))]; };
      const simv = per.map((x) => x[0]), renv = per.map((x) => x[1]), tot = per.map((x) => x[0] + x[1]);
      return { frames, sim_mean: simv.reduce((a, b) => a + b, 0) / simv.length, sim_p95: pct(simv, 0.95),
        render_mean: renv.reduce((a, b) => a + b, 0) / renv.length, render_p95: pct(renv, 0.95),
        gpu_total_p95: pct(tot, 0.95), wall_p95: pct(wall, 0.95), wall_mean: wall.reduce((a, b) => a + b, 0) / wall.length };
    },
    async snapshot() {
      const rb = device.createBuffer({ size: statRead.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const enc = device.createCommandEncoder();
      copyStats(enc, rb);
      device.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const out = parseStats(rb.getMappedRange().slice(0));
      rb.destroy();
      latest = out;
      hud();
      return out;
    },
  };
  window.tank = api;

  let down = null;
  canvas.addEventListener("pointerdown", (e) => { down = { x: e.clientX, y: e.clientY, moved: 0, b: e.button, shift: e.shiftKey }; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", (e) => {
    if (!down) return;
    if (tool === "stir" && down.b === 0 && !down.shift) {   // a finger (3 cm ball) dragged through the top of the water
      const p = waterPoint(e.offsetX, e.offsetY), now = performance.now();
      if (p && down.finger) {
        const dt = Math.max((now - down.finger.t) / 1000, 1 / 120);
        const v = [0, 1, 2].map((k) => Math.max(-2, Math.min(2, (p[k] - down.finger.p[k]) / dt)));
        v[1] = 0;
        sim.slap([p[0], p[1] - 0.012, p[2]], 0.03, v, 0.06);
      }
      if (p) down.finger = { p, t: now };
      down.moved = 99;
      return;
    }
    const dx = e.movementX, dy = e.movementY;
    down.moved += Math.abs(dx) + Math.abs(dy);
    if (down.moved < 4) return;
    if (down.b === 2 || down.shift) {
      const r = cam.dist * 0.0012, cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
      cam.target[0] -= (dx * cy) * r; cam.target[2] += (dx * sy) * r; cam.target[1] += dy * r;
      cam.target = [Math.min(Math.max(cam.target[0], -0.3), TANK.W + 0.3), Math.min(Math.max(cam.target[1], -0.05), 0.5),
        Math.min(Math.max(cam.target[2], -0.2), TANK.D + 0.2)];
    } else { cam.yaw -= dx * 0.006; cam.pitch += dy * 0.005; }
    updateCam();
  });
  canvas.addEventListener("pointerup", (e) => {
    if (down && down.moved < 4 && down.b === 0) act(e.offsetX, e.offsetY, e.shiftKey ? "splash" : tool);
    down = null;
  });
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("wheel", (e) => { e.preventDefault(); cam.dist *= Math.exp(e.deltaY * 0.001); updateCam(); }, { passive: false });

  $("reset").addEventListener("click", () => doReset());
  $("slosh").addEventListener("click", () => doReset({ slosh: 0.02 }));
  $("count").value = String(nTarget);
  $("count").addEventListener("change", async (e) => { nTarget = +e.target.value; await build(nTarget); });
  $("mode").addEventListener("change", (e) => { opts.mode = e.target.value; sim.setSolver({ mode: opts.mode }); });
  $("viewmode").addEventListener("change", (e) => { renderer.debug = +e.target.value; });
  addEventListener("keydown", (e) => {
    if (e.target.tagName === "SELECT") return;
    if (e.code === "Space") { paused = !paused; e.preventDefault(); }
    if (e.key === "r" || e.key === "R") doReset();
    if (e.key === "h" || e.key === "H") { const hide = !document.body.classList.toggle("bare"); api.chrome(hide); }
  });

  await build(nTarget);

  let last = performance.now(), acc = 0, fpsT = last, fpsN = 0, fps = 0, simN = 0, speed = NaN;
  const frame = (now) => {
    const dtMs = now - last;
    last = now;
    timings.frame.push(dtMs); timings.frameAll.push(dtMs);
    fpsN++;
    // simulated seconds per wall second: the 2-frame catch-up cap below runs the water in slow motion when the
    // frames take too long, and this shows it
    if (now - fpsT > 500) { fps = (fpsN * 1000) / (now - fpsT); speed = ((simN / 60) * 1000) / (now - fpsT); fpsT = now; fpsN = 0; simN = 0; }
    acc = Math.min(acc + dtMs / 1000, 2 / 60);
    renderer.resize();
    renderer.writeUniforms(cam);
    const enc = device.createCommandEncoder();
    let stepped = 0;
    while (!paused && !driving && acc >= 1 / 60 - 1e-4 && stepped < 2) {
      sim.encode(enc, qs && stepped === 0 ? { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } : null);
      acc -= 1 / 60; stepped++;
    }
    if (!paused && !driving) simN += stepped;
    if (paused) acc = 0;
    if (!driving) renderer.encode(enc, qs ? { querySet: qs, begin: 2, end: 3 } : null);
    const doTs = qs && !qBusy && !driving;
    if (doTs) { enc.resolveQuerySet(qs, 0, 4, qResolve, 0); enc.copyBufferToBuffer(qResolve, 0, qRead, 0, 32); }
    statAge++;
    const doStats = !statBusy && statAge >= 8;
    if (doStats) copyStats(enc, statRead);
    device.queue.submit([enc.finish()]);
    if (doTs) {
      qBusy = true;
      const wasStep = stepped > 0;
      qRead.mapAsync(GPUMapMode.READ).then(() => {
        const t = new BigInt64Array(qRead.getMappedRange().slice(0));
        qRead.unmap();
        qBusy = false;
        const r = Number(t[3] - t[2]) / 1e6;
        if (r > 0 && r < 1000) { timings.render.push(r); timings.renderAll.push(r); }
        const s = Number(t[1] - t[0]) / 1e6;
        if (wasStep && s > 0 && s < 1000) { timings.sim.push(s); timings.simAll.push(s); }
      }).catch(() => { qBusy = false; });
    }
    if (doStats) {
      statBusy = true; statAge = 0;
      const curSim = sim;
      statRead.mapAsync(GPUMapMode.READ).then(() => {
        const buf = statRead.getMappedRange().slice(0);
        statRead.unmap();
        statBusy = false;
        if (curSim !== sim) return;
        latest = parseStats(buf);
        hud();
      }).catch(() => { statBusy = false; });
    }
    $("s-fps").textContent = fps.toFixed(0);
    $("s-speed").textContent = paused ? "paused" : Number.isFinite(speed) ? `${speed.toFixed(2)}×` : "–";
    requestAnimationFrame(frame);
  };
  function parseStats(buf) {
    const f = new Float32Array(buf, 0, EXN), bf = new Float32Array(buf, 4 * EXN, NBODY * BSTRIDE);
    const step = new Int32Array(buf, 4 * (EXN + NBODY * BSTRIDE), 1)[0];
    const bodies = [];
    for (let b = 0; b < NBODY; b++) {
      const o = b * BSTRIDE;
      if (bf[o + 3] < 0.5) continue;
      bodies.push({ slot: b, kind: sim.bodies[b]?.kind, x: bf[o], y: bf[o + 1], z: bf[o + 2], vx: bf[o + 4], vy: bf[o + 5], vz: bf[o + 6],
        q: [bf[o + 8], bf[o + 9], bf[o + 10], bf[o + 11]], w: [bf[o + 12], bf[o + 13], bf[o + 14]], vsub: bf[o + 23], level: bf[o + 27] });
    }
    const t = step * sim.dt;
    const out = { t, step, rms: Math.sqrt(2 * f[EX.KE]), vmax: f[EX.VMAX], meanY: f[EX.MY], dens: f[EX.DENS], spray: f[EX.SPRAY],
      hrms: f[EX.HRMS], hmin: f[EX.HMIN], hmax: f[EX.HMAX], hmean: f[EX.HMEAN], foam: f[EX.FOAM], slope: f[EX.HSLOPE],
      resMax: f[EX.RES_MAX], resRms: f[EX.RES_RMS], rhsMax: f[EX.RHS_MAX], fInt: f[EX.FINT], fMax: f[EX.FMAX],
      hl: f[EX.HL], hr: f[EX.HR], a1: f[EX.A1], hcol: f[EX.HCOL], liquid: f[EX.LIQ], force0: f[EX.FORCE], vocc: f[EX.VOCC],
      hcoli: f[EX.HCOLI], ripm: f[EX.RIPM],
      bodies, n: sim.n };
    if (!base && t > 0.2 && t < 1.5) base = { hmean: out.hmean, vocc: out.vocc };
    out.drift = base ? out.vocc / base.vocc - 1 : NaN;            // occupied (geometric) volume
    out.driftH = base ? out.hmean / base.hmean - 1 : NaN;         // rendered surface mean (includes estimator bias)
    return out;
  }
  const fmt = (v, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : "–");
  function hud() {
    const s = latest;
    $("s-sim").textContent = `${fmt(timings.sim.mean())} / ${fmt(timings.sim.p95())}`;
    $("s-render").textContent = `${fmt(timings.render.mean())} / ${fmt(timings.render.p95())}`;
    $("s-frame").textContent = fmt(timings.frame.p95(), 1);
    if (!s) return;
    $("s-rms").textContent = `${(s.rms * 1000).toFixed(1)} mm/s`;
    $("s-ends").textContent = `${(s.hl * 1000).toFixed(1)} / ${(s.hr * 1000).toFixed(1)} mm`;
    $("s-a1").textContent = `${(s.a1 * 1000).toFixed(2)} mm`;
    $("s-drift").textContent = Number.isFinite(s.drift) ? `${(s.drift * 100).toFixed(2)} %` : "–";
    $("s-drift").classList.toggle("warn", Math.abs(s.drift) > 0.005);
    $("s-fint").textContent = s.fInt.toFixed(3);
    $("s-res").textContent = s.rhsMax > 0 ? `${(s.resMax / s.rhsMax).toExponential(1)}` : "–";
    $("s-t").textContent = `${s.t.toFixed(1)} s`;
  }
  requestAnimationFrame(frame);
}

if (typeof document !== "undefined" && document.getElementById("view")) {
  main().catch((e) => {
    console.error(e);
    $("fallback-title").textContent = "Could not start";
    $("fallback-detail").textContent = String(e.message || e);
    $("fallback").hidden = false;
  });
}
