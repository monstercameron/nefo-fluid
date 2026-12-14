// Real-time 3D glass fish tank: genuine 3D Position Based Fluids in WGSL compute (shaders/pbf3d.wgsl) and an
// analytic ray-traced renderer (shaders/tank3d_render.wgsl), all on the GPU. The host writes uniforms, pokes and
// dropped bodies, and reads a small stats block a few times a second (never in the frame's critical path).

const $ = (id) => document.getElementById(id);

// ------------------------------------------------------------------------------------------- tank + solver settings

export const TANK = {
  W: 1.0,         // interior length (x), m
  D: 0.42,        // interior depth (z), m
  H0: 0.28,       // water depth above the gravel, m
  top: 0.44,      // glass top above the gravel, m (interior 0.48 m tall incl. 4 cm gravel: ~67% full)
  glass: 0.010,   // pane thickness, m
  gravel: 0.04,   // gravel bed, m
  trim: 0.024,    // black top / base frame height, m
};
const SKIN = 0.4;         // neighbour skin in spacings: search radius h + skin
const CAP = 128;          // neighbour list capacity (overflow is counted and shown)
const FILL_N = 256;       // fill table entries over [0, h]
const HF_NX = 160, HF_NZ = 68;
const BAR_GLOSS = 0.35;   // render: glossy highlight of the light bar (and the key light) on the surface
const NBODY = 8, BSTRIDE = 32, EXN = 32;
const GRID_TOP = 1.0;     // particles above this share the top cell row (cost only)
const EX = { KE: 0, MY: 1, VMAX: 2, DENS: 3, SPRAY: 4, OVER: 5, MAXNB: 6, SKIN: 7, PINCH: 8, OVER_T: 9, SKIN_T: 10,
  HRMS: 11, HMIN: 12, HMAX: 13, HMEAN: 14, FOAM: 15, POKE: 16, HSLOPE: 25, RIPPLE: 26 };

export const DEFAULTS = {
  solver: "pbf",       // "pbf" (position based) or "dfsph" (divergence-free SPH on velocities, warm-started)
  substeps: 3, iterations: 4,
  divIterations: 2,    // DFSPH: divergence-solve iterations per substep (density solve: iterations)
  dfOmega: 0.5,        // DFSPH Jacobi relaxation
  dfGamma: 0.7,        // DFSPH warm start: fraction of the previous substep's pressure applied first
  dfDivDens: 0.95,     // DFSPH: the divergence solve acts on particles at least this dense (not the free surface)
  hSpacings: 2.1,      // kernel support h in particle spacings (fixed when the simulation is built)
  kernel: "wendland",  // "wendland" (C2) or "cubic" (M4 spline) (fixed when the simulation is built)
  omega: 0.7,          // Jacobi under-relaxation
  relaxation: 0.05,    // eps as a fraction of an interior particle's sum |grad C|^2
  scorr: 0.05, scorrDq: 0.2,   // artificial pressure k (interior-lambda units) and dq / h
  xsph: 0.005,         // XSPH c (measured optimum: 0.02 doubled the slosh loss, 0 moved it into the projection)
  maxMove: 0.25,       // per-iteration move cap, spacings
  maxSpeed: 6.0,       // m/s
  gravity: 9.81,
  foamV0: 0.55, foamV1: 1.3, foamTau: 0.3,   // foam: speed ramp (m/s) and decay time (s)
  linDrag: 1.2, angDrag: 2.5,                // extra drag on wet bodies (1/s)
  blur: 0.9,           // heightfield Gaussian sigma, spacings (on the surface-particle average; fine ripples come
                       // from the ripple layer)
  bilateral: 2,        // density ratio above which the constraint is two-sided (2 = never: one-sided everywhere)
  wallMirror: 1,       // the wall fill pushes with this multiple of the particle's lambda (1 = J^T, conservative;
                       // 2 balances a mirrored lattice but is non-symmetric and heats the water)
  wallR: 0.05,         // hard glass clamp, spacings: a safety stop only. At 0.5 (the rest layer) it carried the
                       // wall load and made every wall particle an inelastic contact: the main slosh damping
  jitter: 0.01,        // random offset of the starting lattice, spacings
  bulkDens: 0.33,      // neighbours within h (self excluded, glass fill counted) over the interior count, below
                       // which a particle is spray, drawn as a droplet
  wallFill: "exterior", // wall-fill table: "exterior" (missing lattice summed directly) or "lattice" (original)
  images: 0,           // 1: the glass planes act by mirror images of the fluid (exact J^T); 0: the fill table
  dfProject: 1,        // DFSPH: projected Jacobi on the accumulated multiplier (1) or clamped increments (0)
  dfWarmGate: 0.85,    // DFSPH: no warm start below this density ratio
};

// SPH kernels on support h, W = sigma shape(q): shape, its derivative, sigma(h), and the gradient factor f(q) with
// grad W = (sigma / h^2) f'(q) / q d = gScale(h) * f(q) * d (the shader's grad_w; KERNEL picks the same branch there)
const KERNELS = {
  wendland: { id: 0, shape: (q) => (q >= 1 ? 0 : (1 - q) ** 4 * (1 + 4 * q)), dshape: (q) => (q >= 1 ? 0 : -20 * q * (1 - q) ** 3),
    sigma: (h) => 21 / (2 * Math.PI * h ** 3), f: (q) => (1 - q) ** 3, gScale: (h) => -210 / (Math.PI * h ** 5) },
  cubic: { id: 1, shape: (q) => (q >= 1 ? 0 : q <= 0.5 ? 1 - 6 * q * q + 6 * q ** 3 : 2 * (1 - q) ** 3),
    dshape: (q) => (q >= 1 ? 0 : q <= 0.5 ? -12 * q + 18 * q * q : -6 * (1 - q) ** 2),
    sigma: (h) => 8 / (Math.PI * h ** 3), f: (q) => (q <= 0.5 ? -12 + 18 * q : (-6 * (1 - q) ** 2) / q),
    gScale: (h) => 8 / (Math.PI * h ** 5) },
};
const cdiv = (a, b) => Math.ceil(a / b);

// cubic lattice for ~n particles: spacing s from the water volume, counts per axis (product <= n)
export function lattice(n) {
  const { W, D, H0 } = TANK;
  const s0 = Math.cbrt((W * D * H0) / n);
  let best = null;
  for (let s = 0.96 * s0; s < 1.08 * s0; s *= 1.001) {
    const nx = Math.round(W / s), nz = Math.round(D / s), ny = Math.round(H0 / s);
    const m = nx * ny * nz;
    if (m <= n && (!best || m > best.n)) best = { s, nx, ny, nz, n: m };
  }
  return best;
}

// lattice sums: rest density (shape units), interior sum |grad|^2, neighbours within the search radius and within h,
// and the wall-fill table
function latticeSums(s, h, rs, wallFill, K) {
  const { shape, dshape } = K;
  const reach = Math.ceil(rs / s) + 1;
  let S0 = 0, g2 = 0, nint = 0, nh = 0;
  for (let a = -reach; a <= reach; a++) for (let b = -reach; b <= reach; b++) for (let c = -reach; c <= reach; c++) {
    const r = Math.hypot(a, b, c) * s;
    S0 += shape(r / h);
    if (r > 0 && r < h) { const g = K.f(r / h) * r; g2 += g * g; nh++; }
    if (r > 0 && r < rs) nint++;
  }
  // fill(d): kernel mass missing beyond a plane at distance d. "exterior" (default) sums the missing lattice directly,
  // layers at d + (k + 1/2) s behind the glass: smooth and monotone in d. "lattice" is the original form, one minus
  // the shifted interior half lattice, which is non-monotone (kept only for the A/B test).
  const tab = new Float32Array(2 * FILL_N);
  const rh = Math.ceil(h / s) + 1;
  for (let k = 0; wallFill === "exterior" && k < FILL_N; k++) {
    const d = (k / (FILL_N - 1)) * h;
    let sum = 0, dsum = 0;
    for (let kk = 0; ; kk++) {
      const y = d + (kk + 0.5) * s;
      if (y >= h) break;
      for (let a = -rh; a <= rh; a++) for (let b = -rh; b <= rh; b++) {
        const r = Math.hypot(a * s, b * s, y);
        const q = r / h;
        if (q >= 1) continue;
        sum += shape(q);
        dsum += (dshape(q) * (y / r)) / h;
      }
    }
    tab[2 * k] = sum / S0;
    tab[2 * k + 1] = dsum / S0;
  }
  for (let k = 0; wallFill !== "exterior" && k < FILL_N; k++) {
    const d = (k / (FILL_N - 1)) * h;
    let sum = 0, dsum = 0;
    for (let kk = 0; ; kk++) {
      const y = s / 2 + kk * s - d;
      if (y > h) break;
      for (let a = -rh; a <= rh; a++) for (let b = -rh; b <= rh; b++) {
        const r = Math.hypot(a * s, b * s, y);
        const q = r / h;
        if (q >= 1) continue;
        sum += shape(q);
        if (r > 0) dsum += dshape(q) * (-y / r) / h;
      }
    }
    tab[2 * k] = Math.max(1 - sum / S0, 0);
    tab[2 * k + 1] = -dsum / S0;
  }
  tab[2 * (FILL_N - 1)] = 0; tab[2 * (FILL_N - 1) + 1] = 0;
  return { S0, g2, nint, nh, tab };
}

// ------------------------------------------------------------------------------------------- simulation

export class Sim {
  constructor(device, source, nTarget, opts = {}) {
    this.device = device;
    this.opts = { ...DEFAULTS, ...opts };
    const L = (this.L = lattice(nTarget));
    const s = (this.s = L.s), n = (this.n = L.n);
    const h = (this.h = this.opts.hSpacings * s);
    const rs = (this.rs = h + SKIN * s);
    const K = (this.K = KERNELS[this.opts.kernel]);
    const sums = (this.sums = latticeSums(s, h, rs, this.opts.wallFill, K));
    this.sigma = K.sigma(h);
    this.rho0 = this.sigma * sums.S0;
    this.mass = 1000 / this.rho0;
    this.gradC = K.gScale(h);
    this.norm2 = sums.g2 * (this.gradC / this.rho0) ** 2;
    this.gcell = rs * 1.0001;
    this.gnx = Math.ceil(TANK.W / this.gcell) + 2;
    this.gny = Math.ceil(GRID_TOP / this.gcell) + 2;
    this.gnz = Math.ceil(TANK.D / this.gcell) + 2;
    this.cells = this.gnx * this.gny * this.gnz;
    this.pwg = cdiv(n, 256);
    this.nxz = HF_NX * HF_NZ;
    const take = (d, list) => {
      let cur = 0;
      for (const [name, size] of list) { d[name] = cur; cur += Math.max(Math.floor(size), 1); cur = (cur + 3) & ~3; }
      return cur;
    };
    const io = (this.io = {}), fo = (this.fo = {});
    this.iWords = take(io, [["cellof", n], ["rank", n], ["nbcnt", n], ["nb", CAP * n], ["gstart", this.cells],
      ["gbsum", 4096], ["step", 4]]);
    this.fWords = take(fo, [["lambda", n], ["dens", n], ["part", 6 * this.pwg], ["ex", EXN], ["fill", 2 * FILL_N],
      ["bodies", NBODY * BSTRIDE], ["bulk", n], ["kap", n]]);
    this.aWords = this.cells + 16 + 6 * NBODY;
    const d = device, ST = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const buf = (size, usage = ST) => d.createBuffer({ size: Math.max(256, Math.ceil(size / 256) * 256), usage });
    this.ubuf = buf(4 * 76, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    this.bufs = { PS: buf(8 * 16 * n), I: buf(4 * this.iWords), A: buf(4 * this.aWords), F: buf(4 * this.fWords),
      HFA: buf(4 * 4 * this.nxz), HF: buf(16 * 6 * this.nxz) };
    const C = GPUShaderStage.COMPUTE;
    this.bgl = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: C, buffer: { type: "uniform" } },
      ...[1, 2, 3, 4, 5, 6].map((binding) => ({ binding, visibility: C, buffer: { type: "storage" } }))] });
    const b = this.bufs;
    this.bindGroup = d.createBindGroup({ layout: this.bgl, entries: [this.ubuf, b.PS, b.I, b.A, b.F, b.HFA, b.HF]
      .map((buffer, binding) => ({ binding, resource: { buffer } })) });
    this.layout = d.createPipelineLayout({ bindGroupLayouts: [this.bgl] });
    this.module = d.createShaderModule({ code: source });
    this.bodySlot = 0;
    this.pokeFrames = 0;
    this.setSolver();
    this.reset();
  }

  // solver settings (any DEFAULTS key); takes effect on the next frame
  setSolver(opts = {}) {
    Object.assign(this.opts, opts);
    const o = this.opts, s = this.s, h = this.h, n = this.n;
    const dt = 1 / (60 * o.substeps);
    this.dt = dt;
    const u = new Uint32Array(76), f = new Float32Array(u.buffer);
    const df = o.solver === "dfsph";
    const io = this.io, fo = this.fo;
    const nint = this.sums.nint;
    this.bulkThr = o.bulkDens;
    u.set([n, CAP, this.gnx, this.gny, this.gnz, this.cells, this.pwg, this.cells,
      io.cellof, io.rank, io.nbcnt, io.nb, io.gstart, io.gbsum, io.step, this.cells + 16,
      fo.lambda, fo.dens, fo.part, fo.ex, fo.fill, fo.bodies, FILL_N, fo.bulk]);
    f.set([this.gcell, dt, 1 / dt, o.gravity,
      h, 1 / h, this.rs * this.rs, this.sigma,
      this.gradC, 1 / this.rho0, o.relaxation * this.norm2, df ? o.dfOmega : o.omega,
      TANK.W, TANK.D, o.wallR * s, this.mass,
      o.xsph, o.maxMove * s, o.maxSpeed, o.scorr / this.norm2,
      1 / this.K.shape(o.scorrDq), s, 1 / n, (0.5 * SKIN * s) ** 2,
      o.foamV0, 1 / (o.foamV1 - o.foamV0), Math.exp(-dt / o.foamTau), this.bulkThr,
      h * h, TANK.H0 / 2, o.linDrag, o.angDrag], 24);
    const cx = TANK.W / HF_NX, cz = TANK.D / HF_NZ;
    const sigmaCells = (o.blur * s) / cx;
    u.set([HF_NX, HF_NZ, Math.ceil(2.5 * sigmaCells), fo.kap], 56);
    f.set([cx, cz, 0.95 * s, sigmaCells, GRID_TOP, 1 / 1.33, 5.0, o.bilateral, o.dfGamma, o.dfDivDens, 1 / this.sums.nh, o.wallMirror,
      o.images, o.dfProject, o.dfWarmGate, 0], 60);
    this.device.queue.writeBuffer(this.ubuf, 0, u);
  }

  async compile() {
    const info = await this.module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === "error");
    if (errors.length) throw new Error(errors.map((m) => `pbf3d.wgsl ${m.lineNum}:${m.linePos} ${m.message}`).join("\n"));
    const list = { poke: "k_poke", bpredict: "k_body_predict", clear: "k_clear_cells", predict: "k_predict",
      scan: "k_scan_blocks", top: "k_scan_top", scatter: "k_scatter", unscratch: "k_unscratch",
      neighbours: "k_neighbours", viscous: "k_viscous", commit: "k_commit_v", bresolve: "k_body_resolve",
      stats_part: "k_stats_part", stats_total: "k_stats_total", hf_clear: "k_hf_clear", hf_splat: "k_hf_splat",
      hf_bx: "k_hf_blur_x", hf_bz: "k_hf_blur_z", hf_grad: "k_hf_grad", hf_caustic: "k_hf_caustic",
      ripple_kick: "k_ripple_kick", ripple_step: "k_ripple_step", ripple_swap: "k_ripple_swap",
      hf_stats: "k_hf_stats" };
    for (const c of [2, 3]) Object.assign(list, { [`lambda${c}`]: ["k_lambda", { CUR: c }],
      [`delta${c}`]: ["k_delta", { CUR: c }], [`velocity${c}`]: ["k_velocity", { CUR: c }] });
    Object.assign(list, { df_begin: "k_df_begin", df_prepare: "k_df_prepare", df_gravity: "k_df_gravity",
      df_move: "k_df_move", measure_dens: "k_measure_dens" });
    for (const m of [0, 1]) Object.assign(list, { [`df_warm${m}`]: ["k_df_warm", { MODE: m }],
      [`df_rate${m}`]: ["k_df_rate", { MODE: m }], [`df_apply${m}`]: ["k_df_apply", { MODE: m }] });
    this.pipelines = {};
    await Promise.all(Object.entries(list).map(([key, e]) => {
      const [entryPoint, constants] = Array.isArray(e) ? e : [e, {}];
      return this.device.createComputePipelineAsync({ layout: this.layout,
        compute: { module: this.module, entryPoint, constants: { ...constants, KERNEL: this.K.id } } })
        .then((p) => { this.pipelines[key] = p; });
    }));
    return this;
  }

  // the dispatch list of one 60 Hz frame
  plan() {
    const pw = this.pwg, o = this.opts, cells = this.cells, m = cdiv(this.nxz, 256);
    const ops = [];
    if (this.pokeFrames > 0) { ops.push(["poke", pw]); this.pokeFrames--; }
    for (let k = 0; k < o.substeps && o.solver === "dfsph"; k++) {
      ops.push(["bpredict", 1], ["clear", cdiv(cells, 256)], ["df_begin", pw], ["scan", cdiv(cells, 4096)], ["top", 1],
        ["scatter", pw], ["unscratch", pw], ["neighbours", pw], ["df_prepare", pw]);
      for (const [m, iters] of [[1, o.divIterations], [0, o.iterations]]) {
        if (m === 0) ops.push(["df_gravity", pw]);
        ops.push([`df_warm${m}`, pw], [`df_apply${m}`, pw]);
        for (let it = 0; it < iters; it++) ops.push([`df_rate${m}`, pw], [`df_apply${m}`, pw]);
      }
      ops.push(["df_move", pw], ["viscous", pw], ["commit", pw], ["bresolve", 1]);
    }
    for (let k = 0; k < o.substeps && o.solver !== "dfsph"; k++) {
      ops.push(["bpredict", 1], ["clear", cdiv(cells, 256)], ["predict", pw], ["scan", cdiv(cells, 4096)], ["top", 1],
        ["scatter", pw], ["unscratch", pw], ["neighbours", pw]);
      let cur = 2;
      for (let it = 0; it < o.iterations; it++) { ops.push([`lambda${cur}`, pw], [`delta${cur}`, pw]); cur = 5 - cur; }
      ops.push([`velocity${cur}`, pw], ["viscous", pw], ["commit", pw], ["bresolve", 1]);
    }
    ops.push(["stats_part", pw], ["stats_total", 1], ["hf_clear", cdiv(4 * this.nxz, 256)], ["hf_splat", pw],
      ["hf_bx", m], ["hf_bz", m]);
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

  // Diagnostics (console / tests only, never per frame): read back the particle buffer after every stage of one frame
  // and return the energy per unit mass, E = sum(|u|^2 / 2 + g y), at each stage. In-flight stages use the velocity
  // the solver would commit if it stopped there, u = (x* - x) / dt with y = x*.y; committed stages use v and x.
  async probeFrame() {
    const n = this.n, d = this.device, bytes = 128 * n, dt = this.dt, g = this.opts.gravity;
    const snaps = [], enc = d.createCommandEncoder();
    const take = (label, mode, seg) => {
      const b = d.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      enc.copyBufferToBuffer(this.bufs.PS, 0, b, 0, bytes);
      snaps.push({ label, mode, seg, b });
    };
    take("start", "state", 1);
    let sub = 0, it = 0;
    for (const [key, groups] of this.plan()) {
      const pass = enc.beginComputePass();
      pass.setBindGroup(0, this.bindGroup);
      pass.setPipeline(this.pipelines[key]);
      pass.dispatchWorkgroups(groups);
      pass.end();
      if (key === "predict") { take(`s${sub} predict (+gravity, speed cap, glass)`, "flight", 2); it = 0; }
      else if (key.startsWith("delta")) { const cur = +key.slice(5); take(`s${sub} iteration ${it++}`, "flight", 5 - cur); }
      else if (key.startsWith("velocity")) take(`s${sub} velocity update`, "state", 1);
      else if (key === "viscous") take(`s${sub} XSPH`, "state", 7);
      else if (key === "commit") take(`s${sub} commit`, "state", 1);
      else if (key.startsWith("df_apply")) take(`s${sub} ${key === "df_apply1" ? "divergence" : "density"} pass`, "state", 1);
      else if (key === "df_gravity") take(`s${sub} gravity`, "state", 1);
      else if (key === "df_move") take(`s${sub} move (+speed cap, glass)`, "state", 1);
      else if (key === "bresolve") sub++;
    }
    d.queue.submit([enc.finish()]);
    const rows = [];
    let prev = null;
    for (const sn of snaps) {
      await sn.b.mapAsync(GPUMapMode.READ);
      const a = new Float32Array(sn.b.getMappedRange());
      let ke = 0, pe = 0;
      for (let i = 0; i < n; i++) {
        const x = 4 * i, o = 4 * (sn.seg * n + i);
        let ux, uy, uz, y;
        if (sn.mode === "flight") {
          ux = (a[o] - a[x]) / dt; uy = (a[o + 1] - a[x + 1]) / dt; uz = (a[o + 2] - a[x + 2]) / dt; y = a[o + 1];
        } else { ux = a[o]; uy = a[o + 1]; uz = a[o + 2]; y = a[x + 1]; }
        ke += 0.5 * (ux * ux + uy * uy + uz * uz);
        pe += g * y;
      }
      sn.b.unmap();
      sn.b.destroy();
      const row = { stage: sn.label, ke: ke / n, pe: pe / n, e: (ke + pe) / n };
      row.dE = prev ? row.e - prev.e : 0;
      rows.push(row);
      prev = row;
    }
    return rows;
  }

  // Diagnostics: true compression of the committed positions (density ratio incl. glass fill): mean over the lower
  // half of the water and the 99th percentile of all particles
  async measureDensity() {
    const n = this.n, d = this.device;
    const b = d.createBuffer({ size: 4 * n, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const bx = d.createBuffer({ size: 16 * n, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setBindGroup(0, this.bindGroup);
    pass.setPipeline(this.pipelines.measure_dens);
    pass.dispatchWorkgroups(this.pwg);
    pass.end();
    enc.copyBufferToBuffer(this.bufs.F, 4 * this.fo.dens, b, 0, 4 * n);
    enc.copyBufferToBuffer(this.bufs.PS, 0, bx, 0, 16 * n);
    d.queue.submit([enc.finish()]);
    await Promise.all([b.mapAsync(GPUMapMode.READ), bx.mapAsync(GPUMapMode.READ)]);
    const rho = new Float32Array(b.getMappedRange()).slice(), x = new Float32Array(bx.getMappedRange());
    const half = (this.L.ny * this.s) / 2;
    let sum = 0, cnt = 0;
    for (let i = 0; i < n; i++) if (x[4 * i + 1] < half) { sum += rho[i]; cnt++; }
    b.unmap(); bx.unmap(); b.destroy(); bx.destroy();
    const sorted = rho.sort();
    return { meanLower: sum / cnt, p99: sorted[Math.floor(0.99 * n)], max: sorted[n - 1] };
  }

  // Diagnostics: the solver-limit counters (attractive lambdas, move caps, speed caps, hard glass clamps) since the
  // last call, cleared
  async counters() {
    const d = this.device, base = 4 * (this.cells + 4);
    const b = d.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.bufs.A, base, b, 0, 16);
    d.queue.submit([enc.finish()]);
    d.queue.writeBuffer(this.bufs.A, base, new Int32Array(4));
    await b.mapAsync(GPUMapMode.READ);
    const [attract, moveCap, speedCap, clamp] = new Int32Array(b.getMappedRange().slice(0));
    b.unmap(); b.destroy();
    return { attract, moveCap, speedCap, clamp };
  }

  // Diagnostics: the particle surface height at both ends (x < 6 cm and x > W - 6 cm), from twice the mean particle
  // height of each end column; the first slosh mode's end amplitude from the centre of mass, a = -dx_cm pi^2 H / (2 W)
  // (surface a cos(pi x / W) over depth H); and the mean energy per unit mass
  async probeEnds() {
    const n = this.n, d = this.device, g = this.opts.gravity;
    const b = d.createBuffer({ size: 32 * n, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.bufs.PS, 0, b, 0, 32 * n);
    d.queue.submit([enc.finish()]);
    await b.mapAsync(GPUMapMode.READ);
    const a = new Float32Array(b.getMappedRange());
    let l = 0, nl = 0, r = 0, nr = 0, e = 0, xs = 0;
    for (let i = 0; i < n; i++) {
      const x = a[4 * i], y = a[4 * i + 1], o = 4 * (n + i);
      xs += x;
      if (x < 0.06) { l += y; nl++; } else if (x > TANK.W - 0.06) { r += y; nr++; }
      e += 0.5 * (a[o] ** 2 + a[o + 1] ** 2 + a[o + 2] ** 2) + g * y;
    }
    b.unmap();
    b.destroy();
    const depth = this.L.ny * this.s;
    return { left: (2 * l) / nl, right: (2 * r) / nr, e: e / n,
      mode1: (-(xs / n - TANK.W / 2) * Math.PI ** 2 * depth) / (2 * TANK.W) };
  }

  // the rest lattice (tiny jitter), zero velocity, no bodies, counters cleared
  reset() {
    const { nx, ny, nz, n, s } = this.L;
    const sx = TANK.W / nx, sz = TANK.D / nz;
    const x = new Float32Array(4 * n), z = new Float32Array(28 * n);
    let seed = 12345;
    const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296 - 0.5; };
    let i = 0;
    for (let c = 0; c < nz; c++) for (let b = 0; b < ny; b++) for (let a = 0; a < nx; a++) {
      const j = this.opts.jitter * s;
      x[4 * i] = (a + 0.5) * sx + j * rnd();
      x[4 * i + 1] = (b + 0.5) * s + j * rnd();
      x[4 * i + 2] = (c + 0.5) * sz + j * rnd();
      i++;
    }
    const q = this.device.queue, ps = this.bufs.PS;
    q.writeBuffer(ps, 0, x);
    q.writeBuffer(ps, 16 * n, z);
    const F = new Float32Array(this.fWords);
    F.set(this.sums.tab, this.fo.fill);
    q.writeBuffer(this.bufs.F, 0, F);
    q.writeBuffer(this.bufs.A, 0, new Int32Array(this.aWords));
    q.writeBuffer(this.bufs.I, 4 * this.io.step, new Uint32Array(4));
    q.writeBuffer(this.bufs.HF, 16 * 5 * this.nxz, new Float32Array(4 * this.nxz));   // ripple layer at rest
    this.bodySlot = 0;
    this.bodies = [];
  }

  // push the water in a ball of radius R around c toward speed along dir plus an outward burst (m/s), for `frames`
  poke(c, R, dir, speed, burst, frames = 1) {
    this.device.queue.writeBuffer(this.bufs.F, 4 * (this.fo.ex + EX.POKE),
      new Float32Array([c[0], c[1], c[2], R, dir[0], dir[1], dir[2], speed, burst]));
    this.pokeFrames = frames;
  }

  // kick the render-only ripple layer: a smooth dent of `depth` (m) and radius R around (x, z), next frame
  ripple(x, z, R, depth) {
    this.device.queue.writeBuffer(this.bufs.F, 4 * (this.fo.ex + EX.RIPPLE), new Float32Array([x, z, R, depth]));
    this.rippleKick = true;
  }

  // drop a rigid body: kind "ball" (floats high), "crate" (floats low, tilts), "stone" (sinks)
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
      const I = (kind === "ball" ? 2 / 3 : 2 / 5) * m * r * r;   // the ball is a hollow shell
      ii = [1 / I, 1 / I, 1 / I];
    } else {
      he = spec.he;
      m = spec.rho * 8 * he[0] * he[1] * he[2];
      r = Math.hypot(...he);
      ii = [3 / (m * (he[1] ** 2 + he[2] ** 2)), 3 / (m * (he[0] ** 2 + he[2] ** 2)), 3 / (m * (he[0] ** 2 + he[1] ** 2))];
    }
    // a slight random tilt so a crate does not land perfectly flat
    const ax = (Math.random() - 0.5) * 0.5, az = (Math.random() - 0.5) * 0.5;
    const qx = Math.sin(ax / 2), qz = Math.sin(az / 2), qw = Math.cos(ax / 2) * Math.cos(az / 2);
    const qn = Math.hypot(qx, qz, qw);
    const q = [qx / qn, 0, qz / qn, qw / qn];
    const B = new Float32Array(BSTRIDE);
    const cx = Math.min(Math.max(x, r + 0.01), TANK.W - r - 0.01), cz = Math.min(Math.max(z, r + 0.01), TANK.D - r - 0.01);
    B.set([cx, y, cz, spec.type, 0, -0.2, 0, 1 / m, ...q, 0, 0, 0, r, ...he, spec.k, ...ii, 0, cx, y, cz, 0, ...q]);
    const slot = this.bodySlot % NBODY;
    this.bodySlot++;
    this.device.queue.writeBuffer(this.bufs.F, 4 * (this.fo.bodies + BSTRIDE * slot), B);
    this.bodies[slot] = { kind, m, r };
    return slot;
  }

  destroy() {
    for (const b of Object.values(this.bufs)) b.destroy();
    this.ubuf.destroy();
  }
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
    if (errors.length) throw new Error(errors.map((m) => `tank3d_render.wgsl ${m.lineNum}:${m.linePos} ${m.message}`).join("\n"));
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
    f.set([HF_NX, HF_NZ, TANK.W / HF_NX, TANK.D / HF_NZ, 0, BAR_GLOSS, TANK.H0, s], 68);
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

  // world ray through a canvas pixel (CSS px)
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
  const [simSrc, renderSrc] = await Promise.all(["shaders/pbf3d.wgsl", "shaders/tank3d_render.wgsl"]
    .map((p) => fetch(p, { cache: "no-cache" }).then((r) => r.text())));
  const canvas = $("view");
  const renderer = await new Renderer(device, canvas, renderSrc, navigator.gpu.getPreferredCanvasFormat()).compile();
  if (params.has("scale")) renderer.scale = Math.max(0.25, Math.min(1, +params.get("scale")));

  let sim = null;
  const sizes = [20000, 35000, 50000];
  let nTarget = sizes.includes(+params.get("n")) ? +params.get("n") : 35000;
  const timings = { sim: new Stats(), render: new Stats(), frame: new Stats(), simAll: new Stats(2000), renderAll: new Stats(2000), frameAll: new Stats(2000) };
  let latest = null;   // last stats readback
  let simFrames = 0, paused = false, driving = false;

  async function build(n) {
    $("status").textContent = `building ${n.toLocaleString()} particles...`;
    const old = sim;
    sim = await new Sim(device, simSrc, n, readOpts()).compile();
    renderer.bindSim(sim);
    old?.destroy();
    for (const t of Object.values(timings)) t.clear();
    latest = null;
    simFrames = 0;
    $("status").textContent = "";
    $("s-n").textContent = sim.n.toLocaleString();
    $("s-res").textContent = `${(sim.s * 1000).toFixed(1)} mm`;
  }
  function readOpts() {
    const o = {};
    for (const k of ["substeps", "iterations"]) if (params.has(k)) o[k] = +params.get(k);
    for (const k of ["omega", "xsph", "scorr", "relaxation", "bilateral", "maxMove", "blur", "hSpacings",
      "divIterations", "dfOmega", "dfGamma", "dfDivDens", "images", "dfProject", "dfWarmGate",
      "wallMirror", "wallR"]) {
      if (params.has(k)) o[k] = +params.get(k);
    }
    for (const k of ["solver", "wallFill", "kernel"]) if (params.has(k)) o[k] = params.get(k);
    return o;
  }

  // timestamps: 0/1 sim compute pass, 2/3 render passes
  let qs = null, qResolve = null, qRead = null, qBusy = false;
  if (hasTs) {
    qs = device.createQuerySet({ type: "timestamp", count: 4 });
    qResolve = device.createBuffer({ size: 32, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    qRead = device.createBuffer({ size: 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  }
  const statRead = device.createBuffer({ size: 4 * (EXN + NBODY * BSTRIDE + 4), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  let statBusy = false, statAge = 0;

  // camera
  const cam = { yaw: 0.0, pitch: 0.32, dist: 1.62, target: [TANK.W / 2, 0.17, TANK.D / 2], fovy: (36 * Math.PI) / 180, eye: [0, 0, 0] };
  const updateCam = () => {
    cam.pitch = Math.min(Math.max(cam.pitch, -0.12), 1.35);
    cam.dist = Math.min(Math.max(cam.dist, 0.75), 3.2);
    const cp = Math.cos(cam.pitch);
    cam.eye = [cam.target[0] + cam.dist * cp * Math.sin(cam.yaw), cam.target[1] + cam.dist * Math.sin(cam.pitch),
      cam.target[2] + cam.dist * cp * Math.cos(cam.yaw)];
  };
  updateCam();

  // tools
  let tool = "poke";
  for (const b of document.querySelectorAll("[data-tool]")) b.addEventListener("click", () => {
    tool = b.dataset.tool;
    for (const o of document.querySelectorAll("[data-tool]")) o.setAttribute("aria-pressed", String(o === b));
  });
  const surfaceY = () => (latest ? latest.hmean : sim.L.ny * sim.s);
  function act(cx, cy, kind = tool) {
    const { o, d } = renderer.ray(cx, cy);
    const y = surfaceY();
    if (Math.abs(d[1]) < 1e-4) return;
    let t = (y - o[1]) / d[1];
    let p = [o[0] + d[0] * t, y, o[2] + d[2] * t];
    if (t < 0 || p[0] < 0 || p[0] > TANK.W || p[2] < 0 || p[2] > TANK.D) {
      // looking through the front pane below the surface: use the point on the front glass
      t = (TANK.D - o[2]) / d[2];
      const q = [o[0] + d[0] * t, o[1] + d[1] * t, TANK.D];
      if (t < 0 || q[0] < 0 || q[0] > TANK.W || q[1] < 0 || q[1] > y) return;
      p = [q[0], y, TANK.D * 0.5];
    }
    api.act(kind, p[0], p[2]);
  }
  const api = {
    act(kind, x, z) {
      const y = surfaceY();
      if (kind === "poke") { sim.poke([x, y, z], 0.045, [0, -1, 0], 0.35, 0.0, 5); sim.ripple(x, z, 0.02, 0.006); }   // a fingertip pressed ~1 cm in
      else if (kind === "splash") { sim.poke([x, y - 0.02, z], 0.08, [0, -1, 0], 0.3, 3.2, 3); sim.ripple(x, z, 0.045, 0.012); }   // a hand slapped in: water thrown up and out
      else sim.drop(kind, x, y + 0.13, z);
    },
    stats: () => latest,
    timings: () => ({ sim_ms_mean: timings.simAll.mean(), sim_ms_p95: timings.simAll.p95(), render_ms_mean: timings.renderAll.mean(),
      render_ms_p95: timings.renderAll.p95(), frame_ms_mean: timings.frameAll.mean(), frame_ms_p95: timings.frameAll.p95(),
      samples: timings.frameAll.v.length }),
    clearTimings() { for (const t of Object.values(timings)) t.clear(); },
    reset: async (n) => { if (n && n !== sim.n) { nTarget = n; await build(n); } else { sim.reset(); simFrames = 0; } },
    camera(yaw, pitch, dist) { if (yaw !== undefined) cam.yaw = yaw; if (pitch !== undefined) cam.pitch = pitch; if (dist !== undefined) cam.dist = dist; updateCam(); },
    view(mode) { renderer.debug = mode; },
    chrome(on) { for (const el of document.querySelectorAll(".panel, .hint")) el.style.display = on ? "" : "none"; },
    get sim() { return sim; },
    pause(p) { paused = p; },
    // advance `frames` 60 Hz frames back to back (sim + render each, paced by onSubmittedWorkDone, not by the
    // display), with per-frame GPU timestamps: a measurement driver that works even in a hidden tab
    async run(frames, opts = {}) {
      const render = opts.render !== false;
      driving = true;
      const per = [], wall = [];
      const N = Math.min(frames, 4096);
      const rq = hasTs ? device.createQuerySet({ type: "timestamp", count: 4 * 64 }) : null;
      const rb = hasTs ? device.createBuffer({ size: 8 * 4 * 64, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }) : null;
      const rr = hasTs ? device.createBuffer({ size: 8 * 4 * 64, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }) : null;
      try {
        for (let f0 = 0; f0 < frames; f0 += 64) {
          const k = Math.min(64, frames - f0);
          for (let j = 0; j < k; j++) {
            const t0 = performance.now();
            if (opts.each) opts.each(f0 + j);
            renderer.resize();
            renderer.writeUniforms(cam);
            const enc = device.createCommandEncoder();
            sim.encode(enc, rq ? { querySet: rq, beginningOfPassWriteIndex: 4 * j, endOfPassWriteIndex: 4 * j + 1 } : null);
            if (render) renderer.encode(enc, rq ? { querySet: rq, begin: 4 * j + 2, end: 4 * j + 3 } : null);
            device.queue.submit([enc.finish()]);
            await device.queue.onSubmittedWorkDone();
            wall.push(performance.now() - t0);
            simFrames++;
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
    async snapshot() {   // stats read back now (not waiting for the display loop)
      const rb = device.createBuffer({ size: statRead.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(sim.bufs.F, 4 * sim.fo.ex, rb, 0, 4 * EXN);
      enc.copyBufferToBuffer(sim.bufs.F, 4 * sim.fo.bodies, rb, 4 * EXN, 4 * NBODY * BSTRIDE);
      enc.copyBufferToBuffer(sim.bufs.I, 4 * sim.io.step, rb, 4 * (EXN + NBODY * BSTRIDE), 16);
      device.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const out = parseStats(rb.getMappedRange().slice(0));
      rb.destroy();
      latest = out;
      return out;
    },
  };
  window.tank = api;

  // pointer: drag orbits (right button / shift pans), a click without a drag acts with the current tool
  let down = null;
  canvas.addEventListener("pointerdown", (e) => { down = { x: e.clientX, y: e.clientY, moved: 0, b: e.button, shift: e.shiftKey }; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", (e) => {
    if (!down) return;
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

  $("reset").addEventListener("click", () => { sim.reset(); simFrames = 0; });
  $("count").value = String(nTarget);
  $("count").addEventListener("change", async (e) => { nTarget = +e.target.value; await build(nTarget); });
  $("viewmode").addEventListener("change", (e) => { renderer.debug = +e.target.value; });
  addEventListener("keydown", (e) => {
    if (e.target.tagName === "SELECT") return;
    if (e.code === "Space") { paused = !paused; e.preventDefault(); }
    if (e.key === "r" || e.key === "R") { sim.reset(); simFrames = 0; }
    if (e.key === "h" || e.key === "H") { const hide = !document.body.classList.toggle("bare"); api.chrome(hide); }
  });

  await build(nTarget);

  // frame loop: fixed 60 Hz simulation steps (at most 2 per display frame), one render per display frame
  let last = performance.now(), acc = 0, fpsT = last, fpsN = 0, fps = 0;
  const frame = (now) => {
    const dtMs = now - last;
    last = now;
    timings.frame.push(dtMs); timings.frameAll.push(dtMs);
    fpsN++;
    if (now - fpsT > 500) { fps = (fpsN * 1000) / (now - fpsT); fpsT = now; fpsN = 0; }
    acc = Math.min(acc + dtMs / 1000, 2 / 60);
    renderer.resize();
    renderer.writeUniforms(cam);
    const enc = device.createCommandEncoder();
    let stepped = 0;
    while (!paused && !driving && acc >= 1 / 60 - 1e-4 && stepped < 2) {
      sim.encode(enc, qs && stepped === 0 ? { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } : null);
      acc -= 1 / 60; stepped++; simFrames++;
    }
    if (paused) acc = 0;
    renderer.encode(enc, qs ? { querySet: qs, begin: 2, end: 3 } : null);
    const doTs = qs && !qBusy;
    if (doTs) { enc.resolveQuerySet(qs, 0, 4, qResolve, 0); enc.copyBufferToBuffer(qResolve, 0, qRead, 0, 32); }
    statAge++;
    const doStats = !statBusy && statAge >= 8;
    if (doStats) {
      enc.copyBufferToBuffer(sim.bufs.F, 4 * sim.fo.ex, statRead, 0, 4 * EXN);
      enc.copyBufferToBuffer(sim.bufs.F, 4 * sim.fo.bodies, statRead, 4 * EXN, 4 * NBODY * BSTRIDE);
      enc.copyBufferToBuffer(sim.bufs.I, 4 * sim.io.step, statRead, 4 * (EXN + NBODY * BSTRIDE), 16);
    }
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
    requestAnimationFrame(frame);
  };
  function parseStats(buf) {
    const f = new Float32Array(buf, 0, EXN), bf = new Float32Array(buf, 4 * EXN, NBODY * BSTRIDE);
    const step = new Uint32Array(buf, 4 * (EXN + NBODY * BSTRIDE), 1)[0];
    const Hu = sim.n / (sim.rho0 * TANK.W * TANK.D);
    const bodies = [];
    for (let b = 0; b < NBODY; b++) {
      const o = b * BSTRIDE;
      if (bf[o + 3] < 0.5) continue;
      bodies.push({ slot: b, kind: sim.bodies[b]?.kind, x: bf[o], y: bf[o + 1], z: bf[o + 2], vx: bf[o + 4], vy: bf[o + 5], vz: bf[o + 6],
        q: [bf[o + 8], bf[o + 9], bf[o + 10], bf[o + 11]], w: [bf[o + 12], bf[o + 13], bf[o + 14]] });
    }
    return { t: step * sim.dt, step, rms: Math.sqrt(2 * f[EX.KE]), vmax: f[EX.VMAX], meanY: f[EX.MY],
      compression: 1 - f[EX.MY] / (Hu / 2), dens: f[EX.DENS], spray: f[EX.SPRAY], over: f[EX.OVER], maxnb: f[EX.MAXNB],
      skin: f[EX.SKIN], pinch: f[EX.PINCH], overTotal: f[EX.OVER_T], skinTotal: f[EX.SKIN_T], hrms: f[EX.HRMS],
      hmin: f[EX.HMIN], hmax: f[EX.HMAX], hmean: f[EX.HMEAN], foam: f[EX.FOAM], slope: f[EX.HSLOPE], bodies, n: sim.n };
  }
  const fmt = (v, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : "–");
  function hud() {
    const s = latest;
    $("s-sim").textContent = `${fmt(timings.sim.mean())} / ${fmt(timings.sim.p95())}`;
    $("s-render").textContent = `${fmt(timings.render.mean())} / ${fmt(timings.render.p95())}`;
    $("s-frame").textContent = fmt(timings.frame.p95(), 1);
    if (!s) return;
    $("s-nb").textContent = `${s.maxnb.toFixed(0)} / ${CAP}`;
    $("s-over").textContent = `${s.over.toFixed(0)} (total ${s.overTotal.toFixed(0)})`;
    $("s-over").classList.toggle("warn", s.overTotal > 0);
    $("s-skin").textContent = `${s.skin.toFixed(0)} (total ${s.skinTotal.toFixed(0)})`;
    $("s-rms").textContent = `${(s.rms * 1000).toFixed(1)} mm/s`;
    $("s-h").textContent = `${(s.hmean * 1000).toFixed(1)} mm`;
    $("s-comp").textContent = `${(s.compression * 100).toFixed(2)} %`;
    $("s-t").textContent = `${s.t.toFixed(1)} s`;
  }
  requestAnimationFrame(frame);
}

main().catch((e) => {
  console.error(e);
  $("fallback-title").textContent = "Could not start";
  $("fallback-detail").textContent = String(e.message || e);
  $("fallback").hidden = false;
});
