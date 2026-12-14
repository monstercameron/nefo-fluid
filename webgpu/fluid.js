// Browser host for the WGSL engine (shaders/fluid.wgsl). Mirrors native.py step for step: same WGSL text (behind an
// `enable subgroups;` header when subgroups are used), same buffer layout, same dispatch list.

const MAXN = 64;
const TILE_CAP = 1024;
const WIDTH = 96;

export const DAMBREAK = {
  tank_width: 1.6, blocks: [[0.0, 0.0, 0.4, 0.8, 0.0, 0.0]], spacing: 0.0133, dt: 1 / 200,
  stiffness_ratio: 3.0e3, wall_ratio: 1.0e3, viscosity: 0.0, jitter: 0.05,
};

// engine/bench_engine.py scene_for: ~particles in the dam-break block at hz, physical stiffness kept
export function sceneFor(particles, hz) {
  const s = { ...DAMBREAK, spacing: Math.sqrt(0.4 * 0.8 / particles) };
  const factor = (s.dt * hz) ** -2;
  return { ...s, dt: 1 / hz, stiffness_ratio: s.stiffness_ratio * factor, wall_ratio: s.wall_ratio * factor };
}

function pyRound(v) {   // Python round (banker's) for the lattice counts
  const f = Math.floor(v), d = v - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

function mulberry32(seed) {
  return () => {
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// jittered lattice like Scene.initial_state (own RNG, not torch's)
export function initialState(scene, seed = 0) {
  const s = scene.spacing, f = Math.fround;
  const xs = [], vs = [];
  for (const [x0, y0, w, h, vx, vy] of scene.blocks) {
    const nx = Math.max(1, pyRound(w / s)), ny = Math.max(1, pyRound(h / s));
    for (let a = 0; a < nx; a++) for (let b = 0; b < ny; b++) {
      xs.push(f(x0 + f((a + 0.5) * f(s))), f(y0 + f((b + 0.5) * f(s))));
      vs.push(vx, vy);
    }
  }
  const x = new Float32Array(xs), v = new Float32Array(vs);
  const rnd = mulberry32(seed + 1);
  for (let i = 0; i < x.length; i++) {
    if (scene.jitter > 0) x[i] += (rnd() - 0.5) * 2 * scene.jitter * s;
    if (i % 2 === 0) x[i] = Math.min(Math.max(x[i], 0.5 * s), scene.tank_width - 0.5 * s);
  }
  return { x, v };
}

function latticeRestDensity(spacing, h) {
  const reach = Math.ceil(h / spacing) + 1;
  let sum = 0;
  for (let a = -reach; a <= reach; a++) for (let b = -reach; b <= reach; b++) {
    const gx = a * spacing, gy = b * spacing;
    const q = Math.sqrt(Math.max(gx * gx + gy * gy, 0) + 1e-30) / h;
    const t = Math.max(1 - q, 0);
    sum += 7 / (Math.PI * h * h) * t ** 4 * (1 + 4 * q);
  }
  return sum;
}

export function paramsFields(source) {
  const body = source.match(/struct Params \{([\s\S]*?)\n\}/)[1];
  const fields = [];
  for (const m of body.matchAll(/^\s*(\w+):\s*(.+?),\s*(?:\/\/.*)?$/gm)) {
    const arr = m[2].match(/array<vec4<u32>,\s*(\d+)>/);
    fields.push([m[1], m[2].includes("u32") ? "u32" : "f32", arr ? +arr[1] : 1]);
  }
  return fields;
}

export const PIPELINES = {
  clear_cells: ["k_clear_cells", {}], count_x: ["k_cell_count", { USE_X: 1 }], count_c: ["k_cell_count", { USE_X: 0 }],
  scan_cells: ["k_scan_blocks", { SCAN: 0 }], top_cells: ["k_scan_top", { SCAN: 0 }],
  scan_coarse: ["k_scan_blocks", { SCAN: 1 }], top_coarse: ["k_scan_top", { SCAN: 1 }],
  scatter_x: ["k_scatter", { USE_X: 1 }], scatter_c: ["k_scatter", { USE_X: 0 }],
  reorder: ["k_reorder_gather", {}], prepare: ["k_prepare", {}],
  neighbours: ["k_neighbours", { VIS: 0 }], neighbours_vis: ["k_neighbours", { VIS: 1 }],
  gradient: ["k_gradient", {}], gstats: ["k_gstats", {}], encode: ["k_encode", {}], members: ["k_members", {}],
  block_fine: ["k_block_fine", {}],
  coarse_pre0: ["k_coarse_pre", { LVL: 0 }], coarse_pre1: ["k_coarse_pre", { LVL: 1 }], coarse_pre2: ["k_coarse_pre", { LVL: 2 }],
  coarse_block0: ["k_coarse_block", { LVL: 0 }], coarse_block1: ["k_coarse_block", { LVL: 1 }], coarse_block2: ["k_coarse_block", { LVL: 2 }],
  coarse_block8_0: ["k_coarse_block_8r", { LVL: 0 }], coarse_block8_1: ["k_coarse_block_8r", { LVL: 1 }], coarse_block8_2: ["k_coarse_block_8r", { LVL: 2 }],
  post_pre: ["k_post_pre", {}], post_block: ["k_post_block", {}], scale: ["k_scale", {}], apply: ["k_apply", {}],
  finish: ["k_finish", {}],
  // shaders/extras.wgsl: Jacobi finish, energy limiter / damping / spray stats, pointer poke
  neighbours_j: ["k_neighbours", { VIS: 2 }], jacobi: ["k_jacobi", {}], jacobi_commit: ["k_jacobi_commit", {}],
  energy0: ["k_energy_part", { EMODE: 0 }], energy1: ["k_energy_part", { EMODE: 1 }],
  etotal0: ["k_energy_total", { EMODE: 0 }], etotal1: ["k_energy_total", { EMODE: 1 }],
  scale_v: ["k_scale_v", {}], poke: ["k_poke", {}],
};

// demo scalars in F (shaders/extras.wgsl EX_*)
const EX_LIMIT = 5, EX_POKE = 8, EX_WORDS = 16;

const cdiv = (a, b) => Math.floor((a + b - 1) / b);

function float32ToFloat16Array(src) {
  const n = src.length;
  const out = new Uint16Array(n);
  const u32 = new Uint32Array(src.buffer, src.byteOffset, n);
  for (let i = 0; i < n; i++) {
    const x = u32[i];
    const sign = (x >>> 16) & 0x8000;
    const exp = (x >>> 23) & 0xff;
    const mant = x & 0x7fffff;
    if (exp === 0xff) {
      out[i] = sign | 0x7c00 | (mant ? (mant >>> 13) | 1 : 0);
    } else if (exp > 142) {
      out[i] = sign | 0x7c00;
    } else if (exp < 113) {
      if (exp < 102) { out[i] = sign; }
      else {
        const m = mant | 0x800000;
        const shift = 126 - exp;
        const half = m >>> shift;
        const rem = m & ((1 << shift) - 1);
        const mid = 1 << (shift - 1);
        out[i] = sign | (half + (rem > mid || (rem === mid && (half & 1)) ? 1 : 0));
      }
    } else {
      const half = ((exp - 112) << 10) | (mant >>> 13);
      const rem = mant & 0x1fff;
      out[i] = sign | (half + (rem > 0x1000 || (rem === 0x1000 && (half & 1)) ? 1 : 0));
    }
  }
  return out;
}

export async function loadShaderSources(base = "shaders/") {
  const get = (f) => fetch(base + f).then((r) => r.text());
  const [fluid, sg, wg, fluid16, sg8, wg8, extras] = await Promise.all([
    get("fluid.wgsl"), get("rowsum_sg.wgsl"), get("rowsum_wg.wgsl"),
    get("fluid_f16.wgsl"), get("rowsum8_sg.wgsl"), get("rowsum8_wg.wgsl"), get("extras.wgsl"),
  ]);
  return { fluid, sg, wg, fluid16, sg8, wg8, extras };
}

export function buildSource(src, useSG, useF16 = false) {
  const hdr = (useF16 ? "enable f16;\n" : "") + (useSG ? "enable subgroups;\n" : "");
  const body = useF16 ? (useSG ? src.sg8 : src.wg8) + "\n" + src.fluid16 : (useSG ? src.sg : src.wg) + "\n" + src.fluid;
  return hdr + body + "\n" + src.extras;
}

export async function loadWeights(base) {
  const [layout, bin] = await Promise.all([
    fetch(base + ".json").then((r) => r.json()),
    fetch(base + ".bin").then((r) => r.arrayBuffer()),
  ]);
  return { layout, weights: new Float32Array(bin) };
}

export class FluidEngine {
  // device: GPUDevice (created with the features in `features`); net: loadWeights(); src: loadShaderSources()
  constructor(device, net, src, scene, { useSG = false, useF16 = null, maxHeight = null, maxn = MAXN, tileCap = null, x = null, v = null } = {}) {
    this.device = device;
    this.layout = net.layout;
    const cfg = net.layout.config;
    this.levels = cfg.level_factors;
    this.nlev = this.levels.length;
    this.initialScale = cfg.initial_scale ?? 1e-4;
    this.scene = scene;
    this.useSG = useSG;
    this.useF16 = useF16 ?? (device.features.has("shader-f16") && !!src.fluid16);
    const phys = net.layout.physics;
    const s = scene.spacing, dt = scene.dt, tw = scene.tank_width;
    const h = phys.kernel_radius * s;
    this.h = h;
    const rho0 = latticeRestDensity(s, h);
    const k = scene.stiffness_ratio * s * s / (dt * dt);
    const kw = scene.wall_ratio / (dt * dt);
    const init = x ? { x, v } : initialState(scene);
    const n = (this.n = init.x.length / 2);
    this.maxn = maxn;
    const height = maxHeight ?? 3 * Math.max(tw, Math.max(...scene.blocks.map((b) => b[1] + b[3])));
    const gcell = h * 1.0001;
    const nxi = Math.floor(tw / gcell) + 2, nyi = Math.ceil(height / gcell) + 1;
    this.gnx = nxi + 2; this.gny = nyi + 2;
    this.cells = this.gnx * this.gny;
    const ccell = [], cnx = [], cny = [], cmax = [];
    for (const f of this.levels) {
      const cell = Math.fround(Math.fround(f) * Math.fround(s));
      ccell.push(cell);
      cnx.push(Math.floor(tw / cell) + 4);
      cny.push(Math.ceil(height / cell) + 3);
      cmax.push(Math.min(n, cnx.at(-1) * cny.at(-1)));
    }
    this.cmax = cmax;
    this.useVisc = (scene.viscosity ?? 0) > 0;
    this.pwg = cdiv(n, 256);
    this.tiles = cdiv(n, 32);
    const cap = tileCap ?? (this.useF16 ? 4096 : TILE_CAP);
    this.tileWg = Math.min(this.tiles, cap);
    const L = this.nlev;
    const take = (d, list) => {
      let cur = 0;
      for (const [name, size] of list) { d[name] = cur; cur += Math.max(Math.floor(size), 1); cur = (cur + 3) & ~3; }
      return cur;
    };
    const io = {}, ao = {}, fo = {}, co = {}, xo = {};
    this.iWords = take(io, [["perm", n], ["tperm", n], ["cellof", n], ["rank", n], ["sorted", n], ["nbcnt", n],
      ["nb", maxn * n], ["vnbcnt", n], ["vnb", this.useVisc ? maxn * n : 1], ["cof", L * n], ["crank", L * n],
      ["cstart", L * n], ["cmem", L * n], ["ckey", L * n], ["gstart", this.cells], ["gbsum", 4096], ["cbsum", 4096]]);
    this.aWords = take(ao, [["gcount", this.cells], ["ccount", 4], ["cprev", 4], ["misc", 4], ["csize", L * n],
      ...this.levels.map((_, l) => [`cmap${l}`, cnx[l] * cny[l]])]);
    this.fWords = take(fo, [["pres", n], ["nbw", maxn * n], ["vnbw", this.useVisc ? maxn * n : 1],
      ["gpart", 2 * this.pwg], ["ppart", WIDTH * this.tileWg], ["red", 16], ["expart", 3 * this.pwg], ["ex", EX_WORDS]]);
    const cl = [];
    for (let l = 0; l < L; l++) cl.push([`cmean${l}`, 48 * cmax[l]], [`cdelta${l}`, 48 * cmax[l]]);
    this.cVec2 = take(co, cl);
    this.xVec4 = take(xo, [["h0", 12 * n], ["y0", 12 * n], ["h2", 12 * n], ["y4", 12 * n],
      ...this.levels.map((_, l) => [`cy${l}`, 12 * cmax[l]])]);
    Object.assign(this, { io, ao, fo, co, xo });
    const T = net.layout.tensors;
    const wofs = (name) => (T[name] ? T[name].offset : 0);
    const blk = [];
    for (let b = 0; b < 5; b++) {
      const vals = ["n1g", "n1b", "n2g", "n2b", "Wp", "pb", "W1", "b1", "W2", "b2"].map((m) => wofs(`blk${b}_${m}`));
      const lev = b - 1;
      vals.push(...(lev >= 0 && lev < 3 ? [wofs(`lev${lev}_back`), wofs(`lev${lev}_backb`)] : [0, 0]));
      blk.push(vals.slice(0, 4), vals.slice(4, 8), vals.slice(8, 12));
    }
    const pad4 = (v, fill = 0) => [...v, ...Array(4 - v.length).fill(fill)];
    const wf = phys.wall_fill;
    this.uvals = {
      blk,
      sz: [n, maxn, this.gnx, this.gny], sz2: [this.cells, L, this.useVisc ? 1 : 0, L * n],
      tl: [this.tiles, this.tileWg, this.pwg, 0],
      cnx: pad4(cnx), cny: pad4(cny), ccell: pad4(ccell, 1),
      ph0: [gcell, dt, 1 / dt, 1 / (dt * dt)],
      ph1: [h, 1 / h, Math.fround(Math.fround(h) * Math.fround(h)), 7 / (Math.PI * h * h)],
      ph2: [-140 / (Math.PI * h ** 4), 1 / rho0, k, kw],
      ph3: [(scene.viscosity ?? 0) / dt, tw, 0.5 * s, phys.max_move * s],
      ph4: [Math.log(phys.max_move * s), phys.gravity * dt * dt, 1 / n, 0],
      wf0: wf.slice(0, 4), wf1: wf.slice(4, 8),
      io0: [io.perm, io.tperm, io.cellof, io.rank], io1: [io.sorted, io.nbcnt, io.nb, io.vnbcnt],
      io2: [io.vnb, io.cof, io.crank, io.cstart], io3: [io.cmem, io.ckey, io.gstart, io.gbsum], io4: [io.cbsum, 0, 0, 0],
      ao: [ao.gcount, ao.ccount, ao.cprev, ao.misc], ao2: [ao.csize, 0, 0, 0],
      cmap: pad4(this.levels.map((_, l) => ao[`cmap${l}`])),
      fo: [fo.pres, fo.nbw, fo.vnbw, fo.gpart], fo2: [fo.ppart, fo.red, fo.expart, fo.ex],
      cmean: pad4(this.levels.map((_, l) => co[`cmean${l}`])), cdelta: pad4(this.levels.map((_, l) => co[`cdelta${l}`])),
      xo: [xo.h0, xo.y0, xo.h2, xo.y4], cy: pad4(this.levels.map((_, l) => xo[`cy${l}`])),
      wo0: [wofs("e1"), wofs("e1b"), wofs("e2"), wofs("e2b")], wo1: [wofs("onw"), wofs("onb"), wofs("d1"), wofs("d1b")],
      wo2: [wofs("d2"), wofs("d2b"), wofs("s1"), wofs("s1b")], wo3: [wofs("s2"), wofs("s2b"), 0, 0],
    };
    this.source = buildSource(src, useSG, this.useF16);
    this._createResources(net.weights);
    this.loadState(init.x, init.v);
    this.setControls();
  }

  _uniformBytes() {
    const fields = paramsFields(this.source);
    const slots = fields.reduce((a, f) => a + f[2], 0);
    const buf = new ArrayBuffer(16 * slots);
    const u = new Uint32Array(buf), f = new Float32Array(buf);
    let o = 0;
    for (const [name, kind, count] of fields) {
      const rows = count > 1 ? this.uvals[name] : [this.uvals[name]];
      if (rows.length !== count) throw new Error(`uniform field ${name}`);
      for (const row of rows) { for (let i = 0; i < 4; i++) (kind === "u32" ? u : f)[o + i] = row[i]; o += 4; }
    }
    return buf;
  }

  _buf(size, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC) {
    return this.device.createBuffer({ size: Math.max(256, Math.ceil(size / 256) * 256), usage });
  }

  _createResources(weights) {
    const d = this.device, n = this.n;
    const ub = this._uniformBytes();
    this.ubuf = this._buf(ub.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    d.queue.writeBuffer(this.ubuf, 0, ub);
    this.wbuf = this._buf(weights.byteLength);
    d.queue.writeBuffer(this.wbuf, 0, weights);
    this.bufs = {
      PS: this._buf(15 * n * 8, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC),
      I: this._buf(4 * this.iWords), A: this._buf(4 * this.aWords), F: this._buf(4 * this.fWords),
      C: this._buf(8 * this.cVec2), X: this._buf(16 * this.xVec4),
    };
    const a0 = new Int32Array(this.aWords);
    for (let l = 0; l < this.nlev; l++) a0.fill(-1, this.ao[`cmap${l}`], this.ao[`cmap${l}`] + this.uvals.cnx[l] * this.uvals.cny[l]);
    d.queue.writeBuffer(this.bufs.A, 0, a0);
    const C = GPUShaderStage.COMPUTE;
    const entries = [{ binding: 0, visibility: C, buffer: { type: "uniform" } },
      { binding: 1, visibility: C, buffer: { type: "read-only-storage" } }];
    for (let b = 2; b < 8; b++) entries.push({ binding: b, visibility: C, buffer: { type: "storage" } });
    const order = [this.ubuf, this.wbuf, ...["PS", "I", "A", "F", "C", "X"].map((k) => this.bufs[k])];
    if (this.useF16) {
      const wh = float32ToFloat16Array(weights);
      this.whbuf = this._buf(wh.byteLength);
      d.queue.writeBuffer(this.whbuf, 0, wh);
      entries.push({ binding: 8, visibility: C, buffer: { type: "read-only-storage" } });
      order.push(this.whbuf);
    }
    this.bgl = d.createBindGroupLayout({ entries });
    this.bindGroup = d.createBindGroup({ layout: this.bgl, entries: order.map((buffer, binding) => ({ binding, resource: { buffer } })) });
    this.pipelineLayout = d.createPipelineLayout({ bindGroupLayouts: [this.bgl] });
    this.module = d.createShaderModule({ code: this.source });
  }

  async compile() {
    const info = await this.module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === "error");
    if (errors.length) throw new Error(errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join("\n"));
    this.pipelines = {};
    const jobs = [];
    for (const [key, [entry, constants]] of Object.entries(PIPELINES)) {
      if (/^coarse_(pre|block|block8_)\d$/.test(key) && +key.at(-1) >= this.nlev) continue;
      if (key.startsWith("coarse_block8_") && !this.useF16) continue;
      if (key === "neighbours_vis" && !this.useVisc) continue;
      jobs.push(this.device.createComputePipelineAsync({
        layout: this.pipelineLayout, compute: { module: this.module, entryPoint: entry, constants },
      }).then((p) => { this.pipelines[key] = p; }));
    }
    await Promise.all(jobs);
    return this;
  }

  planBegin() {
    const cw = cdiv(this.cells, 256), pw = this.pwg;
    const sortX = [["clear_cells", cw], ["count_x", pw], ["scan_cells", cdiv(this.cells, 4096)], ["top_cells", 1], ["scatter_x", pw]];
    let ops = [...sortX, ["reorder", pw], ["prepare", pw]];
    if (this.useVisc) ops = ops.concat(sortX, [["neighbours_vis", pw]]);
    return [["begin_step", ops]];
  }

  planIteration() {
    const cw = cdiv(this.cells, 256), pw = this.pwg, tw = this.tileWg;
    const tt = this.useF16 ? this.tiles : tw;
    const ppw = this.useF16 ? Math.min(cdiv(this.n, 16), 65535) : tw;
    const st = [
      ["sort", [["clear_cells", cw], ["count_c", pw], ["scan_cells", cdiv(this.cells, 4096)], ["top_cells", 1], ["scatter_c", pw]]],
      ["neighbours", [["neighbours", pw]]],
      ["gradient", [["gradient", pw], ["gstats", 1]]],
      ["encode", [["encode", tt]]],
      ["members", [["scan_coarse", cdiv(this.nlev * this.n, 4096)], ["top_coarse", 1], ["members", pw]]],
      ["block_fine", [["block_fine", tt]]],
    ];
    for (let l = 0; l < this.nlev; l++) {
      st.push([`coarse_pre${l}`, [[`coarse_pre${l}`, Math.min(this.cmax[l], 2048)]]]);
      const est = this.n / (this.levels[l] ** 2);
      if (this.useF16 && est >= 100 && est <= 1500) {
        st.push([`coarse_block${l}`, [[`coarse_block8_${l}`, Math.min(cdiv(this.cmax[l], 8), 4096)]]]);
      } else {
        const cwg = this.useF16 ? cdiv(this.cmax[l], 32) : Math.min(cdiv(this.cmax[l], 32), TILE_CAP);
        st.push([`coarse_block${l}`, [[`coarse_block${l}`, cwg]]]);
      }
    }
    st.push(["post_pre", [["post_pre", ppw]]], ["post_block", [["post_block", tw]]], ["scale", [["scale", 1]]], ["apply", [["apply", pw]]]);
    return st;
  }

  planFinish() { return [["finish_step", [["finish", this.pwg]]]]; }

  // one classical Jacobi iteration (engine/engine.py jacobi_iteration): sort, neighbours without coarse claims,
  // gradient, Jacobi move
  planJacobi() {
    const cw = cdiv(this.cells, 256), pw = this.pwg;
    return [["jacobi", [["clear_cells", cw], ["count_c", pw], ["scan_cells", cdiv(this.cells, 4096)], ["top_cells", 1],
      ["scatter_c", pw], ["neighbours_j", pw], ["gradient", pw], ["jacobi", pw], ["jacobi_commit", pw]]]];
  }

  planStep(iterations, jacobi = 0) {
    let p = this.planBegin();
    for (let k = 0; k < iterations; k++) p = p.concat(this.planIteration());
    for (let j = 0; j < jacobi; j++) p = p.concat(this.planJacobi());
    return p.concat(this.planFinish());
  }

  // runtime stabilisers (viewer3d/server.py step): energy at the step start (after any poke) ...
  planEnergyStart() { return [["energy_start", [["energy0", this.pwg], ["etotal0", 1]]]]; }

  // ... and after the step: limiter x damping factor, spray stats; scaleV applies the factor to v
  planEnergyEnd(scaleV) {
    const ops = [["energy1", this.pwg], ["etotal1", 1]];
    if (scaleV) ops.push(["scale_v", this.pwg]);
    return [["energy_end", ops]];
  }

  planPoke() { return [["poke", [["poke", this.pwg]]]]; }

  // limiter on/off and damping factor per step (1 = off), read by k_energy_total
  setControls({ limit = false, damp = 1 } = {}) {
    this.device.queue.writeBuffer(this.bufs.F, 4 * (this.fo.ex + EX_LIMIT), new Float32Array([limit ? 1 : 0, damp]));
  }

  // poke parameters for the next planPoke dispatch (shaders/extras.wgsl k_poke): centre and radius (m), cursor velocity
  // (m/s) with the pull towards it (0..1), outward burst (m/s)
  setPoke(cx, cy, radius, ux, uy, pull, burst) {
    this.device.queue.writeBuffer(this.bufs.F, 4 * (this.fo.ex + EX_POKE), new Float32Array([cx, cy, radius, ux, uy, burst, pull]));
  }

  // all stages in one compute pass; timestampWrites optional
  encode(encoder, stages, timestampWrites) {
    const pass = encoder.beginComputePass(timestampWrites ? { timestampWrites } : {});
    pass.setBindGroup(0, this.bindGroup);
    for (const [, ops] of stages) for (const [key, groups] of ops) {
      pass.setPipeline(this.pipelines[key]);
      pass.dispatchWorkgroups(groups);
    }
    pass.end();
  }

  encodeStep(encoder, iterations, timestampWrites, jacobi = 0) {
    this.encode(encoder, this.planStep(iterations, jacobi), timestampWrites);
  }

  loadState(x, v, pv = null) {
    const n = this.n, q = this.device.queue, ps = this.bufs.PS;
    const z = new Float32Array(2 * n);
    q.writeBuffer(ps, 0, x);
    q.writeBuffer(ps, 8 * n, v);
    q.writeBuffer(ps, 16 * n, pv ?? v);
    q.writeBuffer(ps, 48 * n, z);
    q.writeBuffer(ps, 56 * n, z);
    const perm = new Uint32Array(n);
    for (let i = 0; i < n; i++) perm[i] = i;
    q.writeBuffer(this.bufs.I, 4 * this.io.perm, perm);
    const red = new Float32Array(16);
    red[0] = red[1] = Math.fround(Math.log(this.initialScale));
    q.writeBuffer(this.bufs.F, 4 * this.fo.red, red);
  }

  async read(name, offset, size) {
    const d = this.device;
    const staging = d.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.bufs[name], offset, staging, 0, size);
    d.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = staging.getMappedRange().slice(0);
    staging.unmap();
    staging.destroy();
    return out;
  }

  // positions in the original particle order (debug / cross-check readback)
  async positions() {
    const n = this.n;
    const [xb, pb] = await Promise.all([this.read("PS", 0, 8 * n), this.read("I", 4 * this.io.perm, 4 * n)]);
    const xs = new Float32Array(xb), perm = new Uint32Array(pb), out = new Float32Array(2 * n);
    for (let s = 0; s < n; s++) { out[2 * perm[s]] = xs[2 * s]; out[2 * perm[s] + 1] = xs[2 * s + 1]; }
    return out;
  }

  destroy() {
    for (const b of Object.values(this.bufs)) b.destroy();
    this.ubuf.destroy();
    this.wbuf.destroy();
    this.whbuf?.destroy();
  }
}

// ------------------------------------------------------------------------------------------- classical PBF
// Position Based Fluids (Macklin & Mueller 2013) on its own small WGSL module (shaders/pbf.wgsl): the demo's working
// water reference. Same tank, spacing, gravity, Wendland kernel (2.6 spacings), lattice rest density and wall fill as
// the learned scenes; its PS buffer starts with positions and velocities like FluidEngine's, so the same renderer
// draws it. Scenes may add solid boxes: obstacles [[cx, cy, half_w, half_h, angle, sway_dx, period, phase], ...].

export const PBF_KERNEL_RADIUS = 2.6;   // sim/fluid.py KERNEL_RADIUS
export const PBF_WALL_FILL = [0.008884409426786843, -0.2763854905601634, 2.92397948204203, -14.100404969046,
  33.40704954635435, -38.52987592251899, 22.530915388542834, -5.470012466055275];   // sim/fluid.py WALL_FILL
export const PBF_DEFAULTS = {
  substeps: 4, iterations: 6,   // substeps: 1, 2, 3, 4, 6 or 12 (the step counter ticks 1/720 s)
  omega: 0.8,          // under-relaxation of the Jacobi position update
  relaxation: 0.01,    // eps as a fraction of an interior particle's sum |grad C|^2 (sim/solver.py pbf_relaxation)
  scorr: 0.1, scorrDq: 0.2,   // artificial pressure: k in units of an interior particle's lambda per unit C, dq / h
  xsph: 0.02, vorticity: 0.0, // XSPH c; vorticity confinement eps (m/s^2 per unit curl)
  maxMove: 0.5,        // per-iteration move cap, spacings
  maxSpeed: 10.0,      // m/s
  gravity: 9.81,
  // neighbours (PBF_AUDIT.md): skin delta in spacings (list radius and cell size h + delta; constructor only);
  // rebuild "none" | "mid" (re-sort before iteration floor(I / 2)) | "gated" (re-sort at even iterations when a
  // particle moved past delta / 2) | "every" (re-sort before every iteration: the reference); cellScan: no list, every
  // particle scans its 3 x 3 cells
  skin: 0.5, rebuild: "none", cellScan: false,
  diag: false,         // audit diagnostics: "state" (XSPH energy, brute-force state after the frame) or "pairs" (also
                       // brute-force neighbour checks before every lambda); slow, audit runs only (pbf_audit.js)
};
const PBF_SEG = 8, PBF_OBST = 4, PBF_EX = 32, PBF_NB = 8, PBF_TICKS = 720;
export const PBF_EX_NB = 16;   // F ex slot of the neighbour counters (pbf.wgsl EX_NB, NB_*)
export const PBF_NB_FIELDS = ["max", "overflow", "dropped", "stale", "pending", "gate", "rebuilds", "maxAll"];

export async function loadPBFSource(base = "shaders/") {
  return fetch(base + "pbf.wgsl").then((r) => r.text());
}

// signed distance of (x, y) to obstacle o = [cx, cy, hw, hh, angle, dx, period, phase] at time t
export function obstacleDistance(o, x, y, t = 0) {
  const [cx0, cy, hw, hh, ang = 0, dx = 0, period = 0, phase = 0] = o;
  const cx = period > 0 ? cx0 + dx * Math.sin(2 * Math.PI * t / period + phase) : cx0;
  const c = Math.cos(ang), s = Math.sin(ang), rx = x - cx, ry = y - cy;
  const qx = Math.abs(c * rx + s * ry) - hw, qy = Math.abs(-s * rx + c * ry) - hh;
  return qx > 0 || qy > 0 ? Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) : Math.max(qx, qy);
}

export class PBFEngine {
  constructor(device, source, scene, opts = {}) {
    this.device = device;
    this.scene = scene;
    this.useF16 = false;
    this.opts = { ...PBF_DEFAULTS, ...opts };
    const s = scene.spacing, tw = scene.tank_width;
    const h = (this.h = PBF_KERNEL_RADIUS * s);
    this.rho0 = latticeRestDensity(s, h);
    this.obstacles = scene.obstacles ?? [];
    if (this.obstacles.length > PBF_OBST) {
      throw new Error(`PBFEngine supports at most ${PBF_OBST} obstacles, the scene has ${this.obstacles.length}`);
    }
    let init = initialState(scene);
    if (this.obstacles.length) {   // drop lattice sites less than a spacing from a solid (sim/fluid.py _outside_obstacles)
      const xs = [], vs = [];
      for (let i = 0; i < init.x.length; i += 2) {
        if (this.obstacles.every((o) => obstacleDistance(o, init.x[i], init.x[i + 1]) > s)) {
          xs.push(init.x[i], init.x[i + 1]); vs.push(init.v[i], init.v[i + 1]);
        }
      }
      init = { x: new Float32Array(xs), v: new Float32Array(vs) };
    }
    const n = (this.n = init.x.length / 2);
    this.maxn = 64;
    this.skin = this.opts.skin;
    const height = 3 * Math.max(tw, Math.max(...scene.blocks.map((b) => b[1] + b[3])));
    const gcell = (this.gcell = (h + this.skin * s) * 1.0001);
    this.gnx = Math.floor(tw / gcell) + 4; this.gny = Math.ceil(height / gcell) + 3;
    this.cells = this.gnx * this.gny;
    this.pwg = cdiv(n, 256);
    const take = (d, list) => {
      let cur = 0;
      for (const [name, size] of list) { d[name] = cur; cur += Math.max(Math.floor(size), 1); cur = (cur + 3) & ~3; }
      return cur;
    };
    const io = (this.io = {}), fo = (this.fo = {});
    this.iWords = take(io, [["cellof", n], ["rank", n], ["nbcnt", n], ["nb", this.maxn * n], ["gstart", this.cells],
      ["gbsum", 4096], ["step", 1]]);
    this.fWords = take(fo, [["lambda", n], ["curl", n], ["part", 4 * this.pwg], ["ex", PBF_EX], ["diag", 8 * n],
      ["dstate", 4 * n]]);
    const d = device, ST = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const buf = (size, usage = ST) => d.createBuffer({ size: Math.max(256, Math.ceil(size / 256) * 256), usage });
    this.ubuf = buf(16 * 26, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    this.bufs = { PS: buf(PBF_SEG * n * 8), I: buf(4 * this.iWords), A: buf(4 * (this.cells + PBF_NB)),
      F: buf(4 * this.fWords) };
    const C = GPUShaderStage.COMPUTE;
    this.bgl = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: C, buffer: { type: "uniform" } },
      ...[1, 2, 3, 4].map((binding) => ({ binding, visibility: C, buffer: { type: "storage" } }))] });
    this.bindGroup = d.createBindGroup({ layout: this.bgl, entries: [this.ubuf, this.bufs.PS, this.bufs.I, this.bufs.A,
      this.bufs.F].map((b, binding) => ({ binding, resource: { buffer: b } })) });
    this.pipelineLayout = d.createPipelineLayout({ bindGroupLayouts: [this.bgl] });
    this.module = d.createShaderModule({ code: source });
    this.setSolver();
    this.loadState(init.x, init.v);
  }

  // solver settings (any PBF_DEFAULTS key but skin); rewrites the uniforms, takes effect on the next frame
  setSolver(opts = {}) {
    if (opts.skin !== undefined && opts.skin !== this.skin) throw new Error("PBFEngine: skin is set at construction");
    if (opts.substeps !== undefined && (PBF_TICKS / 60) % opts.substeps !== 0) {
      throw new Error(`PBFEngine: ${opts.substeps} substeps do not divide a frame into whole 1/${PBF_TICKS} s ticks`);
    }
    Object.assign(this.opts, opts);
    const o = this.opts, s = this.scene.spacing, h = this.h, n = this.n;
    const dt = 1 / (60 * o.substeps);
    const wC = 7 / (Math.PI * h * h), gradC = -140 / (Math.PI * h ** 4);
    // sum |grad_j C_i|^2 of an interior particle of the rest lattice (sim/solver.py pbf_relaxation)
    const reach = Math.ceil(h / s) + 1;
    let norm2 = 0;
    for (let a = -reach; a <= reach; a++) for (let b = -reach; b <= reach; b++) {
      const r = Math.hypot(a * s, b * s);
      if (r === 0 || r >= h) continue;
      const g = gradC * (1 - r / h) ** 3 * r / this.rho0;
      norm2 += g * g;
    }
    const shape = (q) => (1 - q) ** 4 * (1 + 4 * q);
    const rl = h + this.skin * s, stale = 0.5 * this.skin * s;
    const flags = (o.diag ? 1 : 0) | (o.cellScan ? 2 : 0);
    const u = new Uint32Array(4 * 26), f = new Float32Array(u.buffer);
    u.set([n, this.maxn, this.gnx, this.gny, this.cells, this.pwg, this.obstacles.length, flags,
      this.io.cellof, this.io.rank, this.io.nbcnt, this.io.nb, this.io.gstart, this.io.gbsum, this.io.step,
      PBF_TICKS / (60 * o.substeps), this.fo.lambda, this.fo.curl, this.fo.part, this.fo.ex]);
    f.set([this.gcell, dt, 1 / dt, o.gravity,
      h, 1 / h, Math.fround(h) * Math.fround(h), wC,
      gradC, 1 / this.rho0, o.relaxation * norm2, o.omega,
      this.scene.tank_width, 0.5 * s, o.maxMove * s, o.maxSpeed,
      o.xsph, o.vorticity, o.scorr / norm2, 1 / shape(o.scorrDq),
      s, 1 / n, Math.fround(rl) * Math.fround(rl), stale * stale, ...PBF_WALL_FILL], 20);
    u.set([this.fo.diag, this.fo.dstate, 0, 0], 84);
    this.obstacles.forEach((ob, i) => {
      const [cx, cy, hw, hh, ang = 0, dx = 0, period = 0, phase = 0] = ob;
      f.set([cx, cy, hw, hh, ang, dx, period, phase], 52 + 8 * i);
      if (period > 0) {   // sway cycles per tick, and per 65536 ticks mod 1 (pbf.wgsl sway_phase)
        const perTick = 1 / (PBF_TICKS * period), hi = 65536 * perTick;
        f.set([hi - Math.floor(hi), perTick], 88 + 4 * i);
      }
    });
    this.device.queue.writeBuffer(this.ubuf, 0, u);
  }

  async compile() {
    const info = await this.module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === "error");
    if (errors.length) throw new Error(errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join("\n"));
    // key: [entry point, override constants]
    const list = { poke: ["k_poke"], clear: ["k_clear_cells", { MODE: 0 }], predict: ["k_predict"],
      scan: ["k_scan_blocks", { MODE: 0 }], top: ["k_scan_top", { MODE: 0 }], scatter: ["k_scatter", { CUR: 2, MODE: 0 }],
      unscratch: ["k_unscratch", { MODE: 0 }], neighbours: ["k_neighbours", { MODE: 0 }], curl: ["k_curl"],
      viscous: ["k_viscous"], commit_v: ["k_commit_v"], stats_part: ["k_stats_part"], stats_total: ["k_stats_total"],
      gate: ["k_gate"], clear_r: ["k_clear_cells", { MODE: 1 }], diag_state: ["k_diag_state"] };
    for (const c of [2, 3]) {
      Object.assign(list, { [`lambda${c}`]: ["k_lambda", { CUR: c }], [`delta${c}`]: ["k_delta", { CUR: c }],
        [`velocity${c}`]: ["k_velocity", { CUR: c }], [`recount${c}`]: ["k_recount", { CUR: c, MODE: 1 }],
        [`scatter_r${c}`]: ["k_scatter", { CUR: c, MODE: 1 }], [`diag_pairs${c}`]: ["k_diag_pairs", { CUR: c }] });
    }
    for (const [key, entry] of [["clear", "k_clear_cells"], ["scan", "k_scan_blocks"], ["top", "k_scan_top"],
      ["unscratch", "k_unscratch"], ["neighbours", "k_neighbours"]]) list[`${key}_g`] = [entry, { MODE: 2 }];
    Object.assign(list, { recount_g: ["k_recount", { CUR: 2, MODE: 2 }], scatter_g: ["k_scatter", { CUR: 2, MODE: 2 }] });
    this.pipelines = {};
    await Promise.all(Object.entries(list).map(([key, [entryPoint, constants = {}]]) =>
      this.device.createComputePipelineAsync({ layout: this.pipelineLayout,
        compute: { module: this.module, entryPoint, constants } }).then((p) => { this.pipelines[key] = p; })));
    return this;
  }

  // one 60 Hz frame: S substeps of predict, sort, neighbours, I constraint iterations (with the opts.rebuild
  // re-sorts), velocity, XSPH (+ vorticity); diag adds the brute-force checks before each lambda and after the frame
  planFrame() {
    const pw = this.pwg, o = this.opts, list = !o.cellScan;
    const clearG = cdiv(this.cells, 256), scanG = cdiv(this.cells, 4096);
    const ops = [];
    for (let s = 0; s < o.substeps; s++) {
      ops.push(["clear", clearG], ["predict", pw], ["scan", scanG], ["top", 1], ["scatter", pw], ["unscratch", pw]);
      if (list) ops.push(["neighbours", pw]);
      let cur = 2;
      for (let k = 0; k < o.iterations; k++) {
        if (k > 0 && (o.rebuild === "every" || (o.rebuild === "mid" && k === o.iterations >> 1))) {
          ops.push(["clear_r", clearG], [`recount${cur}`, pw], ["scan", scanG], ["top", 1], [`scatter_r${cur}`, pw],
            ["unscratch", pw]);
          if (list) ops.push(["neighbours", pw]);
          cur = 2;
        } else if (k > 0 && o.rebuild === "gated" && cur === 2) {
          ops.push(["gate", 1], ["clear_g", clearG], ["recount_g", pw], ["scan_g", scanG], ["top_g", 1],
            ["scatter_g", pw], ["unscratch_g", pw]);
          if (list) ops.push(["neighbours_g", pw]);
        }
        if (o.diag === "pairs") ops.push([`diag_pairs${cur}`, pw]);
        ops.push([`lambda${cur}`, pw], [`delta${cur}`, pw]);
        cur = 5 - cur;
      }
      ops.push([`velocity${cur}`, pw]);
      if (o.vorticity > 0) ops.push(["curl", pw]);
      ops.push(["viscous", pw], ["commit_v", pw]);
    }
    ops.push(["stats_part", pw], ["stats_total", 1]);
    if (o.diag) ops.push(["diag_state", pw]);
    return [["pbf_frame", ops]];
  }

  planPoke() { return [["poke", [["poke", this.pwg]]]]; }

  setPoke(cx, cy, radius, ux, uy, pull, burst) {
    this.device.queue.writeBuffer(this.bufs.F, 4 * (this.fo.ex + 8), new Float32Array([cx, cy, radius, ux, uy, burst, pull]));
  }

  encode(encoder, stages, timestampWrites) { FluidEngine.prototype.encode.call(this, encoder, stages, timestampWrites); }

  // positions and velocities (cell order, not the initial order); resets the step counter, the neighbour counters
  // and the diagnostics
  loadState(x, v) {
    const n = this.n, q = this.device.queue;
    q.writeBuffer(this.bufs.PS, 0, x);
    q.writeBuffer(this.bufs.PS, 8 * n, v);
    q.writeBuffer(this.bufs.F, 4 * this.fo.ex, new Float32Array(PBF_EX + 12 * n));   // ex, diag, dstate are adjacent
    q.writeBuffer(this.bufs.I, 4 * this.io.step, new Uint32Array(1));
    q.writeBuffer(this.bufs.A, 4 * this.cells, new Int32Array(PBF_NB));
  }

  read(name, offset, size) { return FluidEngine.prototype.read.call(this, name, offset, size); }

  // { x, v } Float32Array pairs (debug / measurement readback)
  async state() {
    const b = await this.read("PS", 0, 16 * this.n);
    return { x: new Float32Array(b, 0, 2 * this.n), v: new Float32Array(b, 8 * this.n, 2 * this.n) };
  }

  destroy() {
    for (const b of Object.values(this.bufs)) b.destroy();
    this.ubuf.destroy();
  }
}
