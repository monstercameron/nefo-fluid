// Classical Position Based Fluids (Macklin & Mueller 2013) in WGSL: the reference water solver of the demo.
// Same tank, particle spacing, gravity, Wendland C2 kernel (support 2.6 spacings), lattice rest density and wall fill
// as the learned scenes (sim/fluid.py); its own small module and buffers (fluid.js PBFEngine), drawn by the same
// renderer (positions in PS[0, n), velocities in PS[n, 2n)).
//
// Per 60 Hz frame: optional pointer poke, then S substeps of
//   tick (u32 substep counter) -> predict (v += g dt, x* = x + v dt, project walls and obstacles, count cells)
//   -> scan + scatter (counting sort of x*, x, v into cell order) -> neighbours (r < h + skin, ELL lists)
//   -> I x [lambda (one-sided density constraint, relaxation eps), delta (lambda_i + lambda_j + s_corr, wall fill
//      gradient, projection)]   (Jacobi, ping-pong between two position segments)
//   -> velocity v = (x* - x) / dt -> curl (vorticity) -> XSPH viscosity + vorticity confinement.
//
// Neighbours (webgpu/PBF_AUDIT.md): the list is built with a skin delta (radius h + delta, cells of h + delta), so it
// stays complete while no particle has moved more than delta / 2 since it was built. k_delta counts particles past
// that (stale); with the gated rebuild, an even iteration re-sorts and rebuilds when any did. A particle with more
// than maxn neighbours keeps its full count and scans its 3 x 3 cells directly (no silent, asymmetric truncation);
// the overflow is counted. FLAG_CELLSCAN scans cells for every particle (no list).
//
// Buffers: U uniform, PS vec2 segments, I u32 (sort, neighbours, step counter), A i32 atomics (cell counts, then the
// neighbour counters NB_*), F f32 (lambda, curl, reduction partials, demo scalars, audit diagnostics).

const S_X: u32 = 0u;    // positions (drawn)
const S_V: u32 = 1u;    // velocities (drawn)
const S_P0: u32 = 2u;   // predicted positions, ping
const S_P1: u32 = 3u;   // pong
const S_TX: u32 = 4u;   // sort scratch: x, v, x* (S_TP keeps the x* the neighbours were built from: the skin reference)
const S_TV: u32 = 5u;
const S_TP: u32 = 6u;
const S_VS: u32 = 7u;   // smoothed velocities
const NWALL: u32 = 8u;
const NOBST: u32 = 4u;
const PROJECT_PASSES: u32 = 4u;

// demo scalars in F at U.fo.w (same slots as shaders/extras.wgsl EX_* where they overlap)
const EX_KIN: u32 = 2u;      // mean |v|^2 / 2
const EX_MY: u32 = 3u;       // mean height
const EX_SPRAY: u32 = 4u;    // isolated fraction (< 2 neighbours within 1.5 spacings)
const EX_VMAX: u32 = 5u;     // max speed (m/s)
const EX_POKE: u32 = 8u;     // host: centre x, y, radius, cursor velocity x, y (m/s), outward burst (m/s), pull
const EX_NB: u32 = 16u;      // the NB_* counters as f32 (k_stats_total), slot EX_NB + NB_*

// neighbour counters in A after the cells (A[U.sz2.x + NB_*])
const NB_MAX: u32 = 0u;      // largest neighbour count (radius h + skin) this frame
const NB_OVER: u32 = 1u;     // particles over maxn (cumulative): they scan cells instead
const NB_DROP: u32 = 2u;     // neighbours beyond maxn (cumulative): kept through the cell scan, not dropped
const NB_STALE: u32 = 3u;    // particles moved more than skin / 2 from the list positions (cumulative)
const NB_PEND: u32 = 4u;     // stale particles since the last rebuild check
const NB_GATE: u32 = 5u;     // 1: the gated rebuild runs now
const NB_REBUILD: u32 = 6u;  // gated rebuilds that ran (cumulative)
const NB_MAXALL: u32 = 7u;   // largest neighbour count since the state was loaded

const FLAG_DIAG: u32 = 1u;      // audit diagnostics (k_viscous XSPH energy)
const FLAG_CELLSCAN: u32 = 2u;  // no neighbour list: every particle scans its 3 x 3 cells

struct Params {
  sz: vec4<u32>,      // n, maxn, gnx, gny
  sz2: vec4<u32>,     // cells, workgroups over n, obstacles, flags (FLAG_*)
  io: vec4<u32>,      // I: cellof (cell of each sorted slot after k_unscratch), rank, nbcnt, nb
  io2: vec4<u32>,     // I: gstart, gbsum, step counter, ticks per substep (1 tick = 1 / 720 s)
  fo: vec4<u32>,      // F: lambda, curl, partials, scalars
  ph0: vec4f,         // gcell (h + skin), dt (substep), inv_dt, gravity
  ph1: vec4f,         // h, inv_h, hsq, wC = 7 / (pi h^2)
  ph2: vec4f,         // gradC = -140 / (pi h^4), inv_rho0, relaxation eps, omega (under-relaxation)
  ph3: vec4f,         // tank_w, wall radius r, max move per iteration, max speed
  ph4: vec4f,         // xsph c, vorticity eps, s_corr k (lambda units), 1 / shape(dq)
  ph5: vec4f,         // spacing, inv_n, list radius^2 (h + skin)^2, stale distance^2 (skin / 2)^2 (0: no skin)
  wf0: vec4f,         // wall fill polynomial (sim/fluid.py WALL_FILL)
  wf1: vec4f,
  ob: array<vec4f, 8>,   // obstacle o: [2o] centre x, y, half w, half h; [2o+1] angle, sway dx, period, phase
  fo2: vec4<u32>,        // F: diagnostic accumulators (8 n), diagnostic state (4 n), 0, 0
  obp: array<vec4f, 4>,  // obstacle o sway: cycles per 65536 ticks (fractional part), cycles per tick, 0, 0
}

@group(0) @binding(0) var<uniform> U: Params;
@group(0) @binding(1) var<storage, read_write> PS: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> I: array<u32>;
@group(0) @binding(3) var<storage, read_write> A: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> F: array<f32>;

override CUR: u32 = 2u;     // the segment holding the current x* (S_P0 or S_P1)
override MODE: u32 = 0u;    // sort kernels: 0 substep start, 1 forced rebuild, 2 gated rebuild (runs if NB_GATE)

fn N() -> u32 { return U.sz.x; }
fn ps(seg: u32, i: u32) -> u32 { return seg * U.sz.x + i; }
fn nbc(k: u32) -> u32 { return U.sz2.x + k; }
fn gate_closed() -> bool { return MODE == 2u && atomicLoad(&A[nbc(NB_GATE)]) == 0; }

// ------------------------------------------------------------------------------------------- kernel + walls

fn shape(q: f32) -> f32 {   // Wendland C2 without the constant: (1 - q)^4 (1 + 4q)
  let t = max(1.0 - q, 0.0);
  let t2 = t * t;
  return t2 * t2 * (1.0 + 4.0 * q);
}

fn grad_w(d: vec2f, r: f32) -> vec2f {   // grad W(x_i - x_j) = -140 / (pi h^4) (1 - q)^3 d
  let t = max(1.0 - r * U.ph1.y, 0.0);
  return (U.ph2.x * t * t * t) * d;
}

fn wf(p: u32) -> f32 { if (p < 4u) { return U.wf0[p]; } return U.wf1[p - 4u]; }

fn wall_fill(d: f32) -> f32 {   // kernel fraction beyond a wall at distance d
  let u = 1.0 - clamp(d * U.ph1.y, 0.0, 1.0);
  var r = 0.0;
  var up = 1.0;
  for (var p = 0u; p < NWALL; p++) { up *= u; r += wf(p) * up; }
  return r;
}

fn wall_fill_grad(d: f32) -> f32 {   // d wall_fill / d distance
  let q = d * U.ph1.y;
  if (q < 0.0 || q > 1.0) { return 0.0; }
  let u = 1.0 - q;
  var r = 0.0;
  var up = 1.0;
  for (var p = 0u; p < NWALL; p++) { r += f32(p + 1u) * wf(p) * up; up *= u; }
  return -r * U.ph1.y;
}

// sway phase of obstacle o (cycles, [0, 1)) from the u32 step counter: no fp32 clock drift
fn sway_phase(o: u32) -> f32 {
  let k = I[U.io2.z];
  let q = U.obp[o];
  return fract(fract(f32(k >> 16u) * q.x) + f32(k & 0xffffu) * q.y);
}

struct Box { c: vec2f, cs: vec2f, hw: vec2f }   // obstacle at the current step: centre, (cos, sin) of its angle, half size

fn obstacle_box(o: u32) -> Box {
  let a = U.ob[2u * o];
  let b = U.ob[2u * o + 1u];
  var c = a.xy;
  if (b.z > 0.0) { c.x += b.y * sin(6.283185307 * sway_phase(o) + b.w); }
  return Box(c, vec2f(cos(b.x), sin(b.x)), a.zw);
}

fn to_local(B: Box, p: vec2f) -> vec2f {
  let r = p - B.c;
  return vec2f(B.cs.x * r.x + B.cs.y * r.y, -B.cs.y * r.x + B.cs.x * r.y);
}

fn to_world(B: Box, l: vec2f) -> vec2f { return B.c + vec2f(B.cs.x * l.x - B.cs.y * l.y, B.cs.y * l.x + B.cs.x * l.y); }

// signed distance of p to obstacle o at the current step, and its outward unit normal: (d, nx, ny)
fn obstacle(o: u32, p: vec2f) -> vec3f {
  let B = obstacle_box(o);
  let l = to_local(B, p);
  let q = abs(l) - B.hw;
  let sg = vec2f(select(-1.0, 1.0, l.x >= 0.0), select(-1.0, 1.0, l.y >= 0.0));
  var d: f32;
  var nl: vec2f;
  if (q.x > 0.0 || q.y > 0.0) {
    let m = max(q, vec2f(0.0));
    d = length(m);
    nl = sg * m / max(d, 1e-12);
  } else if (q.x > q.y) {
    d = q.x;
    nl = vec2f(sg.x, 0.0);
  } else {
    d = q.y;
    nl = vec2f(0.0, sg.y);
  }
  return vec3f(d, B.cs.x * nl.x - B.cs.y * nl.y, B.cs.y * nl.x + B.cs.x * nl.y);
}

fn clamp_box(p: vec2f) -> vec2f { return vec2f(clamp(p.x, U.ph3.y, U.ph3.x - U.ph3.y), max(p.y, U.ph3.y)); }
fn in_box(p: vec2f) -> bool { return all(clamp_box(p) == p); }

// p moved to distance >= r outside obstacle o: along the normal, except that a point inside the obstacle whose
// nearest exit leaves the tank box (a paddle sweeping over the floor corner) leaves through the nearest face whose
// exit point is inside the box
fn push_out(o: u32, p: vec2f, r: f32) -> vec2f {
  let s = obstacle(o, p);
  if (s.x >= r) { return p; }
  let q = p + (r - s.x) * s.yz;
  if (s.x > 0.0 || in_box(q)) { return q; }
  let B = obstacle_box(o);
  let l = to_local(B, p);
  var best = q;
  var bd = 1e30;
  for (var f = 0u; f < 4u; f++) {
    let ax = f >> 1u;
    let sg = select(1.0, -1.0, (f & 1u) == 1u);
    let dist = B.hw[ax] - sg * l[ax];
    var le = l;
    le[ax] = sg * (B.hw[ax] + r);
    let w = to_world(B, le);
    if (dist < bd && in_box(w)) {
      bd = dist;
      best = w;
    }
  }
  return best;
}

// hard boundary: tank box [r, tw - r] x [r, inf), every obstacle at distance >= r. Pushes out of all obstacles, then
// clamps to the box, and repeats while a push was needed (a particle pinched between an obstacle and a wall, or
// between two obstacles); the box always holds at the end.
fn project(p0: vec2f) -> vec2f {
  let r = U.ph3.y;
  var p = clamp_box(p0);
  for (var k = 0u; k < PROJECT_PASSES; k++) {
    var pushed = false;
    for (var o = 0u; o < U.sz2.z; o++) {
      let q = push_out(o, p, r);
      if (any(q != p)) {
        p = q;
        pushed = true;
      }
    }
    if (!pushed) { break; }
    p = clamp_box(p);
  }
  return p;
}

// wall + obstacle fill (inclusion-exclusion, sim/fluid.py walls_fill) and its gradient: (fill, gx, gy)
fn fill(p: vec2f) -> vec3f {
  let tw = U.ph3.x;
  let S = wall_fill(p.x) + wall_fill(tw - p.x);
  let Fl = wall_fill(p.y);
  var f = S + Fl - S * Fl;
  var g = vec2f((wall_fill_grad(p.x) - wall_fill_grad(tw - p.x)) * (1.0 - Fl), wall_fill_grad(p.y) * (1.0 - S));
  for (var o = 0u; o < U.sz2.z; o++) {
    let s = obstacle(o, p);
    let G = wall_fill(s.x);
    if (G > 0.0) {
      g = g * (1.0 - G) + (1.0 - f) * wall_fill_grad(s.x) * s.yz;
      f = f + G - f * G;
    }
  }
  return vec3f(f, g);
}

fn cell_of(p: vec2f) -> u32 {
  let nxi = i32(U.sz.z) - 2;
  let nyi = i32(U.sz.w) - 2;
  let cx = clamp(i32(p.x / U.ph0.x), 0, nxi - 1) + 1;
  let cy = clamp(i32(p.y / U.ph0.x), 0, nyi - 1) + 1;
  return u32(cy) * U.sz.z + u32(cx);
}

fn cell_begin(c: u32) -> u32 { return I[U.io2.x + c] + I[U.io2.y + (c >> 12u)]; }

// ------------------------------------------------------------------------------------------- neighbour iteration
// for (t < nb.cnt) { j = nb_at(nb, i, t); skip j == i; ... }: the ELL list, or the slots of the 3 x 3 cells around
// slot i's cell (FLAG_CELLSCAN, or a list that overflowed maxn); the caller keeps r < h.

struct Nb { b: vec3<u32>, e: vec3<u32>, cnt: u32, list: bool }

fn nb_open(i: u32) -> Nb {
  var nb: Nb;
  let cnt = I[U.io.z + i];
  nb.list = (U.sz2.w & FLAG_CELLSCAN) == 0u && cnt <= U.sz.y;
  if (nb.list) {
    nb.cnt = cnt;
    return nb;
  }
  let c = i32(I[U.io.x + i]);
  for (var row = 0; row < 3; row++) {
    let cc = c + (row - 1) * i32(U.sz.z);
    nb.b[row] = cell_begin(u32(cc - 1));
    nb.e[row] = cell_begin(u32(cc + 1)) + u32(atomicLoad(&A[u32(cc + 1)]));
  }
  nb.cnt = (nb.e.x - nb.b.x) + (nb.e.y - nb.b.y) + (nb.e.z - nb.b.z);
  return nb;
}

fn nb_at(nb: Nb, i: u32, t: u32) -> u32 {
  if (nb.list) { return I[U.io.w + t * N() + i]; }
  var k = t;
  let l0 = nb.e.x - nb.b.x;
  if (k < l0) { return nb.b.x + k; }
  k -= l0;
  let l1 = nb.e.y - nb.b.y;
  if (k < l1) { return nb.b.y + k; }
  return nb.b.z + k - l1;
}

// ------------------------------------------------------------------------------------------- frame + substep

// pointer poke before the frame (shaders/extras.wgsl k_poke): v += w (pull (u - v) + burst * outward)
@compute @workgroup_size(256)
fn k_poke(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let e = U.fo.w + EX_POKE;
  let c = vec2f(F[e], F[e + 1u]);
  let R = F[e + 2u];
  let d = PS[ps(S_X, i)] - c;
  let r = sqrt(d.x * d.x + d.y * d.y);
  if (r >= R) { return; }
  let w = (1.0 - r / R) * (1.0 - r / R);
  let v = PS[ps(S_V, i)];
  let dirn = d / max(r, 1e-6);
  PS[ps(S_V, i)] = v + w * (F[e + 6u] * (vec2f(F[e + 3u], F[e + 4u]) - v) + F[e + 5u] * dirn);
}

// zero the cell counts; at the substep start also advance the step counter (obstacles move to the substep's end)
// and drop the previous substep's pending stale count
@compute @workgroup_size(256)
fn k_clear_cells(@builtin(global_invocation_id) gid: vec3u) {
  if (gate_closed()) { return; }
  if (gid.x < U.sz2.x) { atomicStore(&A[gid.x], 0); }
  if (MODE == 0u && gid.x == 0u) {
    I[U.io2.z] += U.io2.w;
    atomicStore(&A[nbc(NB_PEND)], 0);
  }
}

// v += g dt (speed capped), x* = x + v dt projected; cell counts of x*
@compute @workgroup_size(256)
fn k_predict(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let dt = U.ph0.y;
  var v = PS[ps(S_V, i)];
  v.y -= U.ph0.w * dt;
  let sp = length(v);
  if (sp > U.ph3.w) { v *= U.ph3.w / sp; }
  PS[ps(S_V, i)] = v;
  let p = project(PS[ps(S_X, i)] + dt * v);
  PS[ps(S_P0, i)] = p;
  let c = cell_of(p);
  I[U.io.x + i] = c;
  I[U.io.y + i] = u32(atomicAdd(&A[c], 1));
}

// cell counts of the current x* for a rebuild inside the substep (no prediction)
@compute @workgroup_size(256)
fn k_recount(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N() || gate_closed()) { return; }
  let c = cell_of(PS[ps(CUR, i)]);
  I[U.io.x + i] = c;
  I[U.io.y + i] = u32(atomicAdd(&A[c], 1));
}

var<workgroup> scan_s: array<u32, 256>;
var<workgroup> gate_s: u32;

fn wg_scan(v: u32, t: u32) -> vec2<u32> {   // exclusive prefix over the workgroup, and the total
  scan_s[t] = v;
  workgroupBarrier();
  for (var o = 1u; o < 256u; o <<= 1u) {
    var add = 0u;
    if (t >= o) { add = scan_s[t - o]; }
    workgroupBarrier();
    scan_s[t] += add;
    workgroupBarrier();
  }
  let incl = scan_s[t];
  let total = scan_s[255];
  workgroupBarrier();
  return vec2<u32>(incl - v, total);
}

fn wg_gate_closed(t: u32) -> bool {   // gate_closed() as a workgroup-uniform value (the scans use barriers)
  if (t == 0u) { gate_s = select(0u, 1u, gate_closed()); }
  return workgroupUniformLoad(&gate_s) == 1u;
}

// exclusive scan of the cell counts, 4096 per workgroup; block totals to gbsum (fluid.wgsl k_scan_blocks)
@compute @workgroup_size(256)
fn k_scan_blocks(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u) {
  if (MODE == 2u && wg_gate_closed(t)) { return; }
  let len = U.sz2.x;
  let base = wid.x * 4096u + t * 16u;
  var v: array<u32, 16>;
  var s = 0u;
  for (var q = 0u; q < 16u; q++) {
    var c = 0u;
    if (base + q < len) { c = u32(atomicLoad(&A[base + q])); }
    v[q] = c;
    s += c;
  }
  let r = wg_scan(s, t);
  var run = r.x;
  for (var q = 0u; q < 16u; q++) {
    if (base + q < len) { I[U.io2.x + base + q] = run; }
    run += v[q];
  }
  if (t == 0u) { I[U.io2.y + wid.x] = r.y; }
}

@compute @workgroup_size(256)
fn k_scan_top(@builtin(local_invocation_index) t: u32) {
  if (MODE == 2u && wg_gate_closed(t)) { return; }
  let nb = (U.sz2.x + 4095u) / 4096u;
  let base = t * 16u;
  var v: array<u32, 16>;
  var s = 0u;
  for (var q = 0u; q < 16u; q++) {
    var c = 0u;
    if (base + q < nb) { c = I[U.io2.y + base + q]; }
    v[q] = c;
    s += c;
  }
  let r = wg_scan(s, t);
  var run = r.x;
  for (var q = 0u; q < 16u; q++) {
    if (base + q < nb) { I[U.io2.y + base + q] = run; }
    run += v[q];
  }
}

// particle i -> its cell-order slot in the scratch segments (x* from CUR)
@compute @workgroup_size(256)
fn k_scatter(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N() || gate_closed()) { return; }
  let s = cell_begin(I[U.io.x + i]) + I[U.io.y + i];
  PS[ps(S_TX, s)] = PS[ps(S_X, i)];
  PS[ps(S_TV, s)] = PS[ps(S_V, i)];
  PS[ps(S_TP, s)] = PS[ps(CUR, i)];
}

// back from scratch (x* to S_P0; S_TP stays as the skin reference) and each slot's cell
@compute @workgroup_size(256)
fn k_unscratch(@builtin(global_invocation_id) gid: vec3u) {
  let s = gid.x;
  if (s >= N() || gate_closed()) { return; }
  let p = PS[ps(S_TP, s)];
  PS[ps(S_X, s)] = PS[ps(S_TX, s)];
  PS[ps(S_V, s)] = PS[ps(S_TV, s)];
  PS[ps(S_P0, s)] = p;
  I[U.io.x + s] = cell_of(p);
}

// neighbours of x* within h + skin (slots are in cell order, so a cell row is one contiguous slot range). The count
// is the full count: a particle over maxn scans its cells instead (nb_open), and is counted.
@compute @workgroup_size(256)
fn k_neighbours(@builtin(global_invocation_id) gid: vec3u) {
  let n = N();
  let i = gid.x;
  if (i >= n || gate_closed()) { return; }
  let xi = PS[ps(S_P0, i)];
  let c = i32(I[U.io.x + i]);
  let maxn = U.sz.y;
  let rsq = U.ph5.z;
  var cnt = 0u;
  for (var oy = -1; oy <= 1; oy++) {
    let cc = c + oy * i32(U.sz.z);
    let b = cell_begin(u32(cc - 1));
    let e = cell_begin(u32(cc + 1)) + u32(atomicLoad(&A[u32(cc + 1)]));
    for (var j = b; j < e; j++) {
      if (j == i) { continue; }
      let d = xi - PS[ps(S_P0, j)];
      if (d.x * d.x + d.y * d.y < rsq) {
        if (cnt < maxn) { I[U.io.w + cnt * n + i] = j; }
        cnt++;
      }
    }
  }
  I[U.io.z + i] = cnt;
  atomicMax(&A[nbc(NB_MAX)], i32(cnt));
  if (cnt > maxn) {
    atomicAdd(&A[nbc(NB_OVER)], 1);
    atomicAdd(&A[nbc(NB_DROP)], i32(cnt - maxn));
  }
}

// rebuild check (one thread): open the gate when a particle moved past skin / 2 since the last build
@compute @workgroup_size(1)
fn k_gate() {
  let open = atomicExchange(&A[nbc(NB_PEND)], 0) > 0;
  atomicStore(&A[nbc(NB_GATE)], select(0, 1, open));
  if (open) { atomicAdd(&A[nbc(NB_REBUILD)], 1); }
}

// ------------------------------------------------------------------------------------------- density constraint

// lambda_i = -C_i / (sum_k |grad_k C_i|^2 + eps), C_i = max(rho_i / rho0 + fill_i - 1, 0)
@compute @workgroup_size(256)
fn k_lambda(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let xi = PS[ps(CUR, i)];
  let nb = nb_open(i);
  let inv_h = U.ph1.y;
  let ir = U.ph2.y;
  var sum = 1.0;   // self
  var own = vec2f(0.0);
  var sq = 0.0;
  for (var k = 0u; k < nb.cnt; k++) {
    let j = nb_at(nb, i, k);
    if (j == i) { continue; }
    let d = xi - PS[ps(CUR, j)];
    let d2 = dot(d, d);
    if (d2 < U.ph1.z) {
      let r = sqrt(d2 + 1e-30);
      sum += shape(r * inv_h);
      let g = grad_w(d, r) * ir;
      own += g;
      sq += dot(g, g);
    }
  }
  let fl = fill(xi);
  let C = U.ph1.w * sum * ir + fl.x - 1.0;
  own += fl.yz;
  var lam = 0.0;
  if (C > 0.0) { lam = -C / (dot(own, own) + sq + U.ph2.z); }
  F[U.fo.x + i] = lam;
}

// x*_i += omega [sum_j (lambda_i + lambda_j + s_corr) grad W_ij / rho0 + lambda_i grad fill_i], projected; counts a
// particle that has moved past skin / 2 from the list positions
@compute @workgroup_size(256)
fn k_delta(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let xi = PS[ps(CUR, i)];
  let nb = nb_open(i);
  let li = F[U.fo.x + i];
  let inv_h = U.ph1.y;
  var dp = vec2f(0.0);
  for (var k = 0u; k < nb.cnt; k++) {
    let j = nb_at(nb, i, k);
    if (j == i) { continue; }
    let d = xi - PS[ps(CUR, j)];
    let d2 = dot(d, d);
    if (d2 < U.ph1.z) {
      let r = sqrt(d2 + 1e-30);
      let ratio = shape(r * inv_h) * U.ph4.w;
      let r2 = ratio * ratio;
      let scorr = -U.ph4.z * r2 * r2;
      dp += (li + F[U.fo.x + j] + scorr) * grad_w(d, r);
    }
  }
  dp *= U.ph2.y;
  dp += li * fill(xi).yz;
  dp *= U.ph2.w;
  let len = length(dp);
  if (len > U.ph3.z) { dp *= U.ph3.z / len; }
  let other = select(S_P0, S_P1, CUR == S_P0);
  let p = project(xi + dp);
  PS[ps(other, i)] = p;
  let m = p - PS[ps(S_TP, i)];
  if (U.ph5.w > 0.0 && dot(m, m) > U.ph5.w) {
    atomicAdd(&A[nbc(NB_STALE)], 1);
    atomicAdd(&A[nbc(NB_PEND)], 1);
  }
}

// v = (x* - x) / dt, x = x*
@compute @workgroup_size(256)
fn k_velocity(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let p = PS[ps(CUR, i)];
  PS[ps(S_V, i)] = (p - PS[ps(S_X, i)]) * U.ph0.z;
  PS[ps(S_X, i)] = p;
}

// ------------------------------------------------------------------------------------------- viscosity, vorticity

// curl of v (2D scalar): omega_i = sum_j (v_j - v_i) x grad W_ij / rho0
@compute @workgroup_size(256)
fn k_curl(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let xi = PS[ps(S_X, i)];
  let vi = PS[ps(S_V, i)];
  let nb = nb_open(i);
  var w = 0.0;
  for (var k = 0u; k < nb.cnt; k++) {
    let j = nb_at(nb, i, k);
    if (j == i) { continue; }
    let d = xi - PS[ps(S_X, j)];
    let d2 = dot(d, d);
    if (d2 < U.ph1.z) {
      let r = sqrt(d2 + 1e-30);
      let g = grad_w(d, r);
      let dv = PS[ps(S_V, j)] - vi;
      w += dv.x * g.y - dv.y * g.x;
    }
  }
  F[U.fo.y + i] = w * U.ph2.y;
}

// XSPH: v_i += c sum_j (v_j - v_i) W_ij / rho0; vorticity confinement: v_i += dt eps (N x omega_i),
// N = grad|omega| / |grad|omega||. FLAG_DIAG: accumulates the kinetic energy change and the energy before.
@compute @workgroup_size(256)
fn k_viscous(@builtin(global_invocation_id) gid: vec3u) {
  let n = N();
  let i = gid.x;
  if (i >= n) { return; }
  let xi = PS[ps(S_X, i)];
  let vi = PS[ps(S_V, i)];
  let nb = nb_open(i);
  let inv_h = U.ph1.y;
  var acc = vec2f(0.0);
  var eta = vec2f(0.0);
  for (var k = 0u; k < nb.cnt; k++) {
    let j = nb_at(nb, i, k);
    if (j == i) { continue; }
    let d = xi - PS[ps(S_X, j)];
    let d2 = dot(d, d);
    if (d2 < U.ph1.z) {
      let r = sqrt(d2 + 1e-30);
      acc += shape(r * inv_h) * (PS[ps(S_V, j)] - vi);
      eta += abs(F[U.fo.y + j]) * grad_w(d, r);
    }
  }
  var v = vi + U.ph4.x * U.ph1.w * U.ph2.y * acc;
  let el = length(eta);
  if (U.ph4.y > 0.0 && el > 1e-12) {
    let nn = eta / el;
    let w = F[U.fo.y + i];
    v += U.ph0.y * U.ph4.y * vec2f(nn.y * w, -nn.x * w);
  }
  PS[ps(S_VS, i)] = v;
  if ((U.sz2.w & FLAG_DIAG) != 0u) {
    let D = U.fo2.x;
    F[D + 6u * n + i] += 0.5 * (dot(v, v) - dot(vi, vi));
    F[D + 7u * n + i] += 0.5 * dot(vi, vi);
  }
}

@compute @workgroup_size(256)
fn k_commit_v(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i < N()) { PS[ps(S_V, i)] = PS[ps(S_VS, i)]; }
}

// ------------------------------------------------------------------------------------------- stats

var<workgroup> st_a: array<f32, 256>;
var<workgroup> st_b: array<f32, 256>;
var<workgroup> st_c: array<f32, 256>;
var<workgroup> st_d: array<f32, 256>;

// per-workgroup sums of |v|^2 / 2, y, isolated particles, and the max speed
@compute @workgroup_size(256)
fn k_stats_part(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) t: u32,
                @builtin(workgroup_id) wid: vec3u) {
  let n = N();
  let i = gid.x;
  var ke = 0.0;
  var y = 0.0;
  var iso = 0.0;
  var vm = 0.0;
  if (i < n) {
    let v = PS[ps(S_V, i)];
    let x = PS[ps(S_X, i)];
    ke = 0.5 * dot(v, v);
    vm = length(v);
    y = x.y;
    let s = U.ph5.x;
    let r2 = 2.25 * s * s;
    let nb = nb_open(i);
    var close = 0u;
    for (var k = 0u; k < nb.cnt; k++) {
      let j = nb_at(nb, i, k);
      if (j == i) { continue; }
      let d = x - PS[ps(S_X, j)];
      if (dot(d, d) < r2) { close++; }
    }
    iso = select(0.0, 1.0, close < 2u);
  }
  st_a[t] = ke;
  st_b[t] = y;
  st_c[t] = iso;
  st_d[t] = vm;
  workgroupBarrier();
  for (var o = 128u; o > 0u; o >>= 1u) {
    if (t < o) {
      st_a[t] += st_a[t + o];
      st_b[t] += st_b[t + o];
      st_c[t] += st_c[t + o];
      st_d[t] = max(st_d[t], st_d[t + o]);
    }
    workgroupBarrier();
  }
  if (t == 0u) {
    let p = U.fo.z + 4u * wid.x;
    F[p] = st_a[0];
    F[p + 1u] = st_b[0];
    F[p + 2u] = st_c[0];
    F[p + 3u] = st_d[0];
  }
}

// totals of k_stats_part, and the NB_* counters as f32 at EX_NB (NB_MAX restarts each frame)
@compute @workgroup_size(256)
fn k_stats_total(@builtin(local_invocation_index) t: u32) {
  var ke = 0.0;
  var y = 0.0;
  var iso = 0.0;
  var vm = 0.0;
  for (var b = t; b < U.sz2.y; b += 256u) {
    let p = U.fo.z + 4u * b;
    ke += F[p];
    y += F[p + 1u];
    iso += F[p + 2u];
    vm = max(vm, F[p + 3u]);
  }
  st_a[t] = ke;
  st_b[t] = y;
  st_c[t] = iso;
  st_d[t] = vm;
  workgroupBarrier();
  for (var o = 128u; o > 0u; o >>= 1u) {
    if (t < o) {
      st_a[t] += st_a[t + o];
      st_b[t] += st_b[t + o];
      st_c[t] += st_c[t + o];
      st_d[t] = max(st_d[t], st_d[t + o]);
    }
    workgroupBarrier();
  }
  if (t == 0u) {
    let e = U.fo.w;
    let inv_n = U.ph5.y;
    F[e + EX_KIN] = st_a[0] * inv_n;
    F[e + EX_MY] = st_b[0] * inv_n;
    F[e + EX_SPRAY] = st_c[0] * inv_n;
    F[e + EX_VMAX] = st_d[0];
    let frame_max = atomicExchange(&A[nbc(NB_MAX)], 0);
    atomicMax(&A[nbc(NB_MAXALL)], frame_max);
    F[e + EX_NB + NB_MAX] = f32(frame_max);
    for (var k = 1u; k < 8u; k++) { F[e + EX_NB + k] = f32(atomicLoad(&A[nbc(k)])); }
  }
}

// ------------------------------------------------------------------------------------------- audit diagnostics
// Brute force over all particles (O(n^2), shared-memory tiles): only dispatched in audit runs (PBF_AUDIT.md).

var<workgroup> tile: array<vec2f, 256>;

// before a lambda: the true neighbours of x*_i within h against the ones the solver visits. Accumulates per slot
// (F at U.fo2.x, field f at f n + i): 0 true pairs, 1 missing pairs, 2 true kernel weight sum W, 3 missing W,
// 4 list pairs whose partner's list lacks i (asymmetric), 5 max true count
@compute @workgroup_size(256)
fn k_diag_pairs(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) t: u32) {
  let n = N();
  let i = gid.x;
  let live = i < n;
  let h = U.ph1.x;
  let inv_h = U.ph1.y;
  var xi = vec2f(0.0);
  if (live) { xi = PS[ps(CUR, i)]; }
  var nt = 0u;
  var wt = 0.0;
  for (var base = 0u; base < n; base += 256u) {
    if (base + t < n) { tile[t] = PS[ps(CUR, base + t)]; }
    workgroupBarrier();
    if (live) {
      let m = min(256u, n - base);
      for (var k = 0u; k < m; k++) {
        if (base + k == i) { continue; }
        let d = xi - tile[k];
        let r = sqrt(d.x * d.x + d.y * d.y + 1e-30);
        if (r < h) {
          nt++;
          wt += shape(r * inv_h);
        }
      }
    }
    workgroupBarrier();
  }
  if (!live) { return; }
  let nb = nb_open(i);
  var nl = 0u;
  var wl = 0.0;
  var asym = 0u;
  for (var k = 0u; k < nb.cnt; k++) {
    let j = nb_at(nb, i, k);
    if (j == i) { continue; }
    let d = xi - PS[ps(CUR, j)];
    let r = sqrt(d.x * d.x + d.y * d.y + 1e-30);
    if (r < h) {
      nl++;
      wl += shape(r * inv_h);
      if (nb.list) {
        let cj = I[U.io.z + j];
        var found = cj > U.sz.y;   // j scans its cells: it sees i
        for (var q = 0u; q < min(cj, U.sz.y) && !found; q++) { found = I[U.io.w + q * n + j] == i; }
        if (!found) { asym++; }
      }
    }
  }
  let D = U.fo2.x;
  F[D + i] += f32(nt);
  F[D + n + i] += f32(nt - nl);
  F[D + 2u * n + i] += wt;
  F[D + 3u * n + i] += wt - wl;
  F[D + 4u * n + i] += f32(asym);
  F[D + 5u * n + i] = max(F[D + 5u * n + i], f32(nt));
}

// after the frame, per slot (F at U.fo2.y, field f at f n + i): 0 signed density constraint rho / rho0 + fill - 1,
// 1 nearest-neighbour distance, 2 neighbours within 1.5 spacings, 3 neighbours within h
@compute @workgroup_size(256)
fn k_diag_state(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) t: u32) {
  let n = N();
  let i = gid.x;
  let live = i < n;
  let h = U.ph1.x;
  let inv_h = U.ph1.y;
  let s = U.ph5.x;
  var xi = vec2f(0.0);
  if (live) { xi = PS[ps(S_X, i)]; }
  var sum = 1.0;
  var dmin = 1e30;
  var close = 0u;
  var nt = 0u;
  for (var base = 0u; base < n; base += 256u) {
    if (base + t < n) { tile[t] = PS[ps(S_X, base + t)]; }
    workgroupBarrier();
    if (live) {
      let m = min(256u, n - base);
      for (var k = 0u; k < m; k++) {
        if (base + k == i) { continue; }
        let d = xi - tile[k];
        let r = sqrt(d.x * d.x + d.y * d.y + 1e-30);
        dmin = min(dmin, r);
        if (r < 1.5 * s) { close++; }
        if (r < h) {
          nt++;
          sum += shape(r * inv_h);
        }
      }
    }
    workgroupBarrier();
  }
  if (!live) { return; }
  let E = U.fo2.y;
  F[E + i] = U.ph1.w * sum * U.ph2.y + fill(xi).x - 1.0;
  F[E + n + i] = dmin;
  F[E + 2u * n + i] = f32(close);
  F[E + 3u * n + i] = f32(nt);
}
