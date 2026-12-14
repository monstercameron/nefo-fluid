// Classical Position Based Fluids (Macklin & Mueller 2013) in WGSL: the reference water solver of the demo.
// Same tank, particle spacing, gravity, Wendland C2 kernel (support 2.6 spacings), lattice rest density and wall fill
// as the learned scenes (sim/fluid.py); its own small module and buffers (fluid.js PBFEngine), drawn by the same
// renderer (positions in PS[0, n), velocities in PS[n, 2n)).
//
// Per 60 Hz frame: optional pointer poke, then S substeps of
//   tick (substep time) -> predict (v += g dt, x* = x + v dt, project walls and obstacles, count cells)
//   -> scan + scatter (counting sort of x*, x, v into cell order) -> neighbours (r < h, ELL lists)
//   -> I x [lambda (one-sided density constraint, relaxation eps), delta (lambda_i + lambda_j + s_corr, wall fill
//      gradient, projection)]   (Jacobi, ping-pong between two position segments)
//   -> velocity v = (x* - x) / dt -> curl (vorticity) -> XSPH viscosity + vorticity confinement.
//
// Buffers: U uniform, PS vec2 segments, I u32 (sort, neighbours), A i32 atomics (cell counts), F f32 (lambda,
// curl, reduction partials, demo scalars).

const S_X: u32 = 0u;    // positions (drawn)
const S_V: u32 = 1u;    // velocities (drawn)
const S_P0: u32 = 2u;   // predicted positions, ping
const S_P1: u32 = 3u;   // pong
const S_TX: u32 = 4u;   // sort scratch: x, v, x*
const S_TV: u32 = 5u;
const S_TP: u32 = 6u;
const S_VS: u32 = 7u;   // smoothed velocities
const NWALL: u32 = 8u;
const NOBST: u32 = 4u;

// demo scalars in F at U.fo.w (same slots as shaders/extras.wgsl EX_* where they overlap)
const EX_TIME: u32 = 0u;     // substep clock (s), advanced by k_tick
const EX_KIN: u32 = 2u;      // mean |v|^2 / 2
const EX_MY: u32 = 3u;       // mean height
const EX_SPRAY: u32 = 4u;    // isolated fraction (< 2 neighbours within 1.5 spacings)
const EX_VMAX: u32 = 5u;     // max speed (m/s)
const EX_POKE: u32 = 8u;     // host: centre x, y, radius, cursor velocity x, y (m/s), outward burst (m/s), pull

struct Params {
  sz: vec4<u32>,      // n, maxn, gnx, gny
  sz2: vec4<u32>,     // cells, workgroups over n, obstacles, 0
  io: vec4<u32>,      // I: cellof, rank, nbcnt, nb
  io2: vec4<u32>,     // I: gstart, gbsum, 0, 0
  fo: vec4<u32>,      // F: lambda, curl, partials, scalars
  ph0: vec4f,         // gcell, dt (substep), inv_dt, gravity
  ph1: vec4f,         // h, inv_h, hsq, wC = 7 / (pi h^2)
  ph2: vec4f,         // gradC = -140 / (pi h^4), inv_rho0, relaxation eps, omega (under-relaxation)
  ph3: vec4f,         // tank_w, wall radius r, max move per iteration, max speed
  ph4: vec4f,         // xsph c, vorticity eps, s_corr k (lambda units), 1 / shape(dq)
  ph5: vec4f,         // spacing, inv_n, 0, 0
  wf0: vec4f,         // wall fill polynomial (sim/fluid.py WALL_FILL)
  wf1: vec4f,
  ob: array<vec4f, 8>,   // obstacle o: [2o] centre x, y, half w, half h; [2o+1] angle, sway dx, period, phase
}

@group(0) @binding(0) var<uniform> U: Params;
@group(0) @binding(1) var<storage, read_write> PS: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> I: array<u32>;
@group(0) @binding(3) var<storage, read_write> A: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> F: array<f32>;

override CUR: u32 = 2u;     // lambda / delta / velocity: the segment holding the current x* (S_P0 or S_P1)

fn N() -> u32 { return U.sz.x; }
fn ps(seg: u32, i: u32) -> u32 { return seg * U.sz.x + i; }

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

fn sim_time() -> f32 { return F[U.fo.w + EX_TIME]; }

// signed distance of p to obstacle o at time t, and its outward unit normal: (d, nx, ny)
fn obstacle(o: u32, p: vec2f, t: f32) -> vec3f {
  let a = U.ob[2u * o];
  let b = U.ob[2u * o + 1u];
  var c = a.xy;
  if (b.z > 0.0) { c.x += b.y * sin(6.283185307 * t / b.z + b.w); }
  let ca = cos(b.x);
  let sa = sin(b.x);
  let r = p - c;
  let l = vec2f(ca * r.x + sa * r.y, -sa * r.x + ca * r.y);
  let q = abs(l) - a.zw;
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
  return vec3f(d, ca * nl.x - sa * nl.y, sa * nl.x + ca * nl.y);
}

// hard boundary: tank box [r, tw - r] x [r, inf), then every obstacle at distance >= r
fn project(p0: vec2f) -> vec2f {
  let r = U.ph3.y;
  let tw = U.ph3.x;
  var p = vec2f(clamp(p0.x, r, tw - r), max(p0.y, r));
  let t = sim_time();
  for (var o = 0u; o < U.sz2.z; o++) {
    let s = obstacle(o, p, t);
    if (s.x < r) { p += (r - s.x) * s.yz; }
  }
  return vec2f(clamp(p.x, r, tw - r), max(p.y, r));
}

// wall + obstacle fill (inclusion-exclusion, sim/fluid.py walls_fill) and its gradient: (fill, gx, gy)
fn fill(p: vec2f) -> vec3f {
  let tw = U.ph3.x;
  let S = wall_fill(p.x) + wall_fill(tw - p.x);
  let Fl = wall_fill(p.y);
  var f = S + Fl - S * Fl;
  var g = vec2f((wall_fill_grad(p.x) - wall_fill_grad(tw - p.x)) * (1.0 - Fl), wall_fill_grad(p.y) * (1.0 - S));
  let t = sim_time();
  for (var o = 0u; o < U.sz2.z; o++) {
    let s = obstacle(o, p, t);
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

@compute @workgroup_size(256)
fn k_clear_cells(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < U.sz2.x) { atomicStore(&A[gid.x], 0); }
  if (gid.x == 0u) { F[U.fo.w + EX_TIME] += U.ph0.y; }   // substep clock: obstacles move to the substep's end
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

var<workgroup> scan_s: array<u32, 256>;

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

// exclusive scan of the cell counts, 4096 per workgroup; block totals to gbsum (fluid.wgsl k_scan_blocks)
@compute @workgroup_size(256)
fn k_scan_blocks(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u) {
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

// particle i -> its cell-order slot in the scratch segments
@compute @workgroup_size(256)
fn k_scatter(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let s = cell_begin(I[U.io.x + i]) + I[U.io.y + i];
  PS[ps(S_TX, s)] = PS[ps(S_X, i)];
  PS[ps(S_TV, s)] = PS[ps(S_V, i)];
  PS[ps(S_TP, s)] = PS[ps(S_P0, i)];
}

@compute @workgroup_size(256)
fn k_unscratch(@builtin(global_invocation_id) gid: vec3u) {
  let s = gid.x;
  if (s >= N()) { return; }
  PS[ps(S_X, s)] = PS[ps(S_TX, s)];
  PS[ps(S_V, s)] = PS[ps(S_TV, s)];
  PS[ps(S_P0, s)] = PS[ps(S_TP, s)];
}

// neighbours of x* within h (slots are in cell order, so a cell row is one contiguous slot range)
@compute @workgroup_size(256)
fn k_neighbours(@builtin(global_invocation_id) gid: vec3u) {
  let n = N();
  let i = gid.x;
  if (i >= n) { return; }
  let xi = PS[ps(S_P0, i)];
  let c = i32(cell_of(xi));
  let maxn = U.sz.y;
  let hsq = U.ph1.z;
  var cnt = 0u;
  for (var oy = -1; oy <= 1; oy++) {
    let cc = c + oy * i32(U.sz.z);
    let b = cell_begin(u32(cc - 1));
    let e = cell_begin(u32(cc + 1)) + u32(atomicLoad(&A[u32(cc + 1)]));
    for (var j = b; j < e; j++) {
      if (j == i) { continue; }
      let d = xi - PS[ps(S_P0, j)];
      if (d.x * d.x + d.y * d.y < hsq && cnt < maxn) {
        I[U.io.w + cnt * n + i] = j;
        cnt++;
      }
    }
  }
  I[U.io.z + i] = cnt;
}

// ------------------------------------------------------------------------------------------- density constraint

// lambda_i = -C_i / (sum_k |grad_k C_i|^2 + eps), C_i = max(rho_i / rho0 + fill_i - 1, 0)
@compute @workgroup_size(256)
fn k_lambda(@builtin(global_invocation_id) gid: vec3u) {
  let n = N();
  let i = gid.x;
  if (i >= n) { return; }
  let xi = PS[ps(CUR, i)];
  let cnt = I[U.io.z + i];
  let inv_h = U.ph1.y;
  let ir = U.ph2.y;
  var sum = 1.0;   // self
  var own = vec2f(0.0);
  var sq = 0.0;
  for (var k = 0u; k < cnt; k++) {
    let d = xi - PS[ps(CUR, I[U.io.w + k * n + i])];
    let r = sqrt(d.x * d.x + d.y * d.y + 1e-30);
    if (r < U.ph1.x) {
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

// x*_i += omega [sum_j (lambda_i + lambda_j + s_corr) grad W_ij / rho0 + lambda_i grad fill_i], projected
@compute @workgroup_size(256)
fn k_delta(@builtin(global_invocation_id) gid: vec3u) {
  let n = N();
  let i = gid.x;
  if (i >= n) { return; }
  let xi = PS[ps(CUR, i)];
  let cnt = I[U.io.z + i];
  let li = F[U.fo.x + i];
  let inv_h = U.ph1.y;
  var dp = vec2f(0.0);
  for (var k = 0u; k < cnt; k++) {
    let j = I[U.io.w + k * n + i];
    let d = xi - PS[ps(CUR, j)];
    let r = sqrt(d.x * d.x + d.y * d.y + 1e-30);
    if (r < U.ph1.x) {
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
  PS[ps(other, i)] = project(xi + dp);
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
  let n = N();
  let i = gid.x;
  if (i >= n) { return; }
  let xi = PS[ps(S_X, i)];
  let vi = PS[ps(S_V, i)];
  let cnt = I[U.io.z + i];
  var w = 0.0;
  for (var k = 0u; k < cnt; k++) {
    let j = I[U.io.w + k * n + i];
    let d = xi - PS[ps(S_X, j)];
    let r = sqrt(d.x * d.x + d.y * d.y + 1e-30);
    if (r < U.ph1.x) {
      let g = grad_w(d, r);
      let dv = PS[ps(S_V, j)] - vi;
      w += dv.x * g.y - dv.y * g.x;
    }
  }
  F[U.fo.y + i] = w * U.ph2.y;
}

// XSPH: v_i += c sum_j (v_j - v_i) W_ij / rho0; vorticity confinement: v_i += dt eps (N x omega_i),
// N = grad|omega| / |grad|omega||
@compute @workgroup_size(256)
fn k_viscous(@builtin(global_invocation_id) gid: vec3u) {
  let n = N();
  let i = gid.x;
  if (i >= n) { return; }
  let xi = PS[ps(S_X, i)];
  let vi = PS[ps(S_V, i)];
  let cnt = I[U.io.z + i];
  let inv_h = U.ph1.y;
  var acc = vec2f(0.0);
  var eta = vec2f(0.0);
  for (var k = 0u; k < cnt; k++) {
    let j = I[U.io.w + k * n + i];
    let d = xi - PS[ps(S_X, j)];
    let r = sqrt(d.x * d.x + d.y * d.y + 1e-30);
    if (r < U.ph1.x) {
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
    let cnt = I[U.io.z + i];
    var close = 0u;
    for (var k = 0u; k < cnt; k++) {
      let d = x - PS[ps(S_X, I[U.io.w + k * n + i])];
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
  }
}
