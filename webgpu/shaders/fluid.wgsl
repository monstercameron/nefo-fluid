// NeFO-fluid learned time step in WGSL: a port of engine/kernels.cu (the verified CUDA/PTX engine) to WebGPU.
//
// The same source runs in the browser (Dawn) and natively (wgpu / Vulkan). Hosts build the module as
//   header (enable directives, chosen by the device features) + one row-reduction snippet (rowsum_sg.wgsl when
//   subgroups of size 32 exist, else rowsum_wg.wgsl) + this file,
// and read the Params field order from the struct below (every field is a vec4 or the blk array, so the
// uniform layout is a plain sequence of 16-byte slots).
//
// Buffers (one bind group, bound once per pass):
//   U  uniform Params           W  weights (vec2 units, exported by export.py)
//   PS particle vec2 segments    I  u32 segments (sort, neighbours, coarse lists)
//   A  i32 atomics (cell counts, coarse maps / counts / sizes)
//   F  f32 (pressure, neighbour weights, reduction partials, scalars)
//   C  vec2 (coarse means and deltas, fp32)      X  packed fp16 activations (vec4<u32> = 8 halves)
//
// GNN tiles: 32 rows x 96 columns per workgroup of 128 invocations. Invocation t: half-warp row group
// rg = t / 16 owns rows 4rg..4rg+3; l = t % 16 owns the column pairs p = l, l + 16, l + 32 (columns 2p, 2p+1).
// So every thread holds 4 rows x 6 columns (a Frag of 12 vec2, fp32) and can pack column pairs to fp16 directly.
// Matmul inputs live in workgroup memory transposed (TA/TH: [k][row], 9 vec4 = 36 floats per k), so the 4 rows
// of a thread at one k are one broadcast vec4 load; weights are read coalesced from W ([in][out] layout).

const WIDTH: u32 = 96u;
const RW: u32 = 12u;      // vec4<u32> per fp16 activation row
const TS: u32 = 9u;       // vec4 per k of a transposed tile
const ROWS: u32 = 32u;    // rows per GNN tile
const NWALL: u32 = 8u;
const TINY: f32 = 1.17549435e-38;

struct Params {
  blk: array<vec4<u32>, 15>,   // per block b: [3b] n1g n1b n2g n2b, [3b+1] Wp pb W1 b1, [3b+2] W2 b2 back backb
  sz: vec4<u32>,      // n, maxn, gnx, gny
  sz2: vec4<u32>,     // cells, nlev, use_visc, cscan (nlev * n)
  tl: vec4<u32>,      // tiles, tile workgroups, particle workgroups (256), 0
  cnx: vec4<u32>,
  cny: vec4<u32>,
  ccell: vec4<f32>,
  ph0: vec4<f32>,     // gcell, dt, inv_dt, inv_dt2
  ph1: vec4<f32>,     // h, inv_h, hsq, wC
  ph2: vec4<f32>,     // gradC, inv_rho0, k, kw
  ph3: vec4<f32>,     // visc, tank_w, wall_r, limit
  ph4: vec4<f32>,     // max_log, grav_dt2, inv_n, 0
  wf0: vec4<f32>,
  wf1: vec4<f32>,
  io0: vec4<u32>,     // I: perm, tperm, cellof, rank
  io1: vec4<u32>,     // sorted, nbcnt, nb, vnbcnt
  io2: vec4<u32>,     // vnb, cof (+L n), crank (+L n), cstart (+L n)
  io3: vec4<u32>,     // cmem (+L n), ckey (+L n), gstart, gbsum
  io4: vec4<u32>,     // cbsum, 0, 0, 0
  ao: vec4<u32>,      // A: gcount, ccount (+L), cprev (+L), max neighbour count
  ao2: vec4<u32>,     // csize (+L n), 0, 0, 0
  cmap: vec4<u32>,    // A: coarse map per level
  fo: vec4<u32>,      // F: pres, nbw, vnbw, gradient partials
  fo2: vec4<u32>,     // pooled partials, scalars (red), 0, 0
  cmean: vec4<u32>,   // C (vec2 units) per level
  cdelta: vec4<u32>,  // C per level
  xo: vec4<u32>,      // X (vec4<u32> units): h0, y0, h2, y4
  cy: vec4<u32>,      // X per level
  wo0: vec4<u32>,     // W (vec2 units): e1, e1b, e2, e2b
  wo1: vec4<u32>,     // onw, onb, d1, d1b
  wo2: vec4<u32>,     // d2, d2b, s1, s1b
  wo3: vec4<u32>,     // s2, s2b, 0, 0
}

@group(0) @binding(0) var<uniform> U: Params;
@group(0) @binding(1) var<storage, read> W: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> PS: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> I: array<u32>;
@group(0) @binding(4) var<storage, read_write> A: array<atomic<i32>>;
@group(0) @binding(5) var<storage, read_write> F: array<f32>;
@group(0) @binding(6) var<storage, read_write> C: array<vec2f>;
@group(0) @binding(7) var<storage, read_write> X: array<vec4<u32>>;

override USE_X: u32 = 1u;   // sort / neighbours on the step-start positions (1) or the candidate (0)
override SCAN: u32 = 0u;    // 0: fine-grid cell counts, 1: coarse cell sizes
override VIS: u32 = 0u;     // 1: neighbours for viscosity (step start, weights only); 2: candidate, no coarse claims
override LVL: u32 = 0u;     // coarse level

// particle vec2 segments (index seg * n + i)
const S_X: u32 = 0u;
const S_V: u32 = 1u;
const S_PV: u32 = 2u;
const S_CAND: u32 = 3u;
const S_XT: u32 = 4u;
const S_G: u32 = 5u;
const S_LG: u32 = 6u;
const S_LU: u32 = 7u;
const S_DIR: u32 = 8u;
const S_GPOS: u32 = 9u;
const S_TX: u32 = 10u;   // reorder scratch: x v pv lg lu
const S_TV: u32 = 11u;
const S_TPV: u32 = 12u;
const S_TLG: u32 = 13u;
const S_TLU: u32 = 14u;
// F scalars (offset fo2.y)
const R_LS: u32 = 0u;     // stored log scale (2)
const R_SC: u32 = 2u;     // step scale exp(log scale) (2)
const R_RMS: u32 = 4u;    // gradient rms
const R_US: u32 = 5u;     // update feature scale (2)

fn N() -> u32 { return U.sz.x; }
fn ps(seg: u32, i: u32) -> u32 { return seg * U.sz.x + i; }
fn tanh_s(x: f32) -> f32 { return tanh(clamp(x, -15.0, 15.0)); }   // some backends' tanh is NaN for large |x|
fn silu(x: f32) -> f32 { return x / (1.0 + exp(-x)); }
fn soft_clip(v: vec2f) -> vec2f { return 10.0 * vec2f(tanh_s(v.x * 0.1), tanh_s(v.y * 0.1)); }

// erf: Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7); WGSL has no erf. GELU is the exact (erf) form.
fn erf_as(x: f32) -> f32 {
  let a = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * a);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
  return select(-y, y, x >= 0.0);
}
fn gelu(x: f32) -> f32 { return 0.5 * x * (1.0 + erf_as(x * 0.70710678118654752)); }

// ------------------------------------------------------------------------------------------- physics helpers

fn cell_of(p: vec2f) -> u32 {
  let nxi = i32(U.sz.z) - 2;
  let nyi = i32(U.sz.w) - 2;
  let cx = clamp(i32(p.x / U.ph0.x), 0, nxi - 1) + 1;
  let cy = clamp(i32(p.y / U.ph0.x), 0, nyi - 1) + 1;
  return u32(cy) * U.sz.z + u32(cx);
}

fn cell_begin(c: u32) -> u32 { return I[U.io3.z + c] + I[U.io3.w + (c >> 12u)]; }

// floor(a / b) of the real quotient (b > 0), like torch.div(..., rounding_mode="floor")
fn floor_div(a: f32, b: f32) -> f32 {
  var q = floor(a / b);
  let r = fma(-q, b, a);
  if (r < 0.0) { q -= 1.0; } else if (r >= b) { q += 1.0; }
  return q;
}

fn coarse_key(L: u32, p: vec2f) -> u32 {
  let c = U.ccell[L];
  let cx = clamp(i32(floor_div(p.x, c)), 0, i32(U.cnx[L]) - 3) + 1;
  let cy = clamp(i32(floor_div(p.y, c)), 0, i32(U.cny[L]) - 3) + 1;
  return u32(cy) * U.cnx[L] + u32(cx);
}

fn wf(p: u32) -> f32 { if (p < 4u) { return U.wf0[p]; } return U.wf1[p - 4u]; }

fn wall_fill(d: f32) -> f32 {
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

// ------------------------------------------------------------------------------------------- sort + scan

@compute @workgroup_size(256)
fn k_clear_cells(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < U.sz2.x) { atomicStore(&A[U.ao.x + gid.x], 0); }
}

@compute @workgroup_size(256)
fn k_cell_count(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  var p: vec2f;
  if (USE_X == 1u) { p = PS[ps(S_X, i)]; } else { p = PS[ps(S_CAND, i)]; }
  let c = cell_of(p);
  I[U.io0.z + i] = c;
  I[U.io0.w + i] = u32(atomicAdd(&A[U.ao.x + c], 1));
}

var<workgroup> scan_s: array<u32, 256>;

// exclusive prefix of v over the 256 invocations, and the total
fn wg_scan(v: u32, t: u32) -> vec2<u32> {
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

// exclusive scan, 4096 entries per workgroup (256 x 16); block totals to bsum
@compute @workgroup_size(256)
fn k_scan_blocks(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u) {
  let len = select(U.sz2.x, U.sz2.w, SCAN == 1u);
  let src = select(U.ao.x, U.ao2.x, SCAN == 1u);
  let dst = select(U.io3.z, U.io2.w, SCAN == 1u);
  let bs = select(U.io3.w, U.io4.x, SCAN == 1u);
  let base = wid.x * 4096u + t * 16u;
  var v: array<u32, 16>;
  var s = 0u;
  for (var q = 0u; q < 16u; q++) {
    var c = 0u;
    if (base + q < len) { c = u32(atomicLoad(&A[src + base + q])); }
    v[q] = c;
    s += c;
  }
  let r = wg_scan(s, t);
  var run = r.x;
  for (var q = 0u; q < 16u; q++) {
    if (base + q < len) { I[dst + base + q] = run; }
    run += v[q];
  }
  if (t == 0u) { I[bs + wid.x] = r.y; }
}

// exclusive scan of the block totals in place (one workgroup, <= 4096 blocks)
@compute @workgroup_size(256)
fn k_scan_top(@builtin(local_invocation_index) t: u32) {
  let len = select(U.sz2.x, U.sz2.w, SCAN == 1u);
  let bs = select(U.io3.w, U.io4.x, SCAN == 1u);
  let nb = (len + 4095u) / 4096u;
  let base = t * 16u;
  var v: array<u32, 16>;
  var s = 0u;
  for (var q = 0u; q < 16u; q++) {
    var c = 0u;
    if (base + q < nb) { c = I[bs + base + q]; }
    v[q] = c;
    s += c;
  }
  let r = wg_scan(s, t);
  var run = r.x;
  for (var q = 0u; q < 16u; q++) {
    if (base + q < nb) { I[bs + base + q] = run; }
    run += v[q];
  }
}

@compute @workgroup_size(256)
fn k_scatter(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let c = I[U.io0.z + i];
  let s = cell_begin(c) + I[U.io0.w + i];
  I[U.io1.x + s] = i;
  var p: vec2f;
  if (USE_X == 1u) { p = PS[ps(S_X, i)]; } else { p = PS[ps(S_CAND, i)]; }
  PS[ps(S_GPOS, s)] = p;
}

// per-step reorder: new slot s takes old slot sorted[s] (cell order of the step-start positions)
@compute @workgroup_size(256)
fn k_reorder_gather(@builtin(global_invocation_id) gid: vec3u) {
  let s = gid.x;
  if (s >= N()) { return; }
  let o = I[U.io1.x + s];
  PS[ps(S_TX, s)] = PS[ps(S_X, o)];
  PS[ps(S_TV, s)] = PS[ps(S_V, o)];
  PS[ps(S_TPV, s)] = PS[ps(S_PV, o)];
  PS[ps(S_TLG, s)] = PS[ps(S_LG, o)];
  PS[ps(S_TLU, s)] = PS[ps(S_LU, o)];
  I[U.io0.y + s] = I[U.io0.x + o];
}

// prepare_step: copy the reordered state back, inertial target, adaptive initial guess, box clamp
@compute @workgroup_size(256)
fn k_prepare(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let x = PS[ps(S_TX, i)];
  let v = PS[ps(S_TV, i)];
  let pv = PS[ps(S_TPV, i)];
  PS[ps(S_X, i)] = x;
  PS[ps(S_V, i)] = v;
  PS[ps(S_PV, i)] = pv;
  PS[ps(S_LG, i)] = PS[ps(S_TLG, i)];
  PS[ps(S_LU, i)] = PS[ps(S_TLU, i)];
  I[U.io0.x + i] = I[U.io0.y + i];
  let dt = U.ph0.y;
  let gdt2 = U.ph4.y;
  PS[ps(S_XT, i)] = vec2f(x.x + dt * v.x, x.y + dt * v.y - gdt2);
  let dy = clamp((pv.y - v.y) * dt, 0.0, gdt2);
  let gx = clamp(x.x + dt * v.x, 0.0, U.ph3.y);
  let gy = max(x.y + dt * v.y - dy, 0.0);
  PS[ps(S_CAND, i)] = vec2f(gx, gy);
}

// ------------------------------------------------------------------------------------------- neighbours

var<workgroup> wmax: atomic<u32>;

// exact r < h neighbours (column-major ELL + Wendland shape weights), density / compression, coarse-cell claims.
// VIS = 1: neighbours of the step-start positions, weights only.
@compute @workgroup_size(256)
fn k_neighbours(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) t: u32) {
  let n = N();
  let i = gid.x;
  if (t == 0u) { atomicStore(&wmax, 0u); }
  workgroupBarrier();
  if (i < n) {
    var xi: vec2f;
    if (VIS == 1u) { xi = PS[ps(S_X, i)]; } else { xi = PS[ps(S_CAND, i)]; }
    let c = i32(I[U.io0.z + i]);
    let nbo = select(U.io1.z, U.io2.x, VIS == 1u) + i;
    let nwo = select(U.fo.y, U.fo.z, VIS == 1u) + i;
    let maxn = U.sz.y;
    let hsq = U.ph1.z;
    let inv_h = U.ph1.y;
    var cnt = 0u;
    var sum = 0.0;
    for (var oy = -1; oy <= 1; oy++) {
      let cc = c + oy * i32(U.sz.z);
      let b = cell_begin(u32(cc - 1));
      let e = cell_begin(u32(cc + 1)) + u32(atomicLoad(&A[U.ao.x + u32(cc + 1)]));
      for (var s = b; s < e; s++) {
        let xj = PS[ps(S_GPOS, s)];
        let d = xi - xj;
        let r2 = d.x * d.x + d.y * d.y;
        if (r2 < hsq) {
          let j = I[U.io1.x + s];
          if (j != i) {
            let q = sqrt(r2 + 1e-30) * inv_h;
            let tq = max(1.0 - q, 0.0);
            let t2 = tq * tq;
            let shape = t2 * t2 * (1.0 + 4.0 * q);
            if (cnt < maxn) { I[nbo + cnt * n] = j; F[nwo + cnt * n] = shape; }
            sum += shape;
            cnt++;
          }
        }
      }
    }
    atomicMax(&wmax, cnt);
    cnt = min(cnt, maxn);
    if (VIS == 1u) {
      I[U.io1.w + i] = cnt;
    } else {
      I[U.io1.y + i] = cnt;
      let rho = U.ph1.w * (1.0 + sum);
      let S = wall_fill(xi.x) + wall_fill(U.ph3.y - xi.x);
      let Fl = wall_fill(xi.y);
      let Cc = rho * U.ph2.y + (S + Fl - S * Fl) - 1.0;
      F[U.fo.x + i] = max(Cc, 0.0);
      // claim coarse cells (compact ids on first touch)
      for (var L = 0u; L < select(U.sz2.y, 0u, VIS == 2u); L++) {   // VIS = 2 (Jacobi finish): no claims
        let slot = U.cmap[L] + coarse_key(L, xi);
        if (atomicLoad(&A[slot]) == -1) {
          loop {
            let r = atomicCompareExchangeWeak(&A[slot], -1, -2);
            if (r.exchanged) {
              let id = atomicAdd(&A[U.ao.y + L], 1);
              I[U.io3.y + L * n + u32(id)] = slot - U.cmap[L];
              atomicStore(&A[slot], id);
              break;
            }
            if (r.old_value != -1) { break; }
          }
        }
      }
    }
  }
  workgroupBarrier();
  if (t == 0u) { atomicMax(&A[U.ao.w], i32(atomicLoad(&wmax))); }
}

// ------------------------------------------------------------------------------------------- energy gradient

var<workgroup> red_a: array<f32, 256>;
var<workgroup> red_b: array<f32, 256>;

// analytic energy gradient; per-workgroup max |g| and sum g^2 -> F gradient partials
@compute @workgroup_size(256)
fn k_gradient(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) t: u32,
              @builtin(workgroup_id) wid: vec3u) {
  let n = N();
  let i = gid.x;
  var peak = 0.0;
  var sq = 0.0;
  if (i < n) {
    let xi = PS[ps(S_CAND, i)];
    let ti = PS[ps(S_XT, i)];
    var g = (xi - ti) * U.ph0.w;
    let pi = F[U.fo.x + i];
    let cnt = I[U.io1.y + i];
    let inv_h = U.ph1.y;
    var a = vec2f(0.0);
    for (var k = 0u; k < cnt; k++) {
      let j = I[U.io1.z + k * n + i];
      let d = xi - PS[ps(S_CAND, j)];
      let q = sqrt(d.x * d.x + d.y * d.y + 1e-30) * inv_h;
      let tq = max(1.0 - q, 0.0);
      a += ((pi + F[U.fo.x + j]) * (tq * tq * tq)) * d;
    }
    g += (U.ph2.z * U.ph2.y * U.ph2.x) * a;
    // wall fill (own density term) and soft walls
    let tw = U.ph3.y;
    let S = wall_fill(xi.x) + wall_fill(tw - xi.x);
    let Fl = wall_fill(xi.y);
    let dSx = wall_fill_grad(xi.x) - wall_fill_grad(tw - xi.x);
    let kp = U.ph2.z * pi;
    g.x += kp * dSx * (1.0 - Fl);
    g.y += kp * wall_fill_grad(xi.y) * (1.0 - S);
    let r = U.ph3.z;
    g.x += U.ph2.w * (-max(r - xi.x, 0.0) + max(r - (tw - xi.x), 0.0));
    g.y += U.ph2.w * (-max(r - xi.y, 0.0));
    if (U.sz2.z != 0u) {
      let si = PS[ps(S_X, i)];
      let di = xi - si;
      let vc = I[U.io1.w + i];
      var vv = vec2f(0.0);
      for (var k = 0u; k < vc; k++) {
        let j = I[U.io2.x + k * n + i];
        let w = F[U.fo.z + k * n + i];
        vv += w * (di - (PS[ps(S_CAND, j)] - PS[ps(S_X, j)]));
      }
      g += U.ph3.x * vv;
    }
    PS[ps(S_G, i)] = g;
    peak = max(abs(g.x), abs(g.y));
    sq = g.x * g.x + g.y * g.y;
  }
  red_a[t] = peak;
  red_b[t] = sq;
  workgroupBarrier();
  for (var o = 128u; o > 0u; o >>= 1u) {
    if (t < o) {
      red_a[t] = max(red_a[t], red_a[t + o]);
      red_b[t] = red_b[t] + red_b[t + o];
    }
    workgroupBarrier();
  }
  if (t == 0u) {
    F[U.fo.w + 2u * wid.x] = red_a[0];
    F[U.fo.w + 2u * wid.x + 1u] = red_b[0];
  }
}

// gradient rms and update scale for the features (one workgroup)
@compute @workgroup_size(256)
fn k_gstats(@builtin(local_invocation_index) t: u32) {
  var peak = 0.0;
  var sq = 0.0;
  for (var b = t; b < U.tl.z; b += 256u) {
    peak = max(peak, F[U.fo.w + 2u * b]);
    sq += F[U.fo.w + 2u * b + 1u];
  }
  red_a[t] = peak;
  red_b[t] = sq;
  workgroupBarrier();
  for (var o = 128u; o > 0u; o >>= 1u) {
    if (t < o) {
      red_a[t] = max(red_a[t], red_a[t + o]);
      red_b[t] = red_b[t] + red_b[t + o];
    }
    workgroupBarrier();
  }
  if (t == 0u) {
    let pk = red_a[0];
    let p1 = select(1.0, pk, pk > 0.0);
    let ms = max(red_b[0] / (p1 * p1) * (0.5 * U.ph4.z), TINY);
    let rb = U.fo2.y;
    F[rb + R_RMS] = max(pk * sqrt(ms), TINY);
    F[rb + R_US] = max(exp(F[rb + R_LS]), TINY);
    F[rb + R_US + 1u] = max(exp(F[rb + R_LS + 1u]), TINY);
  }
}

// ------------------------------------------------------------------------------------------- GNN tiles

alias Frag = array<vec2f, 12>;   // [row i (4)][pair j (3)] -> index 3 i + j

var<workgroup> TA: array<vec4f, 864>;   // A operand, transposed [k][row]
var<workgroup> TH: array<vec4f, 864>;   // MLP hidden chunk / encoder features, transposed

// acc[i][j] += sum_k TA[k][4 rg + i] * W[wofs + k * wstride + l + 16 j]   (vec2 columns); mm_TH reads TH
// (Naga cannot pass workgroup pointers to functions, hence one copy per tile)
fn mm_TA(K: u32, wofs: u32, wstride: u32, acc: ptr<function, Frag>, rg: u32, l: u32) {
  var wb = wofs + l;
  for (var k = 0u; k < K; k++) {
    let a = TA[k * TS + rg];
    let w0 = W[wb];
    let w1 = W[wb + 16u];
    let w2 = W[wb + 32u];
    (*acc)[0] += a.x * w0; (*acc)[1] += a.x * w1; (*acc)[2] += a.x * w2;
    (*acc)[3] += a.y * w0; (*acc)[4] += a.y * w1; (*acc)[5] += a.y * w2;
    (*acc)[6] += a.z * w0; (*acc)[7] += a.z * w1; (*acc)[8] += a.z * w2;
    (*acc)[9] += a.w * w0; (*acc)[10] += a.w * w1; (*acc)[11] += a.w * w2;
    wb += wstride;
  }
}

// same, reading TH
fn mm_TH(K: u32, wofs: u32, wstride: u32, acc: ptr<function, Frag>, rg: u32, l: u32) {
  var wb = wofs + l;
  for (var k = 0u; k < K; k++) {
    let a = TH[k * TS + rg];
    let w0 = W[wb];
    let w1 = W[wb + 16u];
    let w2 = W[wb + 32u];
    (*acc)[0] += a.x * w0; (*acc)[1] += a.x * w1; (*acc)[2] += a.x * w2;
    (*acc)[3] += a.y * w0; (*acc)[4] += a.y * w1; (*acc)[5] += a.y * w2;
    (*acc)[6] += a.z * w0; (*acc)[7] += a.z * w1; (*acc)[8] += a.z * w2;
    (*acc)[9] += a.w * w0; (*acc)[10] += a.w * w1; (*acc)[11] += a.w * w2;
    wb += wstride;
  }
}

fn bias_frag(ofs: u32, l: u32) -> Frag {
  let b0 = W[ofs + l];
  let b1 = W[ofs + l + 16u];
  let b2 = W[ofs + l + 32u];
  return Frag(b0, b1, b2, b0, b1, b2, b0, b1, b2, b0, b1, b2);
}

fn add_bias(x: ptr<function, Frag>, ofs: u32, l: u32) {
  let b0 = W[ofs + l];
  let b1 = W[ofs + l + 16u];
  let b2 = W[ofs + l + 32u];
  for (var i = 0u; i < 4u; i++) { (*x)[3u * i] += b0; (*x)[3u * i + 1u] += b1; (*x)[3u * i + 2u] += b2; }
}

// own columns -> transposed tile
fn put_TA(y: ptr<function, Frag>, rg: u32, l: u32) {
  for (var j = 0u; j < 3u; j++) {
    let c = 2u * (l + 16u * j);
    let a = (*y)[j];
    let b = (*y)[3u + j];
    let e = (*y)[6u + j];
    let f = (*y)[9u + j];
    TA[c * TS + rg] = vec4f(a.x, b.x, e.x, f.x);
    TA[(c + 1u) * TS + rg] = vec4f(a.y, b.y, e.y, f.y);
  }
}

// same into TH
fn put_TH(y: ptr<function, Frag>, rg: u32, l: u32) {
  for (var j = 0u; j < 3u; j++) {
    let c = 2u * (l + 16u * j);
    let a = (*y)[j];
    let b = (*y)[3u + j];
    let e = (*y)[6u + j];
    let f = (*y)[9u + j];
    TH[c * TS + rg] = vec4f(a.x, b.x, e.x, f.x);
    TH[(c + 1u) * TS + rg] = vec4f(a.y, b.y, e.y, f.y);
  }
}

// row mean and 1/std (biased variance, eps 1e-5) of the 4 own rows, over all 96 columns
fn row_norm_stats(x: ptr<function, Frag>, t: u32) -> array<vec4f, 2> {
  var s = vec4f(0.0);
  for (var i = 0u; i < 4u; i++) {
    let v = (*x)[3u * i] + (*x)[3u * i + 1u] + (*x)[3u * i + 2u];
    s[i] = v.x + v.y;
  }
  let m = rowsum16(s, t) * (1.0 / 96.0);
  var q = vec4f(0.0);
  for (var i = 0u; i < 4u; i++) {
    for (var j = 0u; j < 3u; j++) {
      let d = (*x)[3u * i + j] - vec2f(m[i]);
      q[i] += d.x * d.x + d.y * d.y;
    }
  }
  let v = rowsum16(q, t) * (1.0 / 96.0);
  return array<vec4f, 2>(m, inverseSqrt(v + vec4f(1e-5)));
}

// y = LayerNorm(x) with gamma / beta at W offsets
fn layer_norm(x: ptr<function, Frag>, gofs: u32, bofs: u32, t: u32, l: u32) -> Frag {
  let st = row_norm_stats(x, t);
  var y: Frag;
  for (var j = 0u; j < 3u; j++) {
    let g = W[gofs + l + 16u * j];
    let b = W[bofs + l + 16u * j];
    for (var i = 0u; i < 4u; i++) {
      y[3u * i + j] = ((*x)[3u * i + j] - vec2f(st[0][i])) * st[1][i] * g + b;
    }
  }
  return y;
}

fn xword(ofs: u32, row: u32, p: u32) -> u32 { return X[ofs + row * RW + (p >> 2u)][p & 3u]; }

fn store_half(ofs: u32, y: ptr<function, Frag>, row0: u32, count: u32, rg: u32, l: u32) {
  for (var i = 0u; i < 4u; i++) {
    let r = row0 + 4u * rg + i;
    if (r < count) {
      for (var j = 0u; j < 3u; j++) {
        let p = l + 16u * j;
        X[ofs + r * RW + (p >> 2u)][p & 3u] = pack2x16float((*y)[3u * i + j]);
      }
    }
  }
}

fn load_half(ofs: u32, row0: u32, count: u32, rg: u32, l: u32) -> Frag {
  var x: Frag;
  for (var i = 0u; i < 4u; i++) {
    let r = row0 + 4u * rg + i;
    for (var j = 0u; j < 3u; j++) {
      var v = vec2f(0.0);
      if (r < count) { v = unpack2x16float(xword(ofs, r, l + 16u * j)); }
      x[3u * i + j] = v;
    }
  }
  return x;
}

fn load_c(ofs: u32, row0: u32, count: u32, rg: u32, l: u32) -> Frag {
  var x: Frag;
  for (var i = 0u; i < 4u; i++) {
    let r = row0 + 4u * rg + i;
    for (var j = 0u; j < 3u; j++) {
      var v = vec2f(0.0);
      if (r < count) { v = C[ofs + r * 48u + l + 16u * j]; }
      x[3u * i + j] = v;
    }
  }
  return x;
}

fn store_c(ofs: u32, y: ptr<function, Frag>, row0: u32, count: u32, rg: u32, l: u32) {
  for (var i = 0u; i < 4u; i++) {
    let r = row0 + 4u * rg + i;
    if (r < count) {
      for (var j = 0u; j < 3u; j++) { C[ofs + r * 48u + l + 16u * j] = (*y)[3u * i + j]; }
    }
  }
}

// x += cdelta_L[cof_L[i]] for the levels L < nl
fn add_deltas(x: ptr<function, Frag>, nl: u32, row0: u32, rg: u32, l: u32) {
  let n = N();
  for (var i = 0u; i < 4u; i++) {
    let r = row0 + 4u * rg + i;
    if (r < n) {
      for (var L = 0u; L < nl; L++) {
        let base = U.cdelta[L] + I[U.io2.y + L * n + r] * 48u + l;
        for (var j = 0u; j < 3u; j++) { (*x)[3u * i + j] += C[base + 16u * j]; }
      }
    }
  }
}

fn put_row8(row: u32, chunk: u32, s0: vec4f, s1: vec4f) {
  // 8 consecutive columns 8 chunk .. 8 chunk + 7 of one row into the transposed TA tile
  let c = 8u * chunk;
  let q = row >> 2u;
  let e = row & 3u;
  TA[(c + 0u) * TS + q][e] = s0.x;
  TA[(c + 1u) * TS + q][e] = s0.y;
  TA[(c + 2u) * TS + q][e] = s0.z;
  TA[(c + 3u) * TS + q][e] = s0.w;
  TA[(c + 4u) * TS + q][e] = s1.x;
  TA[(c + 5u) * TS + q][e] = s1.y;
  TA[(c + 6u) * TS + q][e] = s1.z;
  TA[(c + 7u) * TS + q][e] = s1.w;
}

fn unpack8(v: vec4<u32>) -> array<vec4f, 2> {
  let a = unpack2x16float(v.x);
  let b = unpack2x16float(v.y);
  let c = unpack2x16float(v.z);
  let d = unpack2x16float(v.w);
  return array<vec4f, 2>(vec4f(a, b), vec4f(c, d));
}

// Fine graph: Wendland-weighted mean (self weight 1) of fp16 rows `src` over the ELL neighbours -> TA.
// 4 invocations per row, each 3 x 16 bytes (24 columns) of every neighbour row.
fn gather_fine(src: u32, row0: u32, t: u32) {
  let n = N();
  let row = t >> 2u;
  let q = t & 3u;
  let i = row0 + row;
  var acc: array<vec4f, 6>;
  var inv = 0.0;
  if (i < n) {
    for (var c = 0u; c < 3u; c++) {
      let v = unpack8(X[src + i * RW + q + 4u * c]);
      acc[2u * c] = v[0];
      acc[2u * c + 1u] = v[1];
    }
    var wsum = 1.0;
    let cnt = I[U.io1.y + i];
    for (var k = 0u; k < cnt; k++) {
      let j = I[U.io1.z + k * n + i];
      let wt = F[U.fo.y + k * n + i];
      let b = src + j * RW + q;
      let v0 = X[b];
      let v1 = X[b + 4u];
      let v2 = X[b + 8u];
      let u0 = unpack8(v0);
      let u1 = unpack8(v1);
      let u2 = unpack8(v2);
      acc[0] += wt * u0[0]; acc[1] += wt * u0[1];
      acc[2] += wt * u1[0]; acc[3] += wt * u1[1];
      acc[4] += wt * u2[0]; acc[5] += wt * u2[1];
      wsum += wt;
    }
    inv = 1.0 / max(wsum, 1e-12);
  }
  for (var c = 0u; c < 3u; c++) { put_row8(row, q + 4u * c, acc[2u * c] * inv, acc[2u * c + 1u] * inv); }
}

// Coarse level L: unweighted mean over the 3 x 3 cell neighbourhood (self included) of fp16 rows -> TA.
fn gather_coarse(L: u32, row0: u32, count: u32, t: u32) {
  let row = t >> 2u;
  let q = t & 3u;
  let i = row0 + row;
  var acc: array<vec4f, 6>;
  var inv = 0.0;
  if (i < count) {
    let key = i32(I[U.io3.y + L * N() + i]);
    let nx = i32(U.cnx[L]);
    let src = U.cy[L];
    var wsum = 0.0;
    for (var oy = -1; oy <= 1; oy++) {
      for (var ox = -1; ox <= 1; ox++) {
        let m = atomicLoad(&A[U.cmap[L] + u32(key + oy * nx + ox)]);
        if (m >= 0) {
          let b = src + u32(m) * RW + q;
          for (var c = 0u; c < 3u; c++) {
            let u = unpack8(X[b + 4u * c]);
            acc[2u * c] += u[0];
            acc[2u * c + 1u] += u[1];
          }
          wsum += 1.0;
        }
      }
    }
    inv = select(0.0, 1.0 / max(wsum, 1e-12), wsum > 0.0);
  }
  for (var c = 0u; c < 3u; c++) { put_row8(row, q + 4u * c, acc[2u * c] * inv, acc[2u * c + 1u] * inv); }
}

// MeanGraphBlock b after the neighbour mean of LN1(x) is in TA: x += proj(mean); x += mlp(LN2(x)).
// Uses TA and TH; the caller syncs before reusing them.
fn block_body(x: ptr<function, Frag>, b: u32, t: u32, rg: u32, l: u32) {
  let o0 = U.blk[3u * b];
  let o1 = U.blk[3u * b + 1u];
  let o2 = U.blk[3u * b + 2u];
  add_bias(x, o1.y, l);
  mm_TA(96u, o1.x, 48u, x, rg, l);
  var y = layer_norm(x, o0.z, o0.w, t, l);
  workgroupBarrier();
  put_TA(&y, rg, l);
  workgroupBarrier();
  var out = *x;
  add_bias(&out, o2.y, l);
  for (var c = 0u; c < 4u; c++) {
    var hc = bias_frag(o1.w + 48u * c, l);
    mm_TA(96u, o1.z + 48u * c, 192u, &hc, rg, l);
    for (var e = 0u; e < 12u; e++) { hc[e] = vec2f(gelu(hc[e].x), gelu(hc[e].y)); }
    workgroupBarrier();
    put_TH(&hc, rg, l);
    workgroupBarrier();
    mm_TH(96u, o2.x + 96u * 48u * c, 48u, &out, rg, l);
  }
  *x = out;
}

fn tile_ids(t: u32) -> vec3<u32> {   // (rg, l, unused)
  return vec3<u32>(t >> 4u, t & 15u, 0u);
}

// features -> encoder -> h0 (stored) and y0 = LN1 of the fine block; coarse cluster ids and ranks
@compute @workgroup_size(128)
fn k_encode(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let n = N();
  let rg = t >> 4u;
  let l = t & 15u;
  let rb = U.fo2.y;
  let rms = F[rb + R_RMS];
  let us = vec2f(F[rb + R_US], F[rb + R_US + 1u]);
  for (var tile = wid.x; tile < U.tl.x; tile += nwg.x) {
    let row0 = tile * ROWS;
    if (t < 32u) {
      let i = row0 + t;
      if (i < n) {
        let xi = PS[ps(S_CAND, i)];
        for (var L = 0u; L < U.sz2.y; L++) {
          let id = u32(atomicLoad(&A[U.cmap[L] + coarse_key(L, xi)]));
          I[U.io2.y + L * n + i] = id;
          I[U.io2.z + L * n + i] = u32(atomicAdd(&A[U.ao2.x + L * n + id], 1));
        }
      }
    }
    // features (g / rms, g_prev / rms, dx_prev / update scale), soft-clipped, into TH rows k = 0..5
    if (t < 96u) {
      let row = t / 3u;
      let f = t % 3u;
      let i = row0 + row;
      var val = vec2f(0.0);
      if (i < n) {
        if (f == 0u) { val = soft_clip(PS[ps(S_G, i)] / rms); }
        else if (f == 1u) { val = soft_clip(PS[ps(S_LG, i)] / rms); }
        else { val = soft_clip(PS[ps(S_LU, i)] / us); }
      }
      TH[(2u * f) * TS + (row >> 2u)][row & 3u] = val.x;
      TH[(2u * f + 1u) * TS + (row >> 2u)][row & 3u] = val.y;
    }
    workgroupBarrier();
    var h = bias_frag(U.wo0.y, l);
    mm_TH(6u, U.wo0.x, 48u, &h, rg, l);
    for (var e = 0u; e < 12u; e++) { h[e] = vec2f(silu(h[e].x), silu(h[e].y)); }
    put_TA(&h, rg, l);
    workgroupBarrier();
    var x = bias_frag(U.wo0.w, l);
    mm_TA(96u, U.wo0.z, 48u, &x, rg, l);
    store_half(U.xo.x, &x, row0, n, rg, l);
    let o0 = U.blk[0];
    var y = layer_norm(&x, o0.x, o0.y, t, l);
    store_half(U.xo.y, &y, row0, n, rg, l);
    workgroupBarrier();
  }
}

// fine block: h2 = block(h0)
@compute @workgroup_size(128)
fn k_block_fine(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let n = N();
  let rg = t >> 4u;
  let l = t & 15u;
  for (var tile = wid.x; tile < U.tl.x; tile += nwg.x) {
    let row0 = tile * ROWS;
    var x = load_half(U.xo.x, row0, n, rg, l);
    gather_fine(U.xo.y, row0, t);
    workgroupBarrier();
    block_body(&x, 0u, t, rg, l);
    store_half(U.xo.z, &x, row0, n, rg, l);
    workgroupBarrier();
  }
}

// member lists of the coarse cells (after the scan of the cell sizes)
@compute @workgroup_size(256)
fn k_members(@builtin(global_invocation_id) gid: vec3u) {
  let n = N();
  let i = gid.x;
  if (i >= n) { return; }
  for (var L = 0u; L < U.sz2.y; L++) {
    let c = L * n + I[U.io2.y + L * n + i];
    I[U.io3.x + I[U.io2.w + c] + I[U.io4.x + (c >> 12u)] + I[U.io2.z + L * n + i]] = i;
  }
}

var<workgroup> cp_part: array<vec4f, 384>;   // 16 member groups x 12 chunks x 2
var<workgroup> cp_val: array<f32, 96>;
var<workgroup> cp_dev: array<f32, 96>;
var<workgroup> cp_count: u32;

// coarse level LVL: mean over the cell's members of h2 + deltas of the finer levels (fp32), LN1 -> cy (fp16).
// One workgroup per cell (grid-stride); 16 member groups x 12 invocations (8 columns each).
@compute @workgroup_size(192)
fn k_coarse_pre(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let n = N();
  let L = LVL;
  if (t == 0u) { cp_count = u32(atomicLoad(&A[U.ao.y + L])); }
  let count = workgroupUniformLoad(&cp_count);
  let o0 = U.blk[3u * (1u + L)];
  let mg = t / 12u;
  let ch = t % 12u;
  for (var c = wid.x; c < count; c += nwg.x) {
    let slot = L * n + c;
    let begin = I[U.io2.w + slot] + I[U.io4.x + (slot >> 12u)];
    let size = u32(atomicLoad(&A[U.ao2.x + slot]));
    var a0 = vec4f(0.0);
    var a1 = vec4f(0.0);
    for (var m = mg; m < size; m += 16u) {
      let i = I[U.io3.x + begin + m];
      let u = unpack8(X[U.xo.z + i * RW + ch]);
      a0 += u[0];
      a1 += u[1];
      for (var l2 = 0u; l2 < L; l2++) {
        let b = U.cdelta[l2] + I[U.io2.y + l2 * n + i] * 48u + 4u * ch;
        a0 += vec4f(C[b], C[b + 1u]);
        a1 += vec4f(C[b + 2u], C[b + 3u]);
      }
    }
    cp_part[2u * t] = a0;
    cp_part[2u * t + 1u] = a1;
    workgroupBarrier();
    var val = 0.0;
    if (t < 96u) {
      let k = t >> 3u;
      let e = t & 7u;
      for (var g = 0u; g < 16u; g++) { val += cp_part[2u * (g * 12u + k) + (e >> 2u)][e & 3u]; }
      val = val / f32(size);
      C[U.cmean[L] + c * 48u + (t >> 1u)][t & 1u] = val;
      cp_val[t] = val;
    }
    workgroupBarrier();
    var mean = 0.0;
    for (var k = 0u; k < 96u; k++) { mean += cp_val[k]; }
    mean *= (1.0 / 96.0);
    if (t < 96u) { cp_dev[t] = (val - mean) * (val - mean); }
    workgroupBarrier();
    var var_ = 0.0;
    for (var k = 0u; k < 96u; k++) { var_ += cp_dev[k]; }
    let rstd = inverseSqrt(var_ * (1.0 / 96.0) + 1e-5);
    workgroupBarrier();
    if (t < 96u) {
      let g = W[o0.x + (t >> 1u)][t & 1u];
      let b = W[o0.y + (t >> 1u)][t & 1u];
      cp_val[t] = (val - mean) * rstd * g + b;
    }
    workgroupBarrier();
    if (t < 48u) {
      X[U.cy[L] + c * RW + (t >> 2u)][t & 3u] = pack2x16float(vec2f(cp_val[2u * t], cp_val[2u * t + 1u]));
    }
    workgroupBarrier();
  }
}

var<workgroup> tile_count: u32;

// coarse level LVL: block over the cell graph, then the back projection -> cdelta
@compute @workgroup_size(128)
fn k_coarse_block(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let L = LVL;
  let rg = t >> 4u;
  let l = t & 15u;
  if (t == 0u) { tile_count = u32(atomicLoad(&A[U.ao.y + L])); }
  let count = workgroupUniformLoad(&tile_count);
  let o2 = U.blk[3u * (1u + L) + 2u];
  for (var row0 = wid.x * ROWS; row0 < count; row0 += nwg.x * ROWS) {
    gather_coarse(L, row0, count, t);
    var x = load_c(U.cmean[L], row0, count, rg, l);
    workgroupBarrier();
    block_body(&x, 1u + L, t, rg, l);
    workgroupBarrier();
    put_TA(&x, rg, l);
    workgroupBarrier();
    var d = bias_frag(o2.w, l);
    mm_TA(96u, o2.z, 48u, &d, rg, l);
    store_c(U.cdelta[L], &d, row0, count, rg, l);
    workgroupBarrier();
  }
}

// h4 = h2 + coarse deltas -> LN1 of the post block -> y4
@compute @workgroup_size(128)
fn k_post_pre(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let n = N();
  let rg = t >> 4u;
  let l = t & 15u;
  let o0 = U.blk[12];
  for (var tile = wid.x; tile < U.tl.x; tile += nwg.x) {
    let row0 = tile * ROWS;
    var x = load_half(U.xo.z, row0, n, rg, l);
    add_deltas(&x, U.sz2.y, row0, rg, l);
    var y = layer_norm(&x, o0.x, o0.y, t, l);
    store_half(U.xo.w, &y, row0, n, rg, l);
  }
}

// post block, output norm, direction head, pooled output sum (per-workgroup partials)
@compute @workgroup_size(128)
fn k_post_block(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let n = N();
  let rg = t >> 4u;
  let l = t & 15u;
  var pool = array<vec2f, 3>(vec2f(0.0), vec2f(0.0), vec2f(0.0));
  let d2 = U.wo2.x;
  let d2b = W[U.wo2.y];
  for (var tile = wid.x; tile < U.tl.x; tile += nwg.x) {
    let row0 = tile * ROWS;
    gather_fine(U.xo.w, row0, t);
    var x = load_half(U.xo.z, row0, n, rg, l);
    add_deltas(&x, U.sz2.y, row0, rg, l);
    workgroupBarrier();
    block_body(&x, 4u, t, rg, l);
    var z = layer_norm(&x, U.wo1.x, U.wo1.y, t, l);   // output_norm
    for (var i = 0u; i < 4u; i++) {
      if (row0 + 4u * rg + i < n) {
        for (var j = 0u; j < 3u; j++) { pool[j] += z[3u * i + j]; }
      }
    }
    workgroupBarrier();
    put_TA(&z, rg, l);
    workgroupBarrier();
    // direction head: tanh(W2 SiLU(W1 z + b1) + b2)
    var hd = bias_frag(U.wo1.w, l);
    mm_TA(96u, U.wo1.z, 48u, &hd, rg, l);
    var ox = vec4f(0.0);
    var oy = vec4f(0.0);
    for (var j = 0u; j < 3u; j++) {
      let wx = W[d2 + l + 16u * j];
      let wy = W[d2 + 48u + l + 16u * j];
      for (var i = 0u; i < 4u; i++) {
        let s = vec2f(silu(hd[3u * i + j].x), silu(hd[3u * i + j].y));
        ox[i] += dot(s, wx);
        oy[i] += dot(s, wy);
      }
    }
    ox = rowsum16(ox, t);
    oy = rowsum16(oy, t);
    if (l == 0u) {
      for (var i = 0u; i < 4u; i++) {
        let r = row0 + 4u * rg + i;
        if (r < n) { PS[ps(S_DIR, r)] = vec2f(tanh_s(ox[i] + d2b.x), tanh_s(oy[i] + d2b.y)); }
      }
    }
    workgroupBarrier();
  }
  // pooled partial of this workgroup: reduce the 8 row groups through TH (vec2 slot rg * 48 + p)
  for (var j = 0u; j < 3u; j++) {
    let s = rg * 48u + l + 16u * j;
    let e = 2u * (s & 1u);   // component stores: neighbouring invocations own the two halves of one vec4
    TH[s >> 1u][e] = pool[j].x;
    TH[s >> 1u][e + 1u] = pool[j].y;
  }
  workgroupBarrier();
  if (t < 48u) {
    var s = vec2f(0.0);
    for (var g = 0u; g < 8u; g++) {
      let k = g * 48u + t;
      let v = TH[k >> 1u];
      s += select(v.zw, v.xy, (k & 1u) == 0u);
    }
    F[U.fo2.x + wid.x * 96u + 2u * t] = s.x;
    F[U.fo2.x + wid.x * 96u + 2u * t + 1u] = s.y;
  }
}

var<workgroup> sc_part: array<f32, 192>;
var<workgroup> sc_pool: array<f32, 96>;
var<workgroup> sc_hid: array<f32, 96>;
var<workgroup> sc_out: array<f32, 64>;

// per-episode step-size controller (one workgroup)
@compute @workgroup_size(256)
fn k_scale(@builtin(local_invocation_index) t: u32) {
  if (t < 192u) {
    let c = t % 96u;
    var s = 0.0;
    for (var g = t / 96u; g < U.tl.y; g += 2u) { s += F[U.fo2.x + g * 96u + c]; }
    sc_part[t] = s;
  }
  workgroupBarrier();
  if (t < 96u) { sc_pool[t] = (sc_part[t] + sc_part[t + 96u]) * U.ph4.z; }
  workgroupBarrier();
  if (t < 96u) {
    var s = W[U.wo2.w + (t >> 1u)][t & 1u];
    for (var c = 0u; c < 96u; c++) { s += W[U.wo2.z + c * 48u + (t >> 1u)][t & 1u] * sc_pool[c]; }
    sc_hid[t] = silu(s);
  }
  workgroupBarrier();
  if (t < 64u) {
    let a = t >> 5u;
    let lane = t & 31u;
    var s = 0.0;
    for (var c = lane; c < 96u; c += 32u) { s += W[U.wo3.x + a * 48u + (c >> 1u)][c & 1u] * sc_hid[c]; }
    sc_out[t] = s;
  }
  workgroupBarrier();
  if (t < 2u) {
    var s = W[U.wo3.y][t];
    for (var k = 0u; k < 32u; k++) { s += sc_out[t * 32u + k]; }
    let ctrl = 2.0 * tanh_s(s * 0.5) - 1.0;
    let rb = U.fo2.y;
    let ls = max(F[rb + R_LS + t] + ctrl, -20.0);
    F[rb + R_SC + t] = exp(ls);
    F[rb + R_LS + t] = min(ls, U.ph4.x);
  }
  if (t < U.sz2.y) {
    atomicStore(&A[U.ao.z + t], atomicLoad(&A[U.ao.y + t]));
    atomicStore(&A[U.ao.y + t], 0);
  }
}

// update = scale * direction, smooth truncation, box clamp, history; resets the coarse maps and sizes
@compute @workgroup_size(256)
fn k_apply(@builtin(global_invocation_id) gid: vec3u) {
  let n = N();
  let i = gid.x;
  for (var L = 0u; L < U.sz2.y; L++) {
    if (i < u32(atomicLoad(&A[U.ao.z + L]))) {
      atomicStore(&A[U.cmap[L] + I[U.io3.y + L * n + i]], -1);
      atomicStore(&A[U.ao2.x + L * n + i], 0);
    }
  }
  if (i >= n) { return; }
  let rb = U.fo2.y;
  let d = PS[ps(S_DIR, i)];
  let c = PS[ps(S_CAND, i)];
  let u = vec2f(F[rb + R_SC], F[rb + R_SC + 1u]) * d;
  let len = max(sqrt(u.x * u.x + u.y * u.y), 1e-30);
  let lim = U.ph3.w;
  let f = lim * tanh_s(len / lim) / len;
  var m = c + u * f;
  m = vec2f(clamp(m.x, 0.0, U.ph3.y), max(m.y, 0.0));
  PS[ps(S_LU, i)] = m - c;
  PS[ps(S_LG, i)] = PS[ps(S_G, i)];
  PS[ps(S_CAND, i)] = m;
}

// finish_step: velocities and accepted positions
@compute @workgroup_size(256)
fn k_finish(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let c = PS[ps(S_CAND, i)];
  let x = PS[ps(S_X, i)];
  PS[ps(S_PV, i)] = PS[ps(S_V, i)];
  PS[ps(S_V, i)] = (c - x) * U.ph0.z;
  PS[ps(S_X, i)] = c;
}
