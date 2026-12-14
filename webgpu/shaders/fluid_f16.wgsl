// NeFO-fluid learned time step in WGSL (shader-f16 fast path: Vulkan native + Chrome/Dawn browser).
//
// GNN tiles: 32 rows x 96 columns per workgroup of 32 invocations (1 warp / subgroup):
//   rg = t >> 3 (0..3) owns 8 consecutive rows: 8*rg .. 8*rg + 7
//   cg = t & 7  (0..7) owns 12 columns (3 vec4 groups = 6 vec2 pairs):
//     4*cg + 0..3,  32 + 4*cg + 0..3,  64 + 4*cg + 0..3
// Matmul inputs live in workgroup memory transposed as H8 (8 fp16 rows = 16 bytes -> single LDS.128 broadcast):
//   TA: 96 x 4 H8 (6 KB),  TH: 96 x 4 H8 (6 KB) -> 12 KB total workgroup storage.
// Matmuls run as 8x12 register tiles using packed vec2<f16> fma (HFMA2) with 4x K-unroll and direct coalesced
// vec4<f16> loads from WH (L1-cached); residuals, biases, LayerNorm, GELU, and SiLU stay in fp32.
// Row sums over the 8 column threads use rowsum8 (3 subgroupShuffleXor, or 512 B workgroup fallback).

const WIDTH: u32 = 96u;
const RW: u32 = 24u;      // vec4<f16> per fp16 activation row (96 halves)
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
  xo: vec4<u32>,      // X (vec4<u32> units; multiply by 2 for vec4<f16>): h0, y0, h2, y4
  cy: vec4<u32>,      // X per level
  wo0: vec4<u32>,     // W (vec2 units; >> 1 for WH vec4<f16>): e1, e1b, e2, e2b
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
@group(0) @binding(7) var<storage, read_write> X: array<vec4<f16>>;
@group(0) @binding(8) var<storage, read> WH: array<vec4<f16>>;

override USE_X: u32 = 1u;
override SCAN: u32 = 0u;
override VIS: u32 = 0u;     // 1: neighbours for viscosity (step start, weights only); 2: candidate, no coarse claims
override LVL: u32 = 0u;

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
const S_TX: u32 = 10u;
const S_TV: u32 = 11u;
const S_TPV: u32 = 12u;
const S_TLG: u32 = 13u;
const S_TLU: u32 = 14u;

const R_LS: u32 = 0u;
const R_SC: u32 = 2u;
const R_RMS: u32 = 4u;
const R_US: u32 = 5u;

fn N() -> u32 { return U.sz.x; }
fn ps(seg: u32, i: u32) -> u32 { return seg * U.sz.x + i; }
fn tanh_s(x: f32) -> f32 { return tanh(clamp(x, -15.0, 15.0)); }
fn silu(x: f32) -> f32 { return x / (1.0 + exp(-x)); }
fn soft_clip(v: vec2f) -> vec2f { return 10.0 * vec2f(tanh_s(v.x * 0.1), tanh_s(v.y * 0.1)); }

fn erf_as(x: f32) -> f32 {
  let a = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * a);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
  return select(-y, y, x >= 0.0);
}
fn gelu(x: f32) -> f32 { return 0.5 * x * (1.0 + erf_as(x * 0.70710678118654752)); }
fn gelu2(v: vec2f) -> vec2f { return vec2f(gelu(v.x), gelu(v.y)); }

// ------------------------------------------------------------------------------------------- physics helpers

fn cell_of(p: vec2f) -> u32 {
  let nxi = i32(U.sz.z) - 2;
  let nyi = i32(U.sz.w) - 2;
  let cx = clamp(i32(p.x / U.ph0.x), 0, nxi - 1) + 1;
  let cy = clamp(i32(p.y / U.ph0.x), 0, nyi - 1) + 1;
  return u32(cy) * U.sz.z + u32(cx);
}

fn cell_begin(c: u32) -> u32 { return I[U.io3.z + c] + I[U.io3.w + (c >> 12u)]; }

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

fn wall_fill_grad(d: f32) -> f32 {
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


// ------------------------------------------------------------------------------------------- GNN 8x12 & 2x12 HFMA2 tiles (4x24 split-K FP32 accum)

struct H8 { a: vec2<f16>, b: vec2<f16>, c: vec2<f16>, d: vec2<f16> }

struct FRow { c0: vec2f, c1: vec2f, c2: vec2f, c3: vec2f, c4: vec2f, c5: vec2f }
struct HRow { c0: vec2<f16>, c1: vec2<f16>, c2: vec2<f16>, c3: vec2<f16>, c4: vec2<f16>, c5: vec2<f16> }
struct FFrag { r0: FRow, r1: FRow, r2: FRow, r3: FRow, r4: FRow, r5: FRow, r6: FRow, r7: FRow }
struct HFrag { r0: HRow, r1: HRow, r2: HRow, r3: HRow, r4: HRow, r5: HRow, r6: HRow, r7: HRow }
struct FFrag2 { r0: FRow, r1: FRow }

var<workgroup> TA: array<H8, 384>;          // 96 * 4 H8 = 6144 B (32-row tiles)
var<workgroup> TH: array<H8, 384>;          // 96 * 4 H8 = 6144 B -> 12.2 KB total (also 4x24 split-K scratch for d1)
var<workgroup> TF: array<f32, 192>;         // 6 * 32 f32 = 768 B (encoder features)
var<workgroup> TA2: array<vec2<f16>, 384>;  // 96 * 4 vec2<f16> = 1536 B (8-row coarse tiles)
var<workgroup> TH2: array<vec2<f16>, 384>;  // 96 * 4 vec2<f16> = 1536 B -> 3 KB total

// 3-term tanh approximation to exact erf GELU (max abs error 5.6e-5 on [-10, 10], single hardware MUFU.TANH)
fn gelu_f2(vf: vec2f) -> vec2<f16> {
  let x2 = min(vf * vf, vec2f(25.0));
  let u = clamp(vf * fma(x2, fma(x2, vec2f(-0.0003552425), vec2f(0.0369299465)), vec2f(0.7977358593)), vec2f(-15.0), vec2f(15.0));
  return vec2<f16>(0.5 * vf * (vec2f(1.0) + tanh(u)));
}

fn mm_TA(wofs: u32, wstride: u32, rg: u32, cg: u32) -> HFrag {
  var h00=vec2<f16>(0h);var h01=vec2<f16>(0h);var h02=vec2<f16>(0h);var h03=vec2<f16>(0h);var h04=vec2<f16>(0h);var h05=vec2<f16>(0h);
  var h10=vec2<f16>(0h);var h11=vec2<f16>(0h);var h12=vec2<f16>(0h);var h13=vec2<f16>(0h);var h14=vec2<f16>(0h);var h15=vec2<f16>(0h);
  var h20=vec2<f16>(0h);var h21=vec2<f16>(0h);var h22=vec2<f16>(0h);var h23=vec2<f16>(0h);var h24=vec2<f16>(0h);var h25=vec2<f16>(0h);
  var h30=vec2<f16>(0h);var h31=vec2<f16>(0h);var h32=vec2<f16>(0h);var h33=vec2<f16>(0h);var h34=vec2<f16>(0h);var h35=vec2<f16>(0h);
  var h40=vec2<f16>(0h);var h41=vec2<f16>(0h);var h42=vec2<f16>(0h);var h43=vec2<f16>(0h);var h44=vec2<f16>(0h);var h45=vec2<f16>(0h);
  var h50=vec2<f16>(0h);var h51=vec2<f16>(0h);var h52=vec2<f16>(0h);var h53=vec2<f16>(0h);var h54=vec2<f16>(0h);var h55=vec2<f16>(0h);
  var h60=vec2<f16>(0h);var h61=vec2<f16>(0h);var h62=vec2<f16>(0h);var h63=vec2<f16>(0h);var h64=vec2<f16>(0h);var h65=vec2<f16>(0h);
  var h70=vec2<f16>(0h);var h71=vec2<f16>(0h);var h72=vec2<f16>(0h);var h73=vec2<f16>(0h);var h74=vec2<f16>(0h);var h75=vec2<f16>(0h);
  var wb = wofs + cg; let ws2 = 2u * wstride; let ws3 = 3u * wstride; let ws4 = 4u * wstride;
  let sb = (rg * 8u + cg) * 12u;
  for (var k = 0u; k < 24u; k += 4u) {
    let av0 = TA[(k + 0u) * 4u + rg];
    let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
    let av1 = TA[(k + 1u) * 4u + rg];
    let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
    { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
      h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
      h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
      h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
      h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
      h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
      h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
      h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
      h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
    }
    let av2 = TA[(k + 2u) * 4u + rg];
    let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
    { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
      h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
      h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
      h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
      h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
      h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
      h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
      h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
      h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
    }
    let av3 = TA[(k + 3u) * 4u + rg];
    let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
    { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
      h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
      h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
      h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
      h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
      h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
      h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
      h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
      h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
    }
    { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
      h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
      h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
      h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
      h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
      h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
      h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
      h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
      h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
    }
    wb += ws4;
  }
  TH[sb + 0u] = H8(h00, h10, h20, h30); TH[sb + 1u] = H8(h40, h50, h60, h70);
  TH[sb + 2u] = H8(h01, h11, h21, h31); TH[sb + 3u] = H8(h41, h51, h61, h71);
  TH[sb + 4u] = H8(h02, h12, h22, h32); TH[sb + 5u] = H8(h42, h52, h62, h72);
  TH[sb + 6u] = H8(h03, h13, h23, h33); TH[sb + 7u] = H8(h43, h53, h63, h73);
  TH[sb + 8u] = H8(h04, h14, h24, h34); TH[sb + 9u] = H8(h44, h54, h64, h74);
  TH[sb + 10u] = H8(h05, h15, h25, h35); TH[sb + 11u] = H8(h45, h55, h65, h75);
  h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
  h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
  h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
  h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
  h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
  h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
  h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
  h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
  for (var k = 24u; k < 48u; k += 4u) {
    let av0 = TA[(k + 0u) * 4u + rg];
    let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
    let av1 = TA[(k + 1u) * 4u + rg];
    let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
    { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
      h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
      h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
      h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
      h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
      h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
      h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
      h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
      h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
    }
    let av2 = TA[(k + 2u) * 4u + rg];
    let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
    { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
      h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
      h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
      h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
      h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
      h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
      h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
      h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
      h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
    }
    let av3 = TA[(k + 3u) * 4u + rg];
    let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
    { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
      h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
      h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
      h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
      h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
      h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
      h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
      h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
      h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
    }
    { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
      h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
      h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
      h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
      h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
      h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
      h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
      h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
      h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
    }
    wb += ws4;
  }
  { let p0 = TH[sb + 0u]; let p1 = TH[sb + 1u]; TH[sb + 0u] = H8(vec2<f16>(vec2f(p0.a)+vec2f(h00)), vec2<f16>(vec2f(p0.b)+vec2f(h10)), vec2<f16>(vec2f(p0.c)+vec2f(h20)), vec2<f16>(vec2f(p0.d)+vec2f(h30))); TH[sb + 1u] = H8(vec2<f16>(vec2f(p1.a)+vec2f(h40)), vec2<f16>(vec2f(p1.b)+vec2f(h50)), vec2<f16>(vec2f(p1.c)+vec2f(h60)), vec2<f16>(vec2f(p1.d)+vec2f(h70))); }
  { let p0 = TH[sb + 2u]; let p1 = TH[sb + 3u]; TH[sb + 2u] = H8(vec2<f16>(vec2f(p0.a)+vec2f(h01)), vec2<f16>(vec2f(p0.b)+vec2f(h11)), vec2<f16>(vec2f(p0.c)+vec2f(h21)), vec2<f16>(vec2f(p0.d)+vec2f(h31))); TH[sb + 3u] = H8(vec2<f16>(vec2f(p1.a)+vec2f(h41)), vec2<f16>(vec2f(p1.b)+vec2f(h51)), vec2<f16>(vec2f(p1.c)+vec2f(h61)), vec2<f16>(vec2f(p1.d)+vec2f(h71))); }
  { let p0 = TH[sb + 4u]; let p1 = TH[sb + 5u]; TH[sb + 4u] = H8(vec2<f16>(vec2f(p0.a)+vec2f(h02)), vec2<f16>(vec2f(p0.b)+vec2f(h12)), vec2<f16>(vec2f(p0.c)+vec2f(h22)), vec2<f16>(vec2f(p0.d)+vec2f(h32))); TH[sb + 5u] = H8(vec2<f16>(vec2f(p1.a)+vec2f(h42)), vec2<f16>(vec2f(p1.b)+vec2f(h52)), vec2<f16>(vec2f(p1.c)+vec2f(h62)), vec2<f16>(vec2f(p1.d)+vec2f(h72))); }
  { let p0 = TH[sb + 6u]; let p1 = TH[sb + 7u]; TH[sb + 6u] = H8(vec2<f16>(vec2f(p0.a)+vec2f(h03)), vec2<f16>(vec2f(p0.b)+vec2f(h13)), vec2<f16>(vec2f(p0.c)+vec2f(h23)), vec2<f16>(vec2f(p0.d)+vec2f(h33))); TH[sb + 7u] = H8(vec2<f16>(vec2f(p1.a)+vec2f(h43)), vec2<f16>(vec2f(p1.b)+vec2f(h53)), vec2<f16>(vec2f(p1.c)+vec2f(h63)), vec2<f16>(vec2f(p1.d)+vec2f(h73))); }
  { let p0 = TH[sb + 8u]; let p1 = TH[sb + 9u]; TH[sb + 8u] = H8(vec2<f16>(vec2f(p0.a)+vec2f(h04)), vec2<f16>(vec2f(p0.b)+vec2f(h14)), vec2<f16>(vec2f(p0.c)+vec2f(h24)), vec2<f16>(vec2f(p0.d)+vec2f(h34))); TH[sb + 9u] = H8(vec2<f16>(vec2f(p1.a)+vec2f(h44)), vec2<f16>(vec2f(p1.b)+vec2f(h54)), vec2<f16>(vec2f(p1.c)+vec2f(h64)), vec2<f16>(vec2f(p1.d)+vec2f(h74))); }
  { let p0 = TH[sb + 10u]; let p1 = TH[sb + 11u]; TH[sb + 10u] = H8(vec2<f16>(vec2f(p0.a)+vec2f(h05)), vec2<f16>(vec2f(p0.b)+vec2f(h15)), vec2<f16>(vec2f(p0.c)+vec2f(h25)), vec2<f16>(vec2f(p0.d)+vec2f(h35))); TH[sb + 11u] = H8(vec2<f16>(vec2f(p1.a)+vec2f(h45)), vec2<f16>(vec2f(p1.b)+vec2f(h55)), vec2<f16>(vec2f(p1.c)+vec2f(h65)), vec2<f16>(vec2f(p1.d)+vec2f(h75))); }
  h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
  h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
  h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
  h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
  h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
  h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
  h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
  h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
  for (var k = 48u; k < 72u; k += 4u) {
    let av0 = TA[(k + 0u) * 4u + rg];
    let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
    let av1 = TA[(k + 1u) * 4u + rg];
    let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
    { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
      h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
      h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
      h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
      h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
      h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
      h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
      h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
      h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
    }
    let av2 = TA[(k + 2u) * 4u + rg];
    let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
    { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
      h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
      h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
      h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
      h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
      h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
      h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
      h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
      h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
    }
    let av3 = TA[(k + 3u) * 4u + rg];
    let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
    { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
      h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
      h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
      h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
      h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
      h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
      h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
      h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
      h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
    }
    { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
      h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
      h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
      h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
      h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
      h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
      h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
      h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
      h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
    }
    wb += ws4;
  }
  { let p0 = TH[sb + 0u]; let p1 = TH[sb + 1u]; TH[sb + 0u] = H8(vec2<f16>(vec2f(p0.a)+vec2f(h00)), vec2<f16>(vec2f(p0.b)+vec2f(h10)), vec2<f16>(vec2f(p0.c)+vec2f(h20)), vec2<f16>(vec2f(p0.d)+vec2f(h30))); TH[sb + 1u] = H8(vec2<f16>(vec2f(p1.a)+vec2f(h40)), vec2<f16>(vec2f(p1.b)+vec2f(h50)), vec2<f16>(vec2f(p1.c)+vec2f(h60)), vec2<f16>(vec2f(p1.d)+vec2f(h70))); }
  { let p0 = TH[sb + 2u]; let p1 = TH[sb + 3u]; TH[sb + 2u] = H8(vec2<f16>(vec2f(p0.a)+vec2f(h01)), vec2<f16>(vec2f(p0.b)+vec2f(h11)), vec2<f16>(vec2f(p0.c)+vec2f(h21)), vec2<f16>(vec2f(p0.d)+vec2f(h31))); TH[sb + 3u] = H8(vec2<f16>(vec2f(p1.a)+vec2f(h41)), vec2<f16>(vec2f(p1.b)+vec2f(h51)), vec2<f16>(vec2f(p1.c)+vec2f(h61)), vec2<f16>(vec2f(p1.d)+vec2f(h71))); }
  { let p0 = TH[sb + 4u]; let p1 = TH[sb + 5u]; TH[sb + 4u] = H8(vec2<f16>(vec2f(p0.a)+vec2f(h02)), vec2<f16>(vec2f(p0.b)+vec2f(h12)), vec2<f16>(vec2f(p0.c)+vec2f(h22)), vec2<f16>(vec2f(p0.d)+vec2f(h32))); TH[sb + 5u] = H8(vec2<f16>(vec2f(p1.a)+vec2f(h42)), vec2<f16>(vec2f(p1.b)+vec2f(h52)), vec2<f16>(vec2f(p1.c)+vec2f(h62)), vec2<f16>(vec2f(p1.d)+vec2f(h72))); }
  { let p0 = TH[sb + 6u]; let p1 = TH[sb + 7u]; TH[sb + 6u] = H8(vec2<f16>(vec2f(p0.a)+vec2f(h03)), vec2<f16>(vec2f(p0.b)+vec2f(h13)), vec2<f16>(vec2f(p0.c)+vec2f(h23)), vec2<f16>(vec2f(p0.d)+vec2f(h33))); TH[sb + 7u] = H8(vec2<f16>(vec2f(p1.a)+vec2f(h43)), vec2<f16>(vec2f(p1.b)+vec2f(h53)), vec2<f16>(vec2f(p1.c)+vec2f(h63)), vec2<f16>(vec2f(p1.d)+vec2f(h73))); }
  { let p0 = TH[sb + 8u]; let p1 = TH[sb + 9u]; TH[sb + 8u] = H8(vec2<f16>(vec2f(p0.a)+vec2f(h04)), vec2<f16>(vec2f(p0.b)+vec2f(h14)), vec2<f16>(vec2f(p0.c)+vec2f(h24)), vec2<f16>(vec2f(p0.d)+vec2f(h34))); TH[sb + 9u] = H8(vec2<f16>(vec2f(p1.a)+vec2f(h44)), vec2<f16>(vec2f(p1.b)+vec2f(h54)), vec2<f16>(vec2f(p1.c)+vec2f(h64)), vec2<f16>(vec2f(p1.d)+vec2f(h74))); }
  { let p0 = TH[sb + 10u]; let p1 = TH[sb + 11u]; TH[sb + 10u] = H8(vec2<f16>(vec2f(p0.a)+vec2f(h05)), vec2<f16>(vec2f(p0.b)+vec2f(h15)), vec2<f16>(vec2f(p0.c)+vec2f(h25)), vec2<f16>(vec2f(p0.d)+vec2f(h35))); TH[sb + 11u] = H8(vec2<f16>(vec2f(p1.a)+vec2f(h45)), vec2<f16>(vec2f(p1.b)+vec2f(h55)), vec2<f16>(vec2f(p1.c)+vec2f(h65)), vec2<f16>(vec2f(p1.d)+vec2f(h75))); }
  h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
  h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
  h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
  h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
  h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
  h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
  h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
  h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
  for (var k = 72u; k < 96u; k += 4u) {
    let av0 = TA[(k + 0u) * 4u + rg];
    let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
    let av1 = TA[(k + 1u) * 4u + rg];
    let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
    { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
      h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
      h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
      h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
      h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
      h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
      h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
      h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
      h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
    }
    let av2 = TA[(k + 2u) * 4u + rg];
    let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
    { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
      h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
      h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
      h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
      h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
      h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
      h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
      h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
      h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
    }
    let av3 = TA[(k + 3u) * 4u + rg];
    let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
    { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
      h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
      h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
      h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
      h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
      h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
      h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
      h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
      h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
    }
    { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
      h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
      h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
      h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
      h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
      h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
      h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
      h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
      h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
    }
    wb += ws4;
  }
  let s0_0 = TH[sb + 0u]; let s1_0 = TH[sb + 1u];
  let s0_1 = TH[sb + 2u]; let s1_1 = TH[sb + 3u];
  let s0_2 = TH[sb + 4u]; let s1_2 = TH[sb + 5u];
  let s0_3 = TH[sb + 6u]; let s1_3 = TH[sb + 7u];
  let s0_4 = TH[sb + 8u]; let s1_4 = TH[sb + 9u];
  let s0_5 = TH[sb + 10u]; let s1_5 = TH[sb + 11u];
  return HFrag(
    HRow(vec2<f16>(vec2f(s0_0.a)+vec2f(h00)),vec2<f16>(vec2f(s0_1.a)+vec2f(h01)),vec2<f16>(vec2f(s0_2.a)+vec2f(h02)),vec2<f16>(vec2f(s0_3.a)+vec2f(h03)),vec2<f16>(vec2f(s0_4.a)+vec2f(h04)),vec2<f16>(vec2f(s0_5.a)+vec2f(h05))),
    HRow(vec2<f16>(vec2f(s0_0.b)+vec2f(h10)),vec2<f16>(vec2f(s0_1.b)+vec2f(h11)),vec2<f16>(vec2f(s0_2.b)+vec2f(h12)),vec2<f16>(vec2f(s0_3.b)+vec2f(h13)),vec2<f16>(vec2f(s0_4.b)+vec2f(h14)),vec2<f16>(vec2f(s0_5.b)+vec2f(h15))),
    HRow(vec2<f16>(vec2f(s0_0.c)+vec2f(h20)),vec2<f16>(vec2f(s0_1.c)+vec2f(h21)),vec2<f16>(vec2f(s0_2.c)+vec2f(h22)),vec2<f16>(vec2f(s0_3.c)+vec2f(h23)),vec2<f16>(vec2f(s0_4.c)+vec2f(h24)),vec2<f16>(vec2f(s0_5.c)+vec2f(h25))),
    HRow(vec2<f16>(vec2f(s0_0.d)+vec2f(h30)),vec2<f16>(vec2f(s0_1.d)+vec2f(h31)),vec2<f16>(vec2f(s0_2.d)+vec2f(h32)),vec2<f16>(vec2f(s0_3.d)+vec2f(h33)),vec2<f16>(vec2f(s0_4.d)+vec2f(h34)),vec2<f16>(vec2f(s0_5.d)+vec2f(h35))),
    HRow(vec2<f16>(vec2f(s1_0.a)+vec2f(h40)),vec2<f16>(vec2f(s1_1.a)+vec2f(h41)),vec2<f16>(vec2f(s1_2.a)+vec2f(h42)),vec2<f16>(vec2f(s1_3.a)+vec2f(h43)),vec2<f16>(vec2f(s1_4.a)+vec2f(h44)),vec2<f16>(vec2f(s1_5.a)+vec2f(h45))),
    HRow(vec2<f16>(vec2f(s1_0.b)+vec2f(h50)),vec2<f16>(vec2f(s1_1.b)+vec2f(h51)),vec2<f16>(vec2f(s1_2.b)+vec2f(h52)),vec2<f16>(vec2f(s1_3.b)+vec2f(h53)),vec2<f16>(vec2f(s1_4.b)+vec2f(h54)),vec2<f16>(vec2f(s1_5.b)+vec2f(h55))),
    HRow(vec2<f16>(vec2f(s1_0.c)+vec2f(h60)),vec2<f16>(vec2f(s1_1.c)+vec2f(h61)),vec2<f16>(vec2f(s1_2.c)+vec2f(h62)),vec2<f16>(vec2f(s1_3.c)+vec2f(h63)),vec2<f16>(vec2f(s1_4.c)+vec2f(h64)),vec2<f16>(vec2f(s1_5.c)+vec2f(h65))),
    HRow(vec2<f16>(vec2f(s1_0.d)+vec2f(h70)),vec2<f16>(vec2f(s1_1.d)+vec2f(h71)),vec2<f16>(vec2f(s1_2.d)+vec2f(h72)),vec2<f16>(vec2f(s1_3.d)+vec2f(h73)),vec2<f16>(vec2f(s1_4.d)+vec2f(h74)),vec2<f16>(vec2f(s1_5.d)+vec2f(h75)))
  );
}
// 2x12 HFMA2 matmuls for 8-row coarse block (FFrag2 = only 24 regs -> 4x24 FP32 accum everywhere!)
fn mm2_TA_f32(wofs: u32, wstride: u32, rg: u32, cg: u32) -> FFrag2 {
  var f00=vec2f(0.0);var f01=vec2f(0.0);var f02=vec2f(0.0);var f03=vec2f(0.0);var f04=vec2f(0.0);var f05=vec2f(0.0);
  var f10=vec2f(0.0);var f11=vec2f(0.0);var f12=vec2f(0.0);var f13=vec2f(0.0);var f14=vec2f(0.0);var f15=vec2f(0.0);
  var wb = wofs + cg;
  let ws2 = 2u * wstride;
  let ws3 = 3u * wstride;
  let ws4 = 4u * wstride;
  for (var k0 = 0u; k0 < 96u; k0 += 24u) {
    var h00=vec2<f16>(0h);var h01=vec2<f16>(0h);var h02=vec2<f16>(0h);var h03=vec2<f16>(0h);var h04=vec2<f16>(0h);var h05=vec2<f16>(0h);
    var h10=vec2<f16>(0h);var h11=vec2<f16>(0h);var h12=vec2<f16>(0h);var h13=vec2<f16>(0h);var h14=vec2<f16>(0h);var h15=vec2<f16>(0h);
    let kend = k0 + 24u;
    for (var k = k0; k < kend; k += 4u) {
      let av0 = TA2[(k + 0u) * 4u + rg];
      let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
      let av1 = TA2[(k + 1u) * 4u + rg];
      let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
    { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
      h00=fma(av0.xx,w0,h00);h01=fma(av0.xx,w1,h01);h02=fma(av0.xx,w2,h02);h03=fma(av0.xx,w3,h03);h04=fma(av0.xx,w4,h04);h05=fma(av0.xx,w5,h05);
      h10=fma(av0.yy,w0,h10);h11=fma(av0.yy,w1,h11);h12=fma(av0.yy,w2,h12);h13=fma(av0.yy,w3,h13);h14=fma(av0.yy,w4,h14);h15=fma(av0.yy,w5,h15);
    }
      let av2 = TA2[(k + 2u) * 4u + rg];
      let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
    { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
      h00=fma(av1.xx,w0,h00);h01=fma(av1.xx,w1,h01);h02=fma(av1.xx,w2,h02);h03=fma(av1.xx,w3,h03);h04=fma(av1.xx,w4,h04);h05=fma(av1.xx,w5,h05);
      h10=fma(av1.yy,w0,h10);h11=fma(av1.yy,w1,h11);h12=fma(av1.yy,w2,h12);h13=fma(av1.yy,w3,h13);h14=fma(av1.yy,w4,h14);h15=fma(av1.yy,w5,h15);
    }
      let av3 = TA2[(k + 3u) * 4u + rg];
      let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
    { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
      h00=fma(av2.xx,w0,h00);h01=fma(av2.xx,w1,h01);h02=fma(av2.xx,w2,h02);h03=fma(av2.xx,w3,h03);h04=fma(av2.xx,w4,h04);h05=fma(av2.xx,w5,h05);
      h10=fma(av2.yy,w0,h10);h11=fma(av2.yy,w1,h11);h12=fma(av2.yy,w2,h12);h13=fma(av2.yy,w3,h13);h14=fma(av2.yy,w4,h14);h15=fma(av2.yy,w5,h15);
    }
    { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
      h00=fma(av3.xx,w0,h00);h01=fma(av3.xx,w1,h01);h02=fma(av3.xx,w2,h02);h03=fma(av3.xx,w3,h03);h04=fma(av3.xx,w4,h04);h05=fma(av3.xx,w5,h05);
      h10=fma(av3.yy,w0,h10);h11=fma(av3.yy,w1,h11);h12=fma(av3.yy,w2,h12);h13=fma(av3.yy,w3,h13);h14=fma(av3.yy,w4,h14);h15=fma(av3.yy,w5,h15);
    }
      wb += ws4;
    }
    f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
    f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
  }
  return FFrag2(
    FRow(f00, f01, f02, f03, f04, f05),
    FRow(f10, f11, f12, f13, f14, f15)
  );
}

fn mm2_TH_acc(acc: FFrag2, wofs: u32, wstride: u32, rg: u32, cg: u32) -> FFrag2 {
  var f00=acc.r0.c0;var f01=acc.r0.c1;var f02=acc.r0.c2;var f03=acc.r0.c3;var f04=acc.r0.c4;var f05=acc.r0.c5;
  var f10=acc.r1.c0;var f11=acc.r1.c1;var f12=acc.r1.c2;var f13=acc.r1.c3;var f14=acc.r1.c4;var f15=acc.r1.c5;
  var wb = wofs + cg;
  let ws2 = 2u * wstride;
  let ws3 = 3u * wstride;
  let ws4 = 4u * wstride;
  for (var k0 = 0u; k0 < 96u; k0 += 24u) {
    var h00=vec2<f16>(0h);var h01=vec2<f16>(0h);var h02=vec2<f16>(0h);var h03=vec2<f16>(0h);var h04=vec2<f16>(0h);var h05=vec2<f16>(0h);
    var h10=vec2<f16>(0h);var h11=vec2<f16>(0h);var h12=vec2<f16>(0h);var h13=vec2<f16>(0h);var h14=vec2<f16>(0h);var h15=vec2<f16>(0h);
    let kend = k0 + 24u;
    for (var k = k0; k < kend; k += 4u) {
      let av0 = TH2[(k + 0u) * 4u + rg];
      let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
      let av1 = TH2[(k + 1u) * 4u + rg];
      let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
    { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
      h00=fma(av0.xx,w0,h00);h01=fma(av0.xx,w1,h01);h02=fma(av0.xx,w2,h02);h03=fma(av0.xx,w3,h03);h04=fma(av0.xx,w4,h04);h05=fma(av0.xx,w5,h05);
      h10=fma(av0.yy,w0,h10);h11=fma(av0.yy,w1,h11);h12=fma(av0.yy,w2,h12);h13=fma(av0.yy,w3,h13);h14=fma(av0.yy,w4,h14);h15=fma(av0.yy,w5,h15);
    }
      let av2 = TH2[(k + 2u) * 4u + rg];
      let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
    { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
      h00=fma(av1.xx,w0,h00);h01=fma(av1.xx,w1,h01);h02=fma(av1.xx,w2,h02);h03=fma(av1.xx,w3,h03);h04=fma(av1.xx,w4,h04);h05=fma(av1.xx,w5,h05);
      h10=fma(av1.yy,w0,h10);h11=fma(av1.yy,w1,h11);h12=fma(av1.yy,w2,h12);h13=fma(av1.yy,w3,h13);h14=fma(av1.yy,w4,h14);h15=fma(av1.yy,w5,h15);
    }
      let av3 = TH2[(k + 3u) * 4u + rg];
      let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
    { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
      h00=fma(av2.xx,w0,h00);h01=fma(av2.xx,w1,h01);h02=fma(av2.xx,w2,h02);h03=fma(av2.xx,w3,h03);h04=fma(av2.xx,w4,h04);h05=fma(av2.xx,w5,h05);
      h10=fma(av2.yy,w0,h10);h11=fma(av2.yy,w1,h11);h12=fma(av2.yy,w2,h12);h13=fma(av2.yy,w3,h13);h14=fma(av2.yy,w4,h14);h15=fma(av2.yy,w5,h15);
    }
    { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
      h00=fma(av3.xx,w0,h00);h01=fma(av3.xx,w1,h01);h02=fma(av3.xx,w2,h02);h03=fma(av3.xx,w3,h03);h04=fma(av3.xx,w4,h04);h05=fma(av3.xx,w5,h05);
      h10=fma(av3.yy,w0,h10);h11=fma(av3.yy,w1,h11);h12=fma(av3.yy,w2,h12);h13=fma(av3.yy,w3,h13);h14=fma(av3.yy,w4,h14);h15=fma(av3.yy,w5,h15);
    }
      wb += ws4;
    }
    f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
    f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
  }
  return FFrag2(
    FRow(f00, f01, f02, f03, f04, f05),
    FRow(f10, f11, f12, f13, f14, f15)
  );
}

fn load_w_row(ofs: u32, cg: u32) -> FRow {
  let p = ofs + 2u * cg;
  return FRow(W[p], W[p + 1u], W[p + 16u], W[p + 17u], W[p + 32u], W[p + 33u]);
}

fn frow_add(a: FRow, b: FRow) -> FRow {
  return FRow(a.c0 + b.c0, a.c1 + b.c1, a.c2 + b.c2, a.c3 + b.c3, a.c4 + b.c4, a.c5 + b.c5);
}

fn ffrag_add_bias(x: FFrag, ofs: u32, cg: u32) -> FFrag {
  let b = load_w_row(ofs, cg);
  return FFrag(
    frow_add(x.r0, b), frow_add(x.r1, b), frow_add(x.r2, b), frow_add(x.r3, b),
    frow_add(x.r4, b), frow_add(x.r5, b), frow_add(x.r6, b), frow_add(x.r7, b)
  );
}

fn frow_add_x_b(v: FRow, ofs: u32, r: u32, count: u32, cg: u32, b: FRow) -> FRow {
  var v0 = vec4f(0.0); var v1 = vec4f(0.0); var v2 = vec4f(0.0);
  if (r < count) {
    let p = ofs + r * RW + cg;
    v0 = vec4f(X[p]); v1 = vec4f(X[p + 8u]); v2 = vec4f(X[p + 16u]);
  }
  return FRow(
    v0.xy + b.c0 + v.c0, v0.zw + b.c1 + v.c1,
    v1.xy + b.c2 + v.c2, v1.zw + b.c3 + v.c3,
    v2.xy + b.c4 + v.c4, v2.zw + b.c5 + v.c5
  );
}

fn frow_add_c_b(v: FRow, ofs: u32, r: u32, count: u32, cg: u32, b: FRow) -> FRow {
  var c0 = vec2f(0.0); var c1 = vec2f(0.0); var c2 = vec2f(0.0);
  var c3 = vec2f(0.0); var c4 = vec2f(0.0); var c5 = vec2f(0.0);
  if (r < count) {
    let p = ofs + r * 48u + 2u * cg;
    c0 = C[p]; c1 = C[p + 1u]; c2 = C[p + 16u]; c3 = C[p + 17u]; c4 = C[p + 32u]; c5 = C[p + 33u];
  }
  return FRow(
    c0 + b.c0 + v.c0, c1 + b.c1 + v.c1,
    c2 + b.c2 + v.c2, c3 + b.c3 + v.c3,
    c4 + b.c4 + v.c4, c5 + b.c5 + v.c5
  );
}

fn ffrag_add_x_bias(v: FFrag, xofs: u32, bofs: u32, row0: u32, count: u32, rg: u32, cg: u32) -> FFrag {
  let b = load_w_row(bofs, cg);
  let r = row0 + 8u * rg;
  return FFrag(
    frow_add_x_b(v.r0, xofs, r + 0u, count, cg, b), frow_add_x_b(v.r1, xofs, r + 1u, count, cg, b),
    frow_add_x_b(v.r2, xofs, r + 2u, count, cg, b), frow_add_x_b(v.r3, xofs, r + 3u, count, cg, b),
    frow_add_x_b(v.r4, xofs, r + 4u, count, cg, b), frow_add_x_b(v.r5, xofs, r + 5u, count, cg, b),
    frow_add_x_b(v.r6, xofs, r + 6u, count, cg, b), frow_add_x_b(v.r7, xofs, r + 7u, count, cg, b)
  );
}

fn ffrag_add_c_bias(v: FFrag, cofs: u32, bofs: u32, row0: u32, count: u32, rg: u32, cg: u32) -> FFrag {
  let b = load_w_row(bofs, cg);
  let r = row0 + 8u * rg;
  return FFrag(
    frow_add_c_b(v.r0, cofs, r + 0u, count, cg, b), frow_add_c_b(v.r1, cofs, r + 1u, count, cg, b),
    frow_add_c_b(v.r2, cofs, r + 2u, count, cg, b), frow_add_c_b(v.r3, cofs, r + 3u, count, cg, b),
    frow_add_c_b(v.r4, cofs, r + 4u, count, cg, b), frow_add_c_b(v.r5, cofs, r + 5u, count, cg, b),
    frow_add_c_b(v.r6, cofs, r + 6u, count, cg, b), frow_add_c_b(v.r7, cofs, r + 7u, count, cg, b)
  );
}

fn frow_sum(r: FRow) -> f32 {
  let s = r.c0 + r.c1 + r.c2 + r.c3 + r.c4 + r.c5;
  return s.x + s.y;
}

fn frow_sqdev(r: FRow, m: f32) -> f32 {
  let mv = vec2f(m);
  let d0 = r.c0 - mv; let d1 = r.c1 - mv; let d2 = r.c2 - mv;
  let d3 = r.c3 - mv; let d4 = r.c4 - mv; let d5 = r.c5 - mv;
  return dot(d0, d0) + dot(d1, d1) + dot(d2, d2) + dot(d3, d3) + dot(d4, d4) + dot(d5, d5);
}

fn frow_norm(r: FRow, m: f32, rs: f32, g: FRow, b: FRow) -> FRow {
  let mv = vec2f(m);
  return FRow(
    (r.c0 - mv) * rs * g.c0 + b.c0, (r.c1 - mv) * rs * g.c1 + b.c1,
    (r.c2 - mv) * rs * g.c2 + b.c2, (r.c3 - mv) * rs * g.c3 + b.c3,
    (r.c4 - mv) * rs * g.c4 + b.c4, (r.c5 - mv) * rs * g.c5 + b.c5
  );
}

fn layer_norm_f(x: FFrag, gofs: u32, bofs: u32, t: u32, cg: u32) -> FFrag {
  let s0 = vec4f(frow_sum(x.r0), frow_sum(x.r1), frow_sum(x.r2), frow_sum(x.r3));
  let s1 = vec4f(frow_sum(x.r4), frow_sum(x.r5), frow_sum(x.r6), frow_sum(x.r7));
  let m0 = rowsum8(s0, t) * (1.0 / 96.0);
  let m1 = rowsum8(s1, t) * (1.0 / 96.0);
  let q0 = vec4f(frow_sqdev(x.r0, m0.x), frow_sqdev(x.r1, m0.y), frow_sqdev(x.r2, m0.z), frow_sqdev(x.r3, m0.w));
  let q1 = vec4f(frow_sqdev(x.r4, m1.x), frow_sqdev(x.r5, m1.y), frow_sqdev(x.r6, m1.z), frow_sqdev(x.r7, m1.w));
  let rs0 = inverseSqrt(rowsum8(q0, t) * (1.0 / 96.0) + vec4f(1e-5));
  let rs1 = inverseSqrt(rowsum8(q1, t) * (1.0 / 96.0) + vec4f(1e-5));
  let g = load_w_row(gofs, cg);
  let b = load_w_row(bofs, cg);
  return FFrag(
    frow_norm(x.r0, m0.x, rs0.x, g, b), frow_norm(x.r1, m0.y, rs0.y, g, b),
    frow_norm(x.r2, m0.z, rs0.z, g, b), frow_norm(x.r3, m0.w, rs0.w, g, b),
    frow_norm(x.r4, m1.x, rs1.x, g, b), frow_norm(x.r5, m1.y, rs1.y, g, b),
    frow_norm(x.r6, m1.z, rs1.z, g, b), frow_norm(x.r7, m1.w, rs1.w, g, b)
  );
}

fn put_TA_f(y: FFrag, rg: u32, cg: u32) {
  let c0 = 4u * cg; let c1 = 32u + c0; let c2 = 64u + c0;
  TA[(c0+0u)*4u+rg] = H8(vec2<f16>(f16(y.r0.c0.x),f16(y.r1.c0.x)),vec2<f16>(f16(y.r2.c0.x),f16(y.r3.c0.x)),vec2<f16>(f16(y.r4.c0.x),f16(y.r5.c0.x)),vec2<f16>(f16(y.r6.c0.x),f16(y.r7.c0.x)));
  TA[(c0+1u)*4u+rg] = H8(vec2<f16>(f16(y.r0.c0.y),f16(y.r1.c0.y)),vec2<f16>(f16(y.r2.c0.y),f16(y.r3.c0.y)),vec2<f16>(f16(y.r4.c0.y),f16(y.r5.c0.y)),vec2<f16>(f16(y.r6.c0.y),f16(y.r7.c0.y)));
  TA[(c0+2u)*4u+rg] = H8(vec2<f16>(f16(y.r0.c1.x),f16(y.r1.c1.x)),vec2<f16>(f16(y.r2.c1.x),f16(y.r3.c1.x)),vec2<f16>(f16(y.r4.c1.x),f16(y.r5.c1.x)),vec2<f16>(f16(y.r6.c1.x),f16(y.r7.c1.x)));
  TA[(c0+3u)*4u+rg] = H8(vec2<f16>(f16(y.r0.c1.y),f16(y.r1.c1.y)),vec2<f16>(f16(y.r2.c1.y),f16(y.r3.c1.y)),vec2<f16>(f16(y.r4.c1.y),f16(y.r5.c1.y)),vec2<f16>(f16(y.r6.c1.y),f16(y.r7.c1.y)));
  TA[(c1+0u)*4u+rg] = H8(vec2<f16>(f16(y.r0.c2.x),f16(y.r1.c2.x)),vec2<f16>(f16(y.r2.c2.x),f16(y.r3.c2.x)),vec2<f16>(f16(y.r4.c2.x),f16(y.r5.c2.x)),vec2<f16>(f16(y.r6.c2.x),f16(y.r7.c2.x)));
  TA[(c1+1u)*4u+rg] = H8(vec2<f16>(f16(y.r0.c2.y),f16(y.r1.c2.y)),vec2<f16>(f16(y.r2.c2.y),f16(y.r3.c2.y)),vec2<f16>(f16(y.r4.c2.y),f16(y.r5.c2.y)),vec2<f16>(f16(y.r6.c2.y),f16(y.r7.c2.y)));
  TA[(c1+2u)*4u+rg] = H8(vec2<f16>(f16(y.r0.c3.x),f16(y.r1.c3.x)),vec2<f16>(f16(y.r2.c3.x),f16(y.r3.c3.x)),vec2<f16>(f16(y.r4.c3.x),f16(y.r5.c3.x)),vec2<f16>(f16(y.r6.c3.x),f16(y.r7.c3.x)));
  TA[(c1+3u)*4u+rg] = H8(vec2<f16>(f16(y.r0.c3.y),f16(y.r1.c3.y)),vec2<f16>(f16(y.r2.c3.y),f16(y.r3.c3.y)),vec2<f16>(f16(y.r4.c3.y),f16(y.r5.c3.y)),vec2<f16>(f16(y.r6.c3.y),f16(y.r7.c3.y)));
  TA[(c2+0u)*4u+rg] = H8(vec2<f16>(f16(y.r0.c4.x),f16(y.r1.c4.x)),vec2<f16>(f16(y.r2.c4.x),f16(y.r3.c4.x)),vec2<f16>(f16(y.r4.c4.x),f16(y.r5.c4.x)),vec2<f16>(f16(y.r6.c4.x),f16(y.r7.c4.x)));
  TA[(c2+1u)*4u+rg] = H8(vec2<f16>(f16(y.r0.c4.y),f16(y.r1.c4.y)),vec2<f16>(f16(y.r2.c4.y),f16(y.r3.c4.y)),vec2<f16>(f16(y.r4.c4.y),f16(y.r5.c4.y)),vec2<f16>(f16(y.r6.c4.y),f16(y.r7.c4.y)));
  TA[(c2+2u)*4u+rg] = H8(vec2<f16>(f16(y.r0.c5.x),f16(y.r1.c5.x)),vec2<f16>(f16(y.r2.c5.x),f16(y.r3.c5.x)),vec2<f16>(f16(y.r4.c5.x),f16(y.r5.c5.x)),vec2<f16>(f16(y.r6.c5.x),f16(y.r7.c5.x)));
  TA[(c2+3u)*4u+rg] = H8(vec2<f16>(f16(y.r0.c5.y),f16(y.r1.c5.y)),vec2<f16>(f16(y.r2.c5.y),f16(y.r3.c5.y)),vec2<f16>(f16(y.r4.c5.y),f16(y.r5.c5.y)),vec2<f16>(f16(y.r6.c5.y),f16(y.r7.c5.y)));
}

// Column-pair-by-column-pair FP32 bias + 3-term tanh-GELU into TH (keeps max live temps to 8 vec2<f16>)
fn put_TH_gelu(h: HFrag, bofs: u32, rg: u32, cg: u32) {
  let b = load_w_row(bofs, cg);
  let c0 = 4u * cg; let c1 = 32u + c0; let c2 = 64u + c0;
  { let y0=gelu_f2(vec2f(h.r0.c0)+b.c0);let y1=gelu_f2(vec2f(h.r1.c0)+b.c0);let y2=gelu_f2(vec2f(h.r2.c0)+b.c0);let y3=gelu_f2(vec2f(h.r3.c0)+b.c0);
     let y4=gelu_f2(vec2f(h.r4.c0)+b.c0);let y5=gelu_f2(vec2f(h.r5.c0)+b.c0);let y6=gelu_f2(vec2f(h.r6.c0)+b.c0);let y7=gelu_f2(vec2f(h.r7.c0)+b.c0);
     TH[(c0+0u)*4u+rg]=H8(vec2<f16>(y0.x,y1.x),vec2<f16>(y2.x,y3.x),vec2<f16>(y4.x,y5.x),vec2<f16>(y6.x,y7.x));
     TH[(c0+1u)*4u+rg]=H8(vec2<f16>(y0.y,y1.y),vec2<f16>(y2.y,y3.y),vec2<f16>(y4.y,y5.y),vec2<f16>(y6.y,y7.y)); }
  { let y0=gelu_f2(vec2f(h.r0.c1)+b.c1);let y1=gelu_f2(vec2f(h.r1.c1)+b.c1);let y2=gelu_f2(vec2f(h.r2.c1)+b.c1);let y3=gelu_f2(vec2f(h.r3.c1)+b.c1);
     let y4=gelu_f2(vec2f(h.r4.c1)+b.c1);let y5=gelu_f2(vec2f(h.r5.c1)+b.c1);let y6=gelu_f2(vec2f(h.r6.c1)+b.c1);let y7=gelu_f2(vec2f(h.r7.c1)+b.c1);
     TH[(c0+2u)*4u+rg]=H8(vec2<f16>(y0.x,y1.x),vec2<f16>(y2.x,y3.x),vec2<f16>(y4.x,y5.x),vec2<f16>(y6.x,y7.x));
     TH[(c0+3u)*4u+rg]=H8(vec2<f16>(y0.y,y1.y),vec2<f16>(y2.y,y3.y),vec2<f16>(y4.y,y5.y),vec2<f16>(y6.y,y7.y)); }
  { let y0=gelu_f2(vec2f(h.r0.c2)+b.c2);let y1=gelu_f2(vec2f(h.r1.c2)+b.c2);let y2=gelu_f2(vec2f(h.r2.c2)+b.c2);let y3=gelu_f2(vec2f(h.r3.c2)+b.c2);
     let y4=gelu_f2(vec2f(h.r4.c2)+b.c2);let y5=gelu_f2(vec2f(h.r5.c2)+b.c2);let y6=gelu_f2(vec2f(h.r6.c2)+b.c2);let y7=gelu_f2(vec2f(h.r7.c2)+b.c2);
     TH[(c1+0u)*4u+rg]=H8(vec2<f16>(y0.x,y1.x),vec2<f16>(y2.x,y3.x),vec2<f16>(y4.x,y5.x),vec2<f16>(y6.x,y7.x));
     TH[(c1+1u)*4u+rg]=H8(vec2<f16>(y0.y,y1.y),vec2<f16>(y2.y,y3.y),vec2<f16>(y4.y,y5.y),vec2<f16>(y6.y,y7.y)); }
  { let y0=gelu_f2(vec2f(h.r0.c3)+b.c3);let y1=gelu_f2(vec2f(h.r1.c3)+b.c3);let y2=gelu_f2(vec2f(h.r2.c3)+b.c3);let y3=gelu_f2(vec2f(h.r3.c3)+b.c3);
     let y4=gelu_f2(vec2f(h.r4.c3)+b.c3);let y5=gelu_f2(vec2f(h.r5.c3)+b.c3);let y6=gelu_f2(vec2f(h.r6.c3)+b.c3);let y7=gelu_f2(vec2f(h.r7.c3)+b.c3);
     TH[(c1+2u)*4u+rg]=H8(vec2<f16>(y0.x,y1.x),vec2<f16>(y2.x,y3.x),vec2<f16>(y4.x,y5.x),vec2<f16>(y6.x,y7.x));
     TH[(c1+3u)*4u+rg]=H8(vec2<f16>(y0.y,y1.y),vec2<f16>(y2.y,y3.y),vec2<f16>(y4.y,y5.y),vec2<f16>(y6.y,y7.y)); }
  { let y0=gelu_f2(vec2f(h.r0.c4)+b.c4);let y1=gelu_f2(vec2f(h.r1.c4)+b.c4);let y2=gelu_f2(vec2f(h.r2.c4)+b.c4);let y3=gelu_f2(vec2f(h.r3.c4)+b.c4);
     let y4=gelu_f2(vec2f(h.r4.c4)+b.c4);let y5=gelu_f2(vec2f(h.r5.c4)+b.c4);let y6=gelu_f2(vec2f(h.r6.c4)+b.c4);let y7=gelu_f2(vec2f(h.r7.c4)+b.c4);
     TH[(c2+0u)*4u+rg]=H8(vec2<f16>(y0.x,y1.x),vec2<f16>(y2.x,y3.x),vec2<f16>(y4.x,y5.x),vec2<f16>(y6.x,y7.x));
     TH[(c2+1u)*4u+rg]=H8(vec2<f16>(y0.y,y1.y),vec2<f16>(y2.y,y3.y),vec2<f16>(y4.y,y5.y),vec2<f16>(y6.y,y7.y)); }
  { let y0=gelu_f2(vec2f(h.r0.c5)+b.c5);let y1=gelu_f2(vec2f(h.r1.c5)+b.c5);let y2=gelu_f2(vec2f(h.r2.c5)+b.c5);let y3=gelu_f2(vec2f(h.r3.c5)+b.c5);
     let y4=gelu_f2(vec2f(h.r4.c5)+b.c5);let y5=gelu_f2(vec2f(h.r5.c5)+b.c5);let y6=gelu_f2(vec2f(h.r6.c5)+b.c5);let y7=gelu_f2(vec2f(h.r7.c5)+b.c5);
     TH[(c2+2u)*4u+rg]=H8(vec2<f16>(y0.x,y1.x),vec2<f16>(y2.x,y3.x),vec2<f16>(y4.x,y5.x),vec2<f16>(y6.x,y7.x));
     TH[(c2+3u)*4u+rg]=H8(vec2<f16>(y0.y,y1.y),vec2<f16>(y2.y,y3.y),vec2<f16>(y4.y,y5.y),vec2<f16>(y6.y,y7.y)); }
}

fn put_TA2_f(r0: FRow, r1: FRow, rg: u32, cg: u32) {
  let c0 = 4u * cg; let c1 = 32u + c0; let c2 = 64u + c0;
  TA2[(c0+0u)*4u+rg]=vec2<f16>(f16(r0.c0.x),f16(r1.c0.x)); TA2[(c0+1u)*4u+rg]=vec2<f16>(f16(r0.c0.y),f16(r1.c0.y));
  TA2[(c0+2u)*4u+rg]=vec2<f16>(f16(r0.c1.x),f16(r1.c1.x)); TA2[(c0+3u)*4u+rg]=vec2<f16>(f16(r0.c1.y),f16(r1.c1.y));
  TA2[(c1+0u)*4u+rg]=vec2<f16>(f16(r0.c2.x),f16(r1.c2.x)); TA2[(c1+1u)*4u+rg]=vec2<f16>(f16(r0.c2.y),f16(r1.c2.y));
  TA2[(c1+2u)*4u+rg]=vec2<f16>(f16(r0.c3.x),f16(r1.c3.x)); TA2[(c1+3u)*4u+rg]=vec2<f16>(f16(r0.c3.y),f16(r1.c3.y));
  TA2[(c2+0u)*4u+rg]=vec2<f16>(f16(r0.c4.x),f16(r1.c4.x)); TA2[(c2+1u)*4u+rg]=vec2<f16>(f16(r0.c4.y),f16(r1.c4.y));
  TA2[(c2+2u)*4u+rg]=vec2<f16>(f16(r0.c5.x),f16(r1.c5.x)); TA2[(c2+3u)*4u+rg]=vec2<f16>(f16(r0.c5.y),f16(r1.c5.y));
}

fn put_TH2_gelu_f(h: FFrag2, bofs: u32, rg: u32, cg: u32) {
  let b = load_w_row(bofs, cg); let c0 = 4u * cg; let c1 = 32u + c0; let c2 = 64u + c0;
  let y00=gelu_f2(h.r0.c0+b.c0); let y10=gelu_f2(h.r1.c0+b.c0);
  TH2[(c0+0u)*4u+rg]=vec2<f16>(y00.x,y10.x); TH2[(c0+1u)*4u+rg]=vec2<f16>(y00.y,y10.y);
  let y01=gelu_f2(h.r0.c1+b.c1); let y11=gelu_f2(h.r1.c1+b.c1);
  TH2[(c0+2u)*4u+rg]=vec2<f16>(y01.x,y11.x); TH2[(c0+3u)*4u+rg]=vec2<f16>(y01.y,y11.y);
  let y02=gelu_f2(h.r0.c2+b.c2); let y12=gelu_f2(h.r1.c2+b.c2);
  TH2[(c1+0u)*4u+rg]=vec2<f16>(y02.x,y12.x); TH2[(c1+1u)*4u+rg]=vec2<f16>(y02.y,y12.y);
  let y03=gelu_f2(h.r0.c3+b.c3); let y13=gelu_f2(h.r1.c3+b.c3);
  TH2[(c1+2u)*4u+rg]=vec2<f16>(y03.x,y13.x); TH2[(c1+3u)*4u+rg]=vec2<f16>(y03.y,y13.y);
  let y04=gelu_f2(h.r0.c4+b.c4); let y14=gelu_f2(h.r1.c4+b.c4);
  TH2[(c2+0u)*4u+rg]=vec2<f16>(y04.x,y14.x); TH2[(c2+1u)*4u+rg]=vec2<f16>(y04.y,y14.y);
  let y05=gelu_f2(h.r0.c5+b.c5); let y15=gelu_f2(h.r1.c5+b.c5);
  TH2[(c2+2u)*4u+rg]=vec2<f16>(y05.x,y15.x); TH2[(c2+3u)*4u+rg]=vec2<f16>(y05.y,y15.y);
}

// Coalesced vec4<f16> row loads/stores on X (ofs in vec4<f16> units = xo * 2)
fn load_half_row(ofs: u32, r: u32, count: u32, cg: u32) -> FRow {
  if (r >= count) { return FRow(vec2f(0.0), vec2f(0.0), vec2f(0.0), vec2f(0.0), vec2f(0.0), vec2f(0.0)); }
  let b = ofs + r * RW + cg;
  let v0 = vec4f(X[b]); let v1 = vec4f(X[b + 8u]); let v2 = vec4f(X[b + 16u]);
  return FRow(v0.xy, v0.zw, v1.xy, v1.zw, v2.xy, v2.zw);
}

fn store_half_row(ofs: u32, r: u32, count: u32, cg: u32, v: FRow) {
  if (r < count) {
    let b = ofs + r * RW + cg;
    X[b] = vec4<f16>(vec2<f16>(v.c0), vec2<f16>(v.c1));
    X[b + 8u] = vec4<f16>(vec2<f16>(v.c2), vec2<f16>(v.c3));
    X[b + 16u] = vec4<f16>(vec2<f16>(v.c4), vec2<f16>(v.c5));
  }
}

fn store_f(ofs: u32, y: FFrag, row0: u32, count: u32, rg: u32, cg: u32) {
  let r = row0 + 8u * rg;
  store_half_row(ofs, r + 0u, count, cg, y.r0); store_half_row(ofs, r + 1u, count, cg, y.r1);
  store_half_row(ofs, r + 2u, count, cg, y.r2); store_half_row(ofs, r + 3u, count, cg, y.r3);
  store_half_row(ofs, r + 4u, count, cg, y.r4); store_half_row(ofs, r + 5u, count, cg, y.r5);
  store_half_row(ofs, r + 6u, count, cg, y.r6); store_half_row(ofs, r + 7u, count, cg, y.r7);
}

fn load_c_row(ofs: u32, r: u32, count: u32, cg: u32) -> FRow {
  if (r >= count) { return FRow(vec2f(0.0), vec2f(0.0), vec2f(0.0), vec2f(0.0), vec2f(0.0), vec2f(0.0)); }
  let b = ofs + r * 48u + 2u * cg;
  return FRow(C[b], C[b + 1u], C[b + 16u], C[b + 17u], C[b + 32u], C[b + 33u]);
}

fn store_c_row(ofs: u32, r: u32, count: u32, cg: u32, v: FRow) {
  if (r < count) {
    let b = ofs + r * 48u + 2u * cg;
    C[b] = v.c0; C[b + 1u] = v.c1;
    C[b + 16u] = v.c2; C[b + 17u] = v.c3;
    C[b + 32u] = v.c4; C[b + 33u] = v.c5;
  }
}

fn store_c_f(ofs: u32, y: FFrag, row0: u32, count: u32, rg: u32, cg: u32) {
  let r = row0 + 8u * rg;
  store_c_row(ofs, r + 0u, count, cg, y.r0); store_c_row(ofs, r + 1u, count, cg, y.r1);
  store_c_row(ofs, r + 2u, count, cg, y.r2); store_c_row(ofs, r + 3u, count, cg, y.r3);
  store_c_row(ofs, r + 4u, count, cg, y.r4); store_c_row(ofs, r + 5u, count, cg, y.r5);
  store_c_row(ofs, r + 6u, count, cg, y.r6); store_c_row(ofs, r + 7u, count, cg, y.r7);
}

fn add_deltas_row(v: FRow, nl: u32, r: u32, cg: u32) -> FRow {
  let n = N();
  var o = v;
  if (r < n) {
    for (var L = 0u; L < nl; L++) {
      let b = U.cdelta[L] + I[U.io2.y + L * n + r] * 48u + 2u * cg;
      o.c0 += C[b]; o.c1 += C[b + 1u];
      o.c2 += C[b + 16u]; o.c3 += C[b + 17u];
      o.c4 += C[b + 32u]; o.c5 += C[b + 33u];
    }
  }
  return o;
}

// Fine graph gather in fp32 (4x unrolled, coalesced 64B cachelines, rounded to f16 on output)
fn gather_fine_row_h(src: u32, i: u32, cg: u32) -> HRow {
  let n = N();
  if (i >= n) { return HRow(vec2<f16>(0h),vec2<f16>(0h),vec2<f16>(0h),vec2<f16>(0h),vec2<f16>(0h),vec2<f16>(0h)); }
  let b0 = src + i * RW + cg;
  var a0 = vec4f(X[b0]); var a1 = vec4f(X[b0 + 8u]); var a2 = vec4f(X[b0 + 16u]);
  var wsum = 1.0;
  let cnt = I[U.io1.y + i];
  let nbi = U.io1.z + i;
  let nbw = U.fo.y + i;
  var k = 0u;
  for (; k + 4u <= cnt; k += 4u) {
    let j0 = I[nbi + k * n]; let w0 = F[nbw + k * n];
    let j1 = I[nbi + (k + 1u) * n]; let w1 = F[nbw + (k + 1u) * n];
    let j2 = I[nbi + (k + 2u) * n]; let w2 = F[nbw + (k + 2u) * n];
    let j3 = I[nbi + (k + 3u) * n]; let w3 = F[nbw + (k + 3u) * n];
    let s0 = src + j0 * RW + cg; let s1 = src + j1 * RW + cg;
    let s2 = src + j2 * RW + cg; let s3 = src + j3 * RW + cg;
    a0 = fma(vec4f(w0), vec4f(X[s0]), a0); a1 = fma(vec4f(w0), vec4f(X[s0 + 8u]), a1); a2 = fma(vec4f(w0), vec4f(X[s0 + 16u]), a2);
    a0 = fma(vec4f(w1), vec4f(X[s1]), a0); a1 = fma(vec4f(w1), vec4f(X[s1 + 8u]), a1); a2 = fma(vec4f(w1), vec4f(X[s1 + 16u]), a2);
    a0 = fma(vec4f(w2), vec4f(X[s2]), a0); a1 = fma(vec4f(w2), vec4f(X[s2 + 8u]), a1); a2 = fma(vec4f(w2), vec4f(X[s2 + 16u]), a2);
    a0 = fma(vec4f(w3), vec4f(X[s3]), a0); a1 = fma(vec4f(w3), vec4f(X[s3 + 8u]), a1); a2 = fma(vec4f(w3), vec4f(X[s3 + 16u]), a2);
    wsum += w0 + w1 + w2 + w3;
  }
  for (; k < cnt; k++) {
    let j = I[nbi + k * n]; let wt = F[nbw + k * n];
    let s = src + j * RW + cg;
    a0 = fma(vec4f(wt), vec4f(X[s]), a0);
    a1 = fma(vec4f(wt), vec4f(X[s + 8u]), a1);
    a2 = fma(vec4f(wt), vec4f(X[s + 16u]), a2);
    wsum += wt;
  }
  let inv = 1.0 / max(wsum, 1e-12);
  a0 *= inv; a1 *= inv; a2 *= inv;
  return HRow(vec2<f16>(a0.xy), vec2<f16>(a0.zw), vec2<f16>(a1.xy), vec2<f16>(a1.zw), vec2<f16>(a2.xy), vec2<f16>(a2.zw));
}

fn gather_fine(src: u32, row0: u32, rg: u32, cg: u32) {
  let r = row0 + 8u * rg;
  let c0 = 4u * cg; let c1 = 32u + c0; let c2 = 64u + c0;
  let g0 = gather_fine_row_h(src, r + 0u, cg); let g1 = gather_fine_row_h(src, r + 1u, cg);
  TA[(c0+0u)*4u+rg].a=vec2<f16>(g0.c0.x,g1.c0.x); TA[(c0+1u)*4u+rg].a=vec2<f16>(g0.c0.y,g1.c0.y);
  TA[(c0+2u)*4u+rg].a=vec2<f16>(g0.c1.x,g1.c1.x); TA[(c0+3u)*4u+rg].a=vec2<f16>(g0.c1.y,g1.c1.y);
  TA[(c1+0u)*4u+rg].a=vec2<f16>(g0.c2.x,g1.c2.x); TA[(c1+1u)*4u+rg].a=vec2<f16>(g0.c2.y,g1.c2.y);
  TA[(c1+2u)*4u+rg].a=vec2<f16>(g0.c3.x,g1.c3.x); TA[(c1+3u)*4u+rg].a=vec2<f16>(g0.c3.y,g1.c3.y);
  TA[(c2+0u)*4u+rg].a=vec2<f16>(g0.c4.x,g1.c4.x); TA[(c2+1u)*4u+rg].a=vec2<f16>(g0.c4.y,g1.c4.y);
  TA[(c2+2u)*4u+rg].a=vec2<f16>(g0.c5.x,g1.c5.x); TA[(c2+3u)*4u+rg].a=vec2<f16>(g0.c5.y,g1.c5.y);
  let g2 = gather_fine_row_h(src, r + 2u, cg); let g3 = gather_fine_row_h(src, r + 3u, cg);
  TA[(c0+0u)*4u+rg].b=vec2<f16>(g2.c0.x,g3.c0.x); TA[(c0+1u)*4u+rg].b=vec2<f16>(g2.c0.y,g3.c0.y);
  TA[(c0+2u)*4u+rg].b=vec2<f16>(g2.c1.x,g3.c1.x); TA[(c0+3u)*4u+rg].b=vec2<f16>(g2.c1.y,g3.c1.y);
  TA[(c1+0u)*4u+rg].b=vec2<f16>(g2.c2.x,g3.c2.x); TA[(c1+1u)*4u+rg].b=vec2<f16>(g2.c2.y,g3.c2.y);
  TA[(c1+2u)*4u+rg].b=vec2<f16>(g2.c3.x,g3.c3.x); TA[(c1+3u)*4u+rg].b=vec2<f16>(g2.c3.y,g3.c3.y);
  TA[(c2+0u)*4u+rg].b=vec2<f16>(g2.c4.x,g3.c4.x); TA[(c2+1u)*4u+rg].b=vec2<f16>(g2.c4.y,g3.c4.y);
  TA[(c2+2u)*4u+rg].b=vec2<f16>(g2.c5.x,g3.c5.x); TA[(c2+3u)*4u+rg].b=vec2<f16>(g2.c5.y,g3.c5.y);
  let g4 = gather_fine_row_h(src, r + 4u, cg); let g5 = gather_fine_row_h(src, r + 5u, cg);
  TA[(c0+0u)*4u+rg].c=vec2<f16>(g4.c0.x,g5.c0.x); TA[(c0+1u)*4u+rg].c=vec2<f16>(g4.c0.y,g5.c0.y);
  TA[(c0+2u)*4u+rg].c=vec2<f16>(g4.c1.x,g5.c1.x); TA[(c0+3u)*4u+rg].c=vec2<f16>(g4.c1.y,g5.c1.y);
  TA[(c1+0u)*4u+rg].c=vec2<f16>(g4.c2.x,g5.c2.x); TA[(c1+1u)*4u+rg].c=vec2<f16>(g4.c2.y,g5.c2.y);
  TA[(c1+2u)*4u+rg].c=vec2<f16>(g4.c3.x,g5.c3.x); TA[(c1+3u)*4u+rg].c=vec2<f16>(g4.c3.y,g5.c3.y);
  TA[(c2+0u)*4u+rg].c=vec2<f16>(g4.c4.x,g5.c4.x); TA[(c2+1u)*4u+rg].c=vec2<f16>(g4.c4.y,g5.c4.y);
  TA[(c2+2u)*4u+rg].c=vec2<f16>(g4.c5.x,g5.c5.x); TA[(c2+3u)*4u+rg].c=vec2<f16>(g4.c5.y,g5.c5.y);
  let g6 = gather_fine_row_h(src, r + 6u, cg); let g7 = gather_fine_row_h(src, r + 7u, cg);
  TA[(c0+0u)*4u+rg].d=vec2<f16>(g6.c0.x,g7.c0.x); TA[(c0+1u)*4u+rg].d=vec2<f16>(g6.c0.y,g7.c0.y);
  TA[(c0+2u)*4u+rg].d=vec2<f16>(g6.c1.x,g7.c1.x); TA[(c0+3u)*4u+rg].d=vec2<f16>(g6.c1.y,g7.c1.y);
  TA[(c1+0u)*4u+rg].d=vec2<f16>(g6.c2.x,g7.c2.x); TA[(c1+1u)*4u+rg].d=vec2<f16>(g6.c2.y,g7.c2.y);
  TA[(c1+2u)*4u+rg].d=vec2<f16>(g6.c3.x,g7.c3.x); TA[(c1+3u)*4u+rg].d=vec2<f16>(g6.c3.y,g7.c3.y);
  TA[(c2+0u)*4u+rg].d=vec2<f16>(g6.c4.x,g7.c4.x); TA[(c2+1u)*4u+rg].d=vec2<f16>(g6.c4.y,g7.c4.y);
  TA[(c2+2u)*4u+rg].d=vec2<f16>(g6.c5.x,g7.c5.x); TA[(c2+3u)*4u+rg].d=vec2<f16>(g6.c5.y,g7.c5.y);
}

// Coarse 3x3 stencil gather for ONE row c
fn gather_coarse_row(L: u32, c: u32, count: u32, cg: u32) -> FRow {
  if (c >= count) { return FRow(vec2f(0.0), vec2f(0.0), vec2f(0.0), vec2f(0.0), vec2f(0.0), vec2f(0.0)); }
  let n = N();
  let cnx = U.cnx[L]; let cny = U.cny[L];
  let src = U.cy[L] * 2u;
  let key = I[U.io3.y + L * n + c];
  let cx = i32(key % cnx);
  let cy = i32(key / cnx);
  var a0 = vec4f(0.0); var a1 = vec4f(0.0); var a2 = vec4f(0.0);
  var deg = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    let ny = cy + dy;
    if (ny < 0 || ny >= i32(cny)) { continue; }
    for (var dx = -1; dx <= 1; dx++) {
      let nx = cx + dx;
      if (nx < 0 || nx >= i32(cnx)) { continue; }
      let j = atomicLoad(&A[U.cmap[L] + u32(ny) * cnx + u32(nx)]);
      if (j < 0) { continue; }
      let s = src + u32(j) * RW + cg;
      a0 += vec4f(X[s]); a1 += vec4f(X[s + 8u]); a2 += vec4f(X[s + 16u]);
      deg += 1.0;
    }
  }
  let inv = 1.0 / max(deg, 1.0);
  a0 *= inv; a1 *= inv; a2 *= inv;
  return FRow(a0.xy, a0.zw, a1.xy, a1.zw, a2.xy, a2.zw);
}

fn gather_coarse(L: u32, row0: u32, count: u32, rg: u32, cg: u32) {
  let r = row0 + 8u * rg;
  let c0 = 4u * cg; let c1 = 32u + c0; let c2 = 64u + c0;
  let g0 = gather_coarse_row(L, r + 0u, count, cg); let g1 = gather_coarse_row(L, r + 1u, count, cg);
  TA[(c0+0u)*4u+rg].a=vec2<f16>(f16(g0.c0.x),f16(g1.c0.x)); TA[(c0+1u)*4u+rg].a=vec2<f16>(f16(g0.c0.y),f16(g1.c0.y));
  TA[(c0+2u)*4u+rg].a=vec2<f16>(f16(g0.c1.x),f16(g1.c1.x)); TA[(c0+3u)*4u+rg].a=vec2<f16>(f16(g0.c1.y),f16(g1.c1.y));
  TA[(c1+0u)*4u+rg].a=vec2<f16>(f16(g0.c2.x),f16(g1.c2.x)); TA[(c1+1u)*4u+rg].a=vec2<f16>(f16(g0.c2.y),f16(g1.c2.y));
  TA[(c1+2u)*4u+rg].a=vec2<f16>(f16(g0.c3.x),f16(g1.c3.x)); TA[(c1+3u)*4u+rg].a=vec2<f16>(f16(g0.c3.y),f16(g1.c3.y));
  TA[(c2+0u)*4u+rg].a=vec2<f16>(f16(g0.c4.x),f16(g1.c4.x)); TA[(c2+1u)*4u+rg].a=vec2<f16>(f16(g0.c4.y),f16(g1.c4.y));
  TA[(c2+2u)*4u+rg].a=vec2<f16>(f16(g0.c5.x),f16(g1.c5.x)); TA[(c2+3u)*4u+rg].a=vec2<f16>(f16(g0.c5.y),f16(g1.c5.y));
  let g2 = gather_coarse_row(L, r + 2u, count, cg); let g3 = gather_coarse_row(L, r + 3u, count, cg);
  TA[(c0+0u)*4u+rg].b=vec2<f16>(f16(g2.c0.x),f16(g3.c0.x)); TA[(c0+1u)*4u+rg].b=vec2<f16>(f16(g2.c0.y),f16(g3.c0.y));
  TA[(c0+2u)*4u+rg].b=vec2<f16>(f16(g2.c1.x),f16(g3.c1.x)); TA[(c0+3u)*4u+rg].b=vec2<f16>(f16(g2.c1.y),f16(g3.c1.y));
  TA[(c1+0u)*4u+rg].b=vec2<f16>(f16(g2.c2.x),f16(g3.c2.x)); TA[(c1+1u)*4u+rg].b=vec2<f16>(f16(g2.c2.y),f16(g3.c2.y));
  TA[(c1+2u)*4u+rg].b=vec2<f16>(f16(g2.c3.x),f16(g3.c3.x)); TA[(c1+3u)*4u+rg].b=vec2<f16>(f16(g2.c3.y),f16(g3.c3.y));
  TA[(c2+0u)*4u+rg].b=vec2<f16>(f16(g2.c4.x),f16(g3.c4.x)); TA[(c2+1u)*4u+rg].b=vec2<f16>(f16(g2.c4.y),f16(g3.c4.y));
  TA[(c2+2u)*4u+rg].b=vec2<f16>(f16(g2.c5.x),f16(g3.c5.x)); TA[(c2+3u)*4u+rg].b=vec2<f16>(f16(g2.c5.y),f16(g3.c5.y));
  let g4 = gather_coarse_row(L, r + 4u, count, cg); let g5 = gather_coarse_row(L, r + 5u, count, cg);
  TA[(c0+0u)*4u+rg].c=vec2<f16>(f16(g4.c0.x),f16(g5.c0.x)); TA[(c0+1u)*4u+rg].c=vec2<f16>(f16(g4.c0.y),f16(g5.c0.y));
  TA[(c0+2u)*4u+rg].c=vec2<f16>(f16(g4.c1.x),f16(g5.c1.x)); TA[(c0+3u)*4u+rg].c=vec2<f16>(f16(g4.c1.y),f16(g5.c1.y));
  TA[(c1+0u)*4u+rg].c=vec2<f16>(f16(g4.c2.x),f16(g5.c2.x)); TA[(c1+1u)*4u+rg].c=vec2<f16>(f16(g4.c2.y),f16(g5.c2.y));
  TA[(c1+2u)*4u+rg].c=vec2<f16>(f16(g4.c3.x),f16(g5.c3.x)); TA[(c1+3u)*4u+rg].c=vec2<f16>(f16(g4.c3.y),f16(g5.c3.y));
  TA[(c2+0u)*4u+rg].c=vec2<f16>(f16(g4.c4.x),f16(g5.c4.x)); TA[(c2+1u)*4u+rg].c=vec2<f16>(f16(g4.c4.y),f16(g5.c4.y));
  TA[(c2+2u)*4u+rg].c=vec2<f16>(f16(g4.c5.x),f16(g5.c5.x)); TA[(c2+3u)*4u+rg].c=vec2<f16>(f16(g4.c5.y),f16(g5.c5.y));
  let g6 = gather_coarse_row(L, r + 6u, count, cg); let g7 = gather_coarse_row(L, r + 7u, count, cg);
  TA[(c0+0u)*4u+rg].d=vec2<f16>(f16(g6.c0.x),f16(g7.c0.x)); TA[(c0+1u)*4u+rg].d=vec2<f16>(f16(g6.c0.y),f16(g7.c0.y));
  TA[(c0+2u)*4u+rg].d=vec2<f16>(f16(g6.c1.x),f16(g7.c1.x)); TA[(c0+3u)*4u+rg].d=vec2<f16>(f16(g6.c1.y),f16(g7.c1.y));
  TA[(c1+0u)*4u+rg].d=vec2<f16>(f16(g6.c2.x),f16(g7.c2.x)); TA[(c1+1u)*4u+rg].d=vec2<f16>(f16(g6.c2.y),f16(g7.c2.y));
  TA[(c1+2u)*4u+rg].d=vec2<f16>(f16(g6.c3.x),f16(g7.c3.x)); TA[(c1+3u)*4u+rg].d=vec2<f16>(f16(g6.c3.y),f16(g7.c3.y));
  TA[(c2+0u)*4u+rg].d=vec2<f16>(f16(g6.c4.x),f16(g7.c4.x)); TA[(c2+1u)*4u+rg].d=vec2<f16>(f16(g6.c4.y),f16(g7.c4.y));
  TA[(c2+2u)*4u+rg].d=vec2<f16>(f16(g6.c5.x),f16(g7.c5.x)); TA[(c2+3u)*4u+rg].d=vec2<f16>(f16(g6.c5.y),f16(g7.c5.y));
}


fn hrow_add(a: HRow, b: HRow) -> HRow { return HRow(a.c0+b.c0, a.c1+b.c1, a.c2+b.c2, a.c3+b.c3, a.c4+b.c4, a.c5+b.c5); }
fn hrow_add_fp32(a: HRow, b: HRow) -> HRow {
  return HRow(vec2<f16>(vec2f(a.c0)+vec2f(b.c0)),vec2<f16>(vec2f(a.c1)+vec2f(b.c1)),vec2<f16>(vec2f(a.c2)+vec2f(b.c2)),vec2<f16>(vec2f(a.c3)+vec2f(b.c3)),vec2<f16>(vec2f(a.c4)+vec2f(b.c4)),vec2<f16>(vec2f(a.c5)+vec2f(b.c5)));
}
fn hfrag_add_fp32(a: HFrag, b: HFrag) -> HFrag {
  return HFrag(hrow_add_fp32(a.r0,b.r0),hrow_add_fp32(a.r1,b.r1),hrow_add_fp32(a.r2,b.r2),hrow_add_fp32(a.r3,b.r3),hrow_add_fp32(a.r4,b.r4),hrow_add_fp32(a.r5,b.r5),hrow_add_fp32(a.r6,b.r6),hrow_add_fp32(a.r7,b.r7));
}
fn hrow_add_hb(a: HRow, b: HRow, bias: FRow) -> HRow {
  return HRow(vec2<f16>(vec2f(a.c0)+vec2f(b.c0)+bias.c0),vec2<f16>(vec2f(a.c1)+vec2f(b.c1)+bias.c1),vec2<f16>(vec2f(a.c2)+vec2f(b.c2)+bias.c2),vec2<f16>(vec2f(a.c3)+vec2f(b.c3)+bias.c3),vec2<f16>(vec2f(a.c4)+vec2f(b.c4)+bias.c4),vec2<f16>(vec2f(a.c5)+vec2f(b.c5)+bias.c5));
}
fn hfrag_add_hb(a: HFrag, b: HFrag, ofs: u32, cg: u32) -> HFrag {
  let bias = load_w_row(ofs, cg);
  return HFrag(hrow_add_hb(a.r0,b.r0,bias),hrow_add_hb(a.r1,b.r1,bias),hrow_add_hb(a.r2,b.r2,bias),hrow_add_hb(a.r3,b.r3,bias),hrow_add_hb(a.r4,b.r4,bias),hrow_add_hb(a.r5,b.r5,bias),hrow_add_hb(a.r6,b.r6,bias),hrow_add_hb(a.r7,b.r7,bias));
}
fn hrow_add_x_b(h: HRow, ofs: u32, r: u32, count: u32, cg: u32, b: FRow) -> HRow {
  var v0 = vec4f(0.0); var v1 = vec4f(0.0); var v2 = vec4f(0.0);
  if (r < count) { let p = ofs + r * RW + cg; v0 = vec4f(X[p]); v1 = vec4f(X[p + 8u]); v2 = vec4f(X[p + 16u]); }
  return HRow(vec2<f16>(v0.xy+b.c0+vec2f(h.c0)),vec2<f16>(v0.zw+b.c1+vec2f(h.c1)),vec2<f16>(v1.xy+b.c2+vec2f(h.c2)),vec2<f16>(v1.zw+b.c3+vec2f(h.c3)),vec2<f16>(v2.xy+b.c4+vec2f(h.c4)),vec2<f16>(v2.zw+b.c5+vec2f(h.c5)));
}
fn hrow_add_c_b(h: HRow, ofs: u32, r: u32, count: u32, cg: u32, b: FRow) -> HRow {
  var c0 = vec2f(0.0); var c1 = vec2f(0.0); var c2 = vec2f(0.0); var c3 = vec2f(0.0); var c4 = vec2f(0.0); var c5 = vec2f(0.0);
  if (r < count) { let p = ofs + r * 48u + 2u * cg; c0=C[p]; c1=C[p+1u]; c2=C[p+16u]; c3=C[p+17u]; c4=C[p+32u]; c5=C[p+33u]; }
  return HRow(vec2<f16>(c0+b.c0+vec2f(h.c0)),vec2<f16>(c1+b.c1+vec2f(h.c1)),vec2<f16>(c2+b.c2+vec2f(h.c2)),vec2<f16>(c3+b.c3+vec2f(h.c3)),vec2<f16>(c4+b.c4+vec2f(h.c4)),vec2<f16>(c5+b.c5+vec2f(h.c5)));
}
fn hrow_sum(r: HRow) -> f32 { let s = vec2f(r.c0)+vec2f(r.c1)+vec2f(r.c2)+vec2f(r.c3)+vec2f(r.c4)+vec2f(r.c5); return s.x+s.y; }
fn hrow_sqdev(r: HRow, m: f32) -> f32 {
  let mv = vec2f(m);
  let d0=vec2f(r.c0)-mv; let d1=vec2f(r.c1)-mv; let d2=vec2f(r.c2)-mv; let d3=vec2f(r.c3)-mv; let d4=vec2f(r.c4)-mv; let d5=vec2f(r.c5)-mv;
  return dot(d0,d0)+dot(d1,d1)+dot(d2,d2)+dot(d3,d3)+dot(d4,d4)+dot(d5,d5);
}
fn hrow_norm_h(r: HRow, m: f32, rs: f32, g: FRow, b: FRow) -> HRow {
  let mv = vec2f(m);
  return HRow(vec2<f16>((vec2f(r.c0)-mv)*rs*g.c0+b.c0),vec2<f16>((vec2f(r.c1)-mv)*rs*g.c1+b.c1),vec2<f16>((vec2f(r.c2)-mv)*rs*g.c2+b.c2),vec2<f16>((vec2f(r.c3)-mv)*rs*g.c3+b.c3),vec2<f16>((vec2f(r.c4)-mv)*rs*g.c4+b.c4),vec2<f16>((vec2f(r.c5)-mv)*rs*g.c5+b.c5));
}
fn layer_norm_h(x: HFrag, gofs: u32, bofs: u32, t: u32, cg: u32) -> HFrag {
  let s0 = vec4f(hrow_sum(x.r0),hrow_sum(x.r1),hrow_sum(x.r2),hrow_sum(x.r3));
  let s1 = vec4f(hrow_sum(x.r4),hrow_sum(x.r5),hrow_sum(x.r6),hrow_sum(x.r7));
  let m0 = rowsum8(s0, t) * (1.0 / 96.0); let m1 = rowsum8(s1, t) * (1.0 / 96.0);
  let q0 = vec4f(hrow_sqdev(x.r0,m0.x),hrow_sqdev(x.r1,m0.y),hrow_sqdev(x.r2,m0.z),hrow_sqdev(x.r3,m0.w));
  let q1 = vec4f(hrow_sqdev(x.r4,m1.x),hrow_sqdev(x.r5,m1.y),hrow_sqdev(x.r6,m1.z),hrow_sqdev(x.r7,m1.w));
  let rs0 = inverseSqrt(rowsum8(q0, t) * (1.0 / 96.0) + vec4f(1e-5));
  let rs1 = inverseSqrt(rowsum8(q1, t) * (1.0 / 96.0) + vec4f(1e-5));
  let g = load_w_row(gofs, cg); let b = load_w_row(bofs, cg);
  return HFrag(hrow_norm_h(x.r0,m0.x,rs0.x,g,b),hrow_norm_h(x.r1,m0.y,rs0.y,g,b),hrow_norm_h(x.r2,m0.z,rs0.z,g,b),hrow_norm_h(x.r3,m0.w,rs0.w,g,b),hrow_norm_h(x.r4,m1.x,rs1.x,g,b),hrow_norm_h(x.r5,m1.y,rs1.y,g,b),hrow_norm_h(x.r6,m1.z,rs1.z,g,b),hrow_norm_h(x.r7,m1.w,rs1.w,g,b));
}
fn put_TA_h(y: HFrag, rg: u32, cg: u32) {
  let c0 = 4u * cg; let c1 = 32u + c0; let c2 = 64u + c0;
  TA[(c0+0u)*4u+rg] = H8(vec2<f16>(y.r0.c0.x,y.r1.c0.x),vec2<f16>(y.r2.c0.x,y.r3.c0.x),vec2<f16>(y.r4.c0.x,y.r5.c0.x),vec2<f16>(y.r6.c0.x,y.r7.c0.x));
  TA[(c0+1u)*4u+rg] = H8(vec2<f16>(y.r0.c0.y,y.r1.c0.y),vec2<f16>(y.r2.c0.y,y.r3.c0.y),vec2<f16>(y.r4.c0.y,y.r5.c0.y),vec2<f16>(y.r6.c0.y,y.r7.c0.y));
  TA[(c0+2u)*4u+rg] = H8(vec2<f16>(y.r0.c1.x,y.r1.c1.x),vec2<f16>(y.r2.c1.x,y.r3.c1.x),vec2<f16>(y.r4.c1.x,y.r5.c1.x),vec2<f16>(y.r6.c1.x,y.r7.c1.x));
  TA[(c0+3u)*4u+rg] = H8(vec2<f16>(y.r0.c1.y,y.r1.c1.y),vec2<f16>(y.r2.c1.y,y.r3.c1.y),vec2<f16>(y.r4.c1.y,y.r5.c1.y),vec2<f16>(y.r6.c1.y,y.r7.c1.y));
  TA[(c1+0u)*4u+rg] = H8(vec2<f16>(y.r0.c2.x,y.r1.c2.x),vec2<f16>(y.r2.c2.x,y.r3.c2.x),vec2<f16>(y.r4.c2.x,y.r5.c2.x),vec2<f16>(y.r6.c2.x,y.r7.c2.x));
  TA[(c1+1u)*4u+rg] = H8(vec2<f16>(y.r0.c2.y,y.r1.c2.y),vec2<f16>(y.r2.c2.y,y.r3.c2.y),vec2<f16>(y.r4.c2.y,y.r5.c2.y),vec2<f16>(y.r6.c2.y,y.r7.c2.y));
  TA[(c1+2u)*4u+rg] = H8(vec2<f16>(y.r0.c3.x,y.r1.c3.x),vec2<f16>(y.r2.c3.x,y.r3.c3.x),vec2<f16>(y.r4.c3.x,y.r5.c3.x),vec2<f16>(y.r6.c3.x,y.r7.c3.x));
  TA[(c1+3u)*4u+rg] = H8(vec2<f16>(y.r0.c3.y,y.r1.c3.y),vec2<f16>(y.r2.c3.y,y.r3.c3.y),vec2<f16>(y.r4.c3.y,y.r5.c3.y),vec2<f16>(y.r6.c3.y,y.r7.c3.y));
  TA[(c2+0u)*4u+rg] = H8(vec2<f16>(y.r0.c4.x,y.r1.c4.x),vec2<f16>(y.r2.c4.x,y.r3.c4.x),vec2<f16>(y.r4.c4.x,y.r5.c4.x),vec2<f16>(y.r6.c4.x,y.r7.c4.x));
  TA[(c2+1u)*4u+rg] = H8(vec2<f16>(y.r0.c4.y,y.r1.c4.y),vec2<f16>(y.r2.c4.y,y.r3.c4.y),vec2<f16>(y.r4.c4.y,y.r5.c4.y),vec2<f16>(y.r6.c4.y,y.r7.c4.y));
  TA[(c2+2u)*4u+rg] = H8(vec2<f16>(y.r0.c5.x,y.r1.c5.x),vec2<f16>(y.r2.c5.x,y.r3.c5.x),vec2<f16>(y.r4.c5.x,y.r5.c5.x),vec2<f16>(y.r6.c5.x,y.r7.c5.x));
  TA[(c2+3u)*4u+rg] = H8(vec2<f16>(y.r0.c5.y,y.r1.c5.y),vec2<f16>(y.r2.c5.y,y.r3.c5.y),vec2<f16>(y.r4.c5.y,y.r5.c5.y),vec2<f16>(y.r6.c5.y,y.r7.c5.y));
}
fn store_h_row(ofs: u32, r: u32, count: u32, cg: u32, v: HRow) {
  if (r < count) { let b = ofs + r * RW + cg; X[b] = vec4<f16>(v.c0, v.c1); X[b+8u] = vec4<f16>(v.c2, v.c3); X[b+16u] = vec4<f16>(v.c4, v.c5); }
}
fn store_h(ofs: u32, y: HFrag, row0: u32, count: u32, rg: u32, cg: u32) {
  let r = row0 + 8u * rg;
  store_h_row(ofs, r+0u, count, cg, y.r0); store_h_row(ofs, r+1u, count, cg, y.r1);
  store_h_row(ofs, r+2u, count, cg, y.r2); store_h_row(ofs, r+3u, count, cg, y.r3);
  store_h_row(ofs, r+4u, count, cg, y.r4); store_h_row(ofs, r+5u, count, cg, y.r5);
  store_h_row(ofs, r+6u, count, cg, y.r6); store_h_row(ofs, r+7u, count, cg, y.r7);
}
fn dir_row_dot_h(r: HRow, d1b: FRow, wx: FRow, wy: FRow) -> vec2f {
  let f0 = vec2f(r.c0)+d1b.c0; let f1 = vec2f(r.c1)+d1b.c1; let f2 = vec2f(r.c2)+d1b.c2;
  let f3 = vec2f(r.c3)+d1b.c3; let f4 = vec2f(r.c4)+d1b.c4; let f5 = vec2f(r.c5)+d1b.c5;
  let s0 = vec2f(silu(f0.x),silu(f0.y)); let s1 = vec2f(silu(f1.x),silu(f1.y));
  let s2 = vec2f(silu(f2.x),silu(f2.y)); let s3 = vec2f(silu(f3.x),silu(f3.y));
  let s4 = vec2f(silu(f4.x),silu(f4.y)); let s5 = vec2f(silu(f5.x),silu(f5.y));
  return vec2f(dot(s0,wx.c0)+dot(s1,wx.c1)+dot(s2,wx.c2)+dot(s3,wx.c3)+dot(s4,wx.c4)+dot(s5,wx.c5),
               dot(s0,wy.c0)+dot(s1,wy.c1)+dot(s2,wy.c2)+dot(s3,wy.c3)+dot(s4,wy.c4)+dot(s5,wy.c5));
}
fn dir_row_dot_f(r: FRow, d1b: FRow, wx: FRow, wy: FRow) -> vec2f {
  let f0 = r.c0+d1b.c0; let f1 = r.c1+d1b.c1; let f2 = r.c2+d1b.c2;
  let f3 = r.c3+d1b.c3; let f4 = r.c4+d1b.c4; let f5 = r.c5+d1b.c5;
  let s0 = vec2f(silu(f0.x),silu(f0.y)); let s1 = vec2f(silu(f1.x),silu(f1.y));
  let s2 = vec2f(silu(f2.x),silu(f2.y)); let s3 = vec2f(silu(f3.x),silu(f3.y));
  let s4 = vec2f(silu(f4.x),silu(f4.y)); let s5 = vec2f(silu(f5.x),silu(f5.y));
  return vec2f(dot(s0,wx.c0)+dot(s1,wx.c1)+dot(s2,wx.c2)+dot(s3,wx.c3)+dot(s4,wx.c4)+dot(s5,wx.c5),
               dot(s0,wy.c0)+dot(s1,wy.c1)+dot(s2,wy.c2)+dot(s3,wy.c3)+dot(s4,wy.c4)+dot(s5,wy.c5));
}


fn enc_e2_ln_store(row0: u32, n: u32, t: u32, rg: u32, cg: u32) {
  var f00=vec2f(0.0);var f01=vec2f(0.0);var f02=vec2f(0.0);var f03=vec2f(0.0);var f04=vec2f(0.0);var f05=vec2f(0.0);
  var f10=vec2f(0.0);var f11=vec2f(0.0);var f12=vec2f(0.0);var f13=vec2f(0.0);var f14=vec2f(0.0);var f15=vec2f(0.0);
  var f20=vec2f(0.0);var f21=vec2f(0.0);var f22=vec2f(0.0);var f23=vec2f(0.0);var f24=vec2f(0.0);var f25=vec2f(0.0);
  var f30=vec2f(0.0);var f31=vec2f(0.0);var f32=vec2f(0.0);var f33=vec2f(0.0);var f34=vec2f(0.0);var f35=vec2f(0.0);
  var f40=vec2f(0.0);var f41=vec2f(0.0);var f42=vec2f(0.0);var f43=vec2f(0.0);var f44=vec2f(0.0);var f45=vec2f(0.0);
  var f50=vec2f(0.0);var f51=vec2f(0.0);var f52=vec2f(0.0);var f53=vec2f(0.0);var f54=vec2f(0.0);var f55=vec2f(0.0);
  var f60=vec2f(0.0);var f61=vec2f(0.0);var f62=vec2f(0.0);var f63=vec2f(0.0);var f64=vec2f(0.0);var f65=vec2f(0.0);
  var f70=vec2f(0.0);var f71=vec2f(0.0);var f72=vec2f(0.0);var f73=vec2f(0.0);var f74=vec2f(0.0);var f75=vec2f(0.0);
  { var wb = (U.wo0.z >> 1u) + cg; let wstride = 24u; let ws2 = 48u; let ws3 = 72u; let ws4 = 96u;
      var h00=vec2<f16>(0h);var h01=vec2<f16>(0h);var h02=vec2<f16>(0h);var h03=vec2<f16>(0h);var h04=vec2<f16>(0h);var h05=vec2<f16>(0h);
      var h10=vec2<f16>(0h);var h11=vec2<f16>(0h);var h12=vec2<f16>(0h);var h13=vec2<f16>(0h);var h14=vec2<f16>(0h);var h15=vec2<f16>(0h);
      var h20=vec2<f16>(0h);var h21=vec2<f16>(0h);var h22=vec2<f16>(0h);var h23=vec2<f16>(0h);var h24=vec2<f16>(0h);var h25=vec2<f16>(0h);
      var h30=vec2<f16>(0h);var h31=vec2<f16>(0h);var h32=vec2<f16>(0h);var h33=vec2<f16>(0h);var h34=vec2<f16>(0h);var h35=vec2<f16>(0h);
      var h40=vec2<f16>(0h);var h41=vec2<f16>(0h);var h42=vec2<f16>(0h);var h43=vec2<f16>(0h);var h44=vec2<f16>(0h);var h45=vec2<f16>(0h);
      var h50=vec2<f16>(0h);var h51=vec2<f16>(0h);var h52=vec2<f16>(0h);var h53=vec2<f16>(0h);var h54=vec2<f16>(0h);var h55=vec2<f16>(0h);
      var h60=vec2<f16>(0h);var h61=vec2<f16>(0h);var h62=vec2<f16>(0h);var h63=vec2<f16>(0h);var h64=vec2<f16>(0h);var h65=vec2<f16>(0h);
      var h70=vec2<f16>(0h);var h71=vec2<f16>(0h);var h72=vec2<f16>(0h);var h73=vec2<f16>(0h);var h74=vec2<f16>(0h);var h75=vec2<f16>(0h);
      for (var k = 0u; k < 24u; k += 4u) {
        let av0 = TA[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TA[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TA[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TA[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 24u; k < 48u; k += 4u) {
        let av0 = TA[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TA[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TA[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TA[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 48u; k < 72u; k += 4u) {
        let av0 = TA[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TA[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TA[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TA[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 72u; k < 96u; k += 4u) {
        let av0 = TA[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TA[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TA[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TA[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
  }
  { let b = load_w_row(U.wo0.w, cg);
    f00+=b.c0;f01+=b.c1;f02+=b.c2;f03+=b.c3;f04+=b.c4;f05+=b.c5;
    f10+=b.c0;f11+=b.c1;f12+=b.c2;f13+=b.c3;f14+=b.c4;f15+=b.c5;
    f20+=b.c0;f21+=b.c1;f22+=b.c2;f23+=b.c3;f24+=b.c4;f25+=b.c5;
    f30+=b.c0;f31+=b.c1;f32+=b.c2;f33+=b.c3;f34+=b.c4;f35+=b.c5;
    f40+=b.c0;f41+=b.c1;f42+=b.c2;f43+=b.c3;f44+=b.c4;f45+=b.c5;
    f50+=b.c0;f51+=b.c1;f52+=b.c2;f53+=b.c3;f54+=b.c4;f55+=b.c5;
    f60+=b.c0;f61+=b.c1;f62+=b.c2;f63+=b.c3;f64+=b.c4;f65+=b.c5;
    f70+=b.c0;f71+=b.c1;f72+=b.c2;f73+=b.c3;f74+=b.c4;f75+=b.c5;
  }
  { let r = row0 + 8u * rg;
    if (r + 0u < n) { let p = U.xo.x * 2u + (r + 0u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f00),vec2<f16>(f01)); X[p+8u]=vec4<f16>(vec2<f16>(f02),vec2<f16>(f03)); X[p+16u]=vec4<f16>(vec2<f16>(f04),vec2<f16>(f05)); }
    if (r + 1u < n) { let p = U.xo.x * 2u + (r + 1u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f10),vec2<f16>(f11)); X[p+8u]=vec4<f16>(vec2<f16>(f12),vec2<f16>(f13)); X[p+16u]=vec4<f16>(vec2<f16>(f14),vec2<f16>(f15)); }
    if (r + 2u < n) { let p = U.xo.x * 2u + (r + 2u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f20),vec2<f16>(f21)); X[p+8u]=vec4<f16>(vec2<f16>(f22),vec2<f16>(f23)); X[p+16u]=vec4<f16>(vec2<f16>(f24),vec2<f16>(f25)); }
    if (r + 3u < n) { let p = U.xo.x * 2u + (r + 3u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f30),vec2<f16>(f31)); X[p+8u]=vec4<f16>(vec2<f16>(f32),vec2<f16>(f33)); X[p+16u]=vec4<f16>(vec2<f16>(f34),vec2<f16>(f35)); }
    if (r + 4u < n) { let p = U.xo.x * 2u + (r + 4u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f40),vec2<f16>(f41)); X[p+8u]=vec4<f16>(vec2<f16>(f42),vec2<f16>(f43)); X[p+16u]=vec4<f16>(vec2<f16>(f44),vec2<f16>(f45)); }
    if (r + 5u < n) { let p = U.xo.x * 2u + (r + 5u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f50),vec2<f16>(f51)); X[p+8u]=vec4<f16>(vec2<f16>(f52),vec2<f16>(f53)); X[p+16u]=vec4<f16>(vec2<f16>(f54),vec2<f16>(f55)); }
    if (r + 6u < n) { let p = U.xo.x * 2u + (r + 6u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f60),vec2<f16>(f61)); X[p+8u]=vec4<f16>(vec2<f16>(f62),vec2<f16>(f63)); X[p+16u]=vec4<f16>(vec2<f16>(f64),vec2<f16>(f65)); }
    if (r + 7u < n) { let p = U.xo.x * 2u + (r + 7u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f70),vec2<f16>(f71)); X[p+8u]=vec4<f16>(vec2<f16>(f72),vec2<f16>(f73)); X[p+16u]=vec4<f16>(vec2<f16>(f74),vec2<f16>(f75)); }
  }
  let o0 = U.blk[0];
  let rs_0 = (f00+f01+f02+f03+f04+f05);
  let rs_1 = (f10+f11+f12+f13+f14+f15);
  let rs_2 = (f20+f21+f22+f23+f24+f25);
  let rs_3 = (f30+f31+f32+f33+f34+f35);
  let rs_4 = (f40+f41+f42+f43+f44+f45);
  let rs_5 = (f50+f51+f52+f53+f54+f55);
  let rs_6 = (f60+f61+f62+f63+f64+f65);
  let rs_7 = (f70+f71+f72+f73+f74+f75);
  let m0 = rowsum8(vec4f(rs_0.x+rs_0.y, rs_1.x+rs_1.y, rs_2.x+rs_2.y, rs_3.x+rs_3.y), t) * (1.0 / 96.0);
  let m1 = rowsum8(vec4f(rs_4.x+rs_4.y, rs_5.x+rs_5.y, rs_6.x+rs_6.y, rs_7.x+rs_7.y), t) * (1.0 / 96.0);
  f00-=vec2f(m0.x);f01-=vec2f(m0.x);f02-=vec2f(m0.x);f03-=vec2f(m0.x);f04-=vec2f(m0.x);f05-=vec2f(m0.x);
  f10-=vec2f(m0.y);f11-=vec2f(m0.y);f12-=vec2f(m0.y);f13-=vec2f(m0.y);f14-=vec2f(m0.y);f15-=vec2f(m0.y);
  f20-=vec2f(m0.z);f21-=vec2f(m0.z);f22-=vec2f(m0.z);f23-=vec2f(m0.z);f24-=vec2f(m0.z);f25-=vec2f(m0.z);
  f30-=vec2f(m0.w);f31-=vec2f(m0.w);f32-=vec2f(m0.w);f33-=vec2f(m0.w);f34-=vec2f(m0.w);f35-=vec2f(m0.w);
  f40-=vec2f(m1.x);f41-=vec2f(m1.x);f42-=vec2f(m1.x);f43-=vec2f(m1.x);f44-=vec2f(m1.x);f45-=vec2f(m1.x);
  f50-=vec2f(m1.y);f51-=vec2f(m1.y);f52-=vec2f(m1.y);f53-=vec2f(m1.y);f54-=vec2f(m1.y);f55-=vec2f(m1.y);
  f60-=vec2f(m1.z);f61-=vec2f(m1.z);f62-=vec2f(m1.z);f63-=vec2f(m1.z);f64-=vec2f(m1.z);f65-=vec2f(m1.z);
  f70-=vec2f(m1.w);f71-=vec2f(m1.w);f72-=vec2f(m1.w);f73-=vec2f(m1.w);f74-=vec2f(m1.w);f75-=vec2f(m1.w);
  let q_0 = dot(f00,f00)+dot(f01,f01)+dot(f02,f02)+dot(f03,f03)+dot(f04,f04)+dot(f05,f05);
  let q_1 = dot(f10,f10)+dot(f11,f11)+dot(f12,f12)+dot(f13,f13)+dot(f14,f14)+dot(f15,f15);
  let q_2 = dot(f20,f20)+dot(f21,f21)+dot(f22,f22)+dot(f23,f23)+dot(f24,f24)+dot(f25,f25);
  let q_3 = dot(f30,f30)+dot(f31,f31)+dot(f32,f32)+dot(f33,f33)+dot(f34,f34)+dot(f35,f35);
  let q_4 = dot(f40,f40)+dot(f41,f41)+dot(f42,f42)+dot(f43,f43)+dot(f44,f44)+dot(f45,f45);
  let q_5 = dot(f50,f50)+dot(f51,f51)+dot(f52,f52)+dot(f53,f53)+dot(f54,f54)+dot(f55,f55);
  let q_6 = dot(f60,f60)+dot(f61,f61)+dot(f62,f62)+dot(f63,f63)+dot(f64,f64)+dot(f65,f65);
  let q_7 = dot(f70,f70)+dot(f71,f71)+dot(f72,f72)+dot(f73,f73)+dot(f74,f74)+dot(f75,f75);
  let inv0 = inverseSqrt(rowsum8(vec4f(q_0, q_1, q_2, q_3), t) * (1.0 / 96.0) + vec4f(1e-5));
  let inv1 = inverseSqrt(rowsum8(vec4f(q_4, q_5, q_6, q_7), t) * (1.0 / 96.0) + vec4f(1e-5));
  let lgn = load_w_row(o0.x, cg); let lbn = load_w_row(o0.y, cg);
  f00=fma(f00*vec2f(inv0.x),lgn.c0,lbn.c0);f01=fma(f01*vec2f(inv0.x),lgn.c1,lbn.c1);f02=fma(f02*vec2f(inv0.x),lgn.c2,lbn.c2);f03=fma(f03*vec2f(inv0.x),lgn.c3,lbn.c3);f04=fma(f04*vec2f(inv0.x),lgn.c4,lbn.c4);f05=fma(f05*vec2f(inv0.x),lgn.c5,lbn.c5);
  f10=fma(f10*vec2f(inv0.y),lgn.c0,lbn.c0);f11=fma(f11*vec2f(inv0.y),lgn.c1,lbn.c1);f12=fma(f12*vec2f(inv0.y),lgn.c2,lbn.c2);f13=fma(f13*vec2f(inv0.y),lgn.c3,lbn.c3);f14=fma(f14*vec2f(inv0.y),lgn.c4,lbn.c4);f15=fma(f15*vec2f(inv0.y),lgn.c5,lbn.c5);
  f20=fma(f20*vec2f(inv0.z),lgn.c0,lbn.c0);f21=fma(f21*vec2f(inv0.z),lgn.c1,lbn.c1);f22=fma(f22*vec2f(inv0.z),lgn.c2,lbn.c2);f23=fma(f23*vec2f(inv0.z),lgn.c3,lbn.c3);f24=fma(f24*vec2f(inv0.z),lgn.c4,lbn.c4);f25=fma(f25*vec2f(inv0.z),lgn.c5,lbn.c5);
  f30=fma(f30*vec2f(inv0.w),lgn.c0,lbn.c0);f31=fma(f31*vec2f(inv0.w),lgn.c1,lbn.c1);f32=fma(f32*vec2f(inv0.w),lgn.c2,lbn.c2);f33=fma(f33*vec2f(inv0.w),lgn.c3,lbn.c3);f34=fma(f34*vec2f(inv0.w),lgn.c4,lbn.c4);f35=fma(f35*vec2f(inv0.w),lgn.c5,lbn.c5);
  f40=fma(f40*vec2f(inv1.x),lgn.c0,lbn.c0);f41=fma(f41*vec2f(inv1.x),lgn.c1,lbn.c1);f42=fma(f42*vec2f(inv1.x),lgn.c2,lbn.c2);f43=fma(f43*vec2f(inv1.x),lgn.c3,lbn.c3);f44=fma(f44*vec2f(inv1.x),lgn.c4,lbn.c4);f45=fma(f45*vec2f(inv1.x),lgn.c5,lbn.c5);
  f50=fma(f50*vec2f(inv1.y),lgn.c0,lbn.c0);f51=fma(f51*vec2f(inv1.y),lgn.c1,lbn.c1);f52=fma(f52*vec2f(inv1.y),lgn.c2,lbn.c2);f53=fma(f53*vec2f(inv1.y),lgn.c3,lbn.c3);f54=fma(f54*vec2f(inv1.y),lgn.c4,lbn.c4);f55=fma(f55*vec2f(inv1.y),lgn.c5,lbn.c5);
  f60=fma(f60*vec2f(inv1.z),lgn.c0,lbn.c0);f61=fma(f61*vec2f(inv1.z),lgn.c1,lbn.c1);f62=fma(f62*vec2f(inv1.z),lgn.c2,lbn.c2);f63=fma(f63*vec2f(inv1.z),lgn.c3,lbn.c3);f64=fma(f64*vec2f(inv1.z),lgn.c4,lbn.c4);f65=fma(f65*vec2f(inv1.z),lgn.c5,lbn.c5);
  f70=fma(f70*vec2f(inv1.w),lgn.c0,lbn.c0);f71=fma(f71*vec2f(inv1.w),lgn.c1,lbn.c1);f72=fma(f72*vec2f(inv1.w),lgn.c2,lbn.c2);f73=fma(f73*vec2f(inv1.w),lgn.c3,lbn.c3);f74=fma(f74*vec2f(inv1.w),lgn.c4,lbn.c4);f75=fma(f75*vec2f(inv1.w),lgn.c5,lbn.c5);
  { let r = row0 + 8u * rg;
    if (r + 0u < n) { let p = U.xo.y * 2u + (r + 0u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f00),vec2<f16>(f01)); X[p+8u]=vec4<f16>(vec2<f16>(f02),vec2<f16>(f03)); X[p+16u]=vec4<f16>(vec2<f16>(f04),vec2<f16>(f05)); }
    if (r + 1u < n) { let p = U.xo.y * 2u + (r + 1u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f10),vec2<f16>(f11)); X[p+8u]=vec4<f16>(vec2<f16>(f12),vec2<f16>(f13)); X[p+16u]=vec4<f16>(vec2<f16>(f14),vec2<f16>(f15)); }
    if (r + 2u < n) { let p = U.xo.y * 2u + (r + 2u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f20),vec2<f16>(f21)); X[p+8u]=vec4<f16>(vec2<f16>(f22),vec2<f16>(f23)); X[p+16u]=vec4<f16>(vec2<f16>(f24),vec2<f16>(f25)); }
    if (r + 3u < n) { let p = U.xo.y * 2u + (r + 3u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f30),vec2<f16>(f31)); X[p+8u]=vec4<f16>(vec2<f16>(f32),vec2<f16>(f33)); X[p+16u]=vec4<f16>(vec2<f16>(f34),vec2<f16>(f35)); }
    if (r + 4u < n) { let p = U.xo.y * 2u + (r + 4u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f40),vec2<f16>(f41)); X[p+8u]=vec4<f16>(vec2<f16>(f42),vec2<f16>(f43)); X[p+16u]=vec4<f16>(vec2<f16>(f44),vec2<f16>(f45)); }
    if (r + 5u < n) { let p = U.xo.y * 2u + (r + 5u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f50),vec2<f16>(f51)); X[p+8u]=vec4<f16>(vec2<f16>(f52),vec2<f16>(f53)); X[p+16u]=vec4<f16>(vec2<f16>(f54),vec2<f16>(f55)); }
    if (r + 6u < n) { let p = U.xo.y * 2u + (r + 6u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f60),vec2<f16>(f61)); X[p+8u]=vec4<f16>(vec2<f16>(f62),vec2<f16>(f63)); X[p+16u]=vec4<f16>(vec2<f16>(f64),vec2<f16>(f65)); }
    if (r + 7u < n) { let p = U.xo.y * 2u + (r + 7u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f70),vec2<f16>(f71)); X[p+8u]=vec4<f16>(vec2<f16>(f72),vec2<f16>(f73)); X[p+16u]=vec4<f16>(vec2<f16>(f74),vec2<f16>(f75)); }
  }
}
fn wp_ln_x_to_ta(w_ofs: u32, pb_ofs: u32, n2g_ofs: u32, n2b_ofs: u32, src_xofs: u32, dst_xofs: u32, row0: u32, count: u32, t: u32, rg: u32, cg: u32) {
  var f00=vec2f(0.0);var f01=vec2f(0.0);var f02=vec2f(0.0);var f03=vec2f(0.0);var f04=vec2f(0.0);var f05=vec2f(0.0);
  var f10=vec2f(0.0);var f11=vec2f(0.0);var f12=vec2f(0.0);var f13=vec2f(0.0);var f14=vec2f(0.0);var f15=vec2f(0.0);
  var f20=vec2f(0.0);var f21=vec2f(0.0);var f22=vec2f(0.0);var f23=vec2f(0.0);var f24=vec2f(0.0);var f25=vec2f(0.0);
  var f30=vec2f(0.0);var f31=vec2f(0.0);var f32=vec2f(0.0);var f33=vec2f(0.0);var f34=vec2f(0.0);var f35=vec2f(0.0);
  var f40=vec2f(0.0);var f41=vec2f(0.0);var f42=vec2f(0.0);var f43=vec2f(0.0);var f44=vec2f(0.0);var f45=vec2f(0.0);
  var f50=vec2f(0.0);var f51=vec2f(0.0);var f52=vec2f(0.0);var f53=vec2f(0.0);var f54=vec2f(0.0);var f55=vec2f(0.0);
  var f60=vec2f(0.0);var f61=vec2f(0.0);var f62=vec2f(0.0);var f63=vec2f(0.0);var f64=vec2f(0.0);var f65=vec2f(0.0);
  var f70=vec2f(0.0);var f71=vec2f(0.0);var f72=vec2f(0.0);var f73=vec2f(0.0);var f74=vec2f(0.0);var f75=vec2f(0.0);
  { var wb = w_ofs + cg; let wstride = 24u; let ws2 = 48u; let ws3 = 72u; let ws4 = 96u;
      var h00=vec2<f16>(0h);var h01=vec2<f16>(0h);var h02=vec2<f16>(0h);var h03=vec2<f16>(0h);var h04=vec2<f16>(0h);var h05=vec2<f16>(0h);
      var h10=vec2<f16>(0h);var h11=vec2<f16>(0h);var h12=vec2<f16>(0h);var h13=vec2<f16>(0h);var h14=vec2<f16>(0h);var h15=vec2<f16>(0h);
      var h20=vec2<f16>(0h);var h21=vec2<f16>(0h);var h22=vec2<f16>(0h);var h23=vec2<f16>(0h);var h24=vec2<f16>(0h);var h25=vec2<f16>(0h);
      var h30=vec2<f16>(0h);var h31=vec2<f16>(0h);var h32=vec2<f16>(0h);var h33=vec2<f16>(0h);var h34=vec2<f16>(0h);var h35=vec2<f16>(0h);
      var h40=vec2<f16>(0h);var h41=vec2<f16>(0h);var h42=vec2<f16>(0h);var h43=vec2<f16>(0h);var h44=vec2<f16>(0h);var h45=vec2<f16>(0h);
      var h50=vec2<f16>(0h);var h51=vec2<f16>(0h);var h52=vec2<f16>(0h);var h53=vec2<f16>(0h);var h54=vec2<f16>(0h);var h55=vec2<f16>(0h);
      var h60=vec2<f16>(0h);var h61=vec2<f16>(0h);var h62=vec2<f16>(0h);var h63=vec2<f16>(0h);var h64=vec2<f16>(0h);var h65=vec2<f16>(0h);
      var h70=vec2<f16>(0h);var h71=vec2<f16>(0h);var h72=vec2<f16>(0h);var h73=vec2<f16>(0h);var h74=vec2<f16>(0h);var h75=vec2<f16>(0h);
      for (var k = 0u; k < 24u; k += 4u) {
        let av0 = TA[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TA[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TA[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TA[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 24u; k < 48u; k += 4u) {
        let av0 = TA[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TA[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TA[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TA[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 48u; k < 72u; k += 4u) {
        let av0 = TA[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TA[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TA[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TA[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 72u; k < 96u; k += 4u) {
        let av0 = TA[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TA[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TA[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TA[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
  }
  { let b = load_w_row(pb_ofs, cg); let r = row0 + 8u * rg;
    if (r + 0u < count) { let p = src_xofs + (r + 0u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f00+=v0.xy+b.c0; f01+=v0.zw+b.c1; f02+=v1.xy+b.c2; f03+=v1.zw+b.c3; f04+=v2.xy+b.c4; f05+=v2.zw+b.c5; } else { f00+=b.c0; f01+=b.c1; f02+=b.c2; f03+=b.c3; f04+=b.c4; f05+=b.c5; }
    if (r + 1u < count) { let p = src_xofs + (r + 1u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f10+=v0.xy+b.c0; f11+=v0.zw+b.c1; f12+=v1.xy+b.c2; f13+=v1.zw+b.c3; f14+=v2.xy+b.c4; f15+=v2.zw+b.c5; } else { f10+=b.c0; f11+=b.c1; f12+=b.c2; f13+=b.c3; f14+=b.c4; f15+=b.c5; }
    if (r + 2u < count) { let p = src_xofs + (r + 2u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f20+=v0.xy+b.c0; f21+=v0.zw+b.c1; f22+=v1.xy+b.c2; f23+=v1.zw+b.c3; f24+=v2.xy+b.c4; f25+=v2.zw+b.c5; } else { f20+=b.c0; f21+=b.c1; f22+=b.c2; f23+=b.c3; f24+=b.c4; f25+=b.c5; }
    if (r + 3u < count) { let p = src_xofs + (r + 3u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f30+=v0.xy+b.c0; f31+=v0.zw+b.c1; f32+=v1.xy+b.c2; f33+=v1.zw+b.c3; f34+=v2.xy+b.c4; f35+=v2.zw+b.c5; } else { f30+=b.c0; f31+=b.c1; f32+=b.c2; f33+=b.c3; f34+=b.c4; f35+=b.c5; }
    if (r + 4u < count) { let p = src_xofs + (r + 4u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f40+=v0.xy+b.c0; f41+=v0.zw+b.c1; f42+=v1.xy+b.c2; f43+=v1.zw+b.c3; f44+=v2.xy+b.c4; f45+=v2.zw+b.c5; } else { f40+=b.c0; f41+=b.c1; f42+=b.c2; f43+=b.c3; f44+=b.c4; f45+=b.c5; }
    if (r + 5u < count) { let p = src_xofs + (r + 5u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f50+=v0.xy+b.c0; f51+=v0.zw+b.c1; f52+=v1.xy+b.c2; f53+=v1.zw+b.c3; f54+=v2.xy+b.c4; f55+=v2.zw+b.c5; } else { f50+=b.c0; f51+=b.c1; f52+=b.c2; f53+=b.c3; f54+=b.c4; f55+=b.c5; }
    if (r + 6u < count) { let p = src_xofs + (r + 6u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f60+=v0.xy+b.c0; f61+=v0.zw+b.c1; f62+=v1.xy+b.c2; f63+=v1.zw+b.c3; f64+=v2.xy+b.c4; f65+=v2.zw+b.c5; } else { f60+=b.c0; f61+=b.c1; f62+=b.c2; f63+=b.c3; f64+=b.c4; f65+=b.c5; }
    if (r + 7u < count) { let p = src_xofs + (r + 7u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f70+=v0.xy+b.c0; f71+=v0.zw+b.c1; f72+=v1.xy+b.c2; f73+=v1.zw+b.c3; f74+=v2.xy+b.c4; f75+=v2.zw+b.c5; } else { f70+=b.c0; f71+=b.c1; f72+=b.c2; f73+=b.c3; f74+=b.c4; f75+=b.c5; }
  }
  { let r = row0 + 8u * rg;
    if (r + 0u < count) { let p = dst_xofs + (r + 0u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f00),vec2<f16>(f01)); X[p+8u]=vec4<f16>(vec2<f16>(f02),vec2<f16>(f03)); X[p+16u]=vec4<f16>(vec2<f16>(f04),vec2<f16>(f05)); }
    if (r + 1u < count) { let p = dst_xofs + (r + 1u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f10),vec2<f16>(f11)); X[p+8u]=vec4<f16>(vec2<f16>(f12),vec2<f16>(f13)); X[p+16u]=vec4<f16>(vec2<f16>(f14),vec2<f16>(f15)); }
    if (r + 2u < count) { let p = dst_xofs + (r + 2u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f20),vec2<f16>(f21)); X[p+8u]=vec4<f16>(vec2<f16>(f22),vec2<f16>(f23)); X[p+16u]=vec4<f16>(vec2<f16>(f24),vec2<f16>(f25)); }
    if (r + 3u < count) { let p = dst_xofs + (r + 3u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f30),vec2<f16>(f31)); X[p+8u]=vec4<f16>(vec2<f16>(f32),vec2<f16>(f33)); X[p+16u]=vec4<f16>(vec2<f16>(f34),vec2<f16>(f35)); }
    if (r + 4u < count) { let p = dst_xofs + (r + 4u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f40),vec2<f16>(f41)); X[p+8u]=vec4<f16>(vec2<f16>(f42),vec2<f16>(f43)); X[p+16u]=vec4<f16>(vec2<f16>(f44),vec2<f16>(f45)); }
    if (r + 5u < count) { let p = dst_xofs + (r + 5u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f50),vec2<f16>(f51)); X[p+8u]=vec4<f16>(vec2<f16>(f52),vec2<f16>(f53)); X[p+16u]=vec4<f16>(vec2<f16>(f54),vec2<f16>(f55)); }
    if (r + 6u < count) { let p = dst_xofs + (r + 6u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f60),vec2<f16>(f61)); X[p+8u]=vec4<f16>(vec2<f16>(f62),vec2<f16>(f63)); X[p+16u]=vec4<f16>(vec2<f16>(f64),vec2<f16>(f65)); }
    if (r + 7u < count) { let p = dst_xofs + (r + 7u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f70),vec2<f16>(f71)); X[p+8u]=vec4<f16>(vec2<f16>(f72),vec2<f16>(f73)); X[p+16u]=vec4<f16>(vec2<f16>(f74),vec2<f16>(f75)); }
  }
  let rs_0 = (f00+f01+f02+f03+f04+f05);
  let rs_1 = (f10+f11+f12+f13+f14+f15);
  let rs_2 = (f20+f21+f22+f23+f24+f25);
  let rs_3 = (f30+f31+f32+f33+f34+f35);
  let rs_4 = (f40+f41+f42+f43+f44+f45);
  let rs_5 = (f50+f51+f52+f53+f54+f55);
  let rs_6 = (f60+f61+f62+f63+f64+f65);
  let rs_7 = (f70+f71+f72+f73+f74+f75);
  let m0 = rowsum8(vec4f(rs_0.x+rs_0.y, rs_1.x+rs_1.y, rs_2.x+rs_2.y, rs_3.x+rs_3.y), t) * (1.0 / 96.0);
  let m1 = rowsum8(vec4f(rs_4.x+rs_4.y, rs_5.x+rs_5.y, rs_6.x+rs_6.y, rs_7.x+rs_7.y), t) * (1.0 / 96.0);
  f00-=vec2f(m0.x);f01-=vec2f(m0.x);f02-=vec2f(m0.x);f03-=vec2f(m0.x);f04-=vec2f(m0.x);f05-=vec2f(m0.x);
  f10-=vec2f(m0.y);f11-=vec2f(m0.y);f12-=vec2f(m0.y);f13-=vec2f(m0.y);f14-=vec2f(m0.y);f15-=vec2f(m0.y);
  f20-=vec2f(m0.z);f21-=vec2f(m0.z);f22-=vec2f(m0.z);f23-=vec2f(m0.z);f24-=vec2f(m0.z);f25-=vec2f(m0.z);
  f30-=vec2f(m0.w);f31-=vec2f(m0.w);f32-=vec2f(m0.w);f33-=vec2f(m0.w);f34-=vec2f(m0.w);f35-=vec2f(m0.w);
  f40-=vec2f(m1.x);f41-=vec2f(m1.x);f42-=vec2f(m1.x);f43-=vec2f(m1.x);f44-=vec2f(m1.x);f45-=vec2f(m1.x);
  f50-=vec2f(m1.y);f51-=vec2f(m1.y);f52-=vec2f(m1.y);f53-=vec2f(m1.y);f54-=vec2f(m1.y);f55-=vec2f(m1.y);
  f60-=vec2f(m1.z);f61-=vec2f(m1.z);f62-=vec2f(m1.z);f63-=vec2f(m1.z);f64-=vec2f(m1.z);f65-=vec2f(m1.z);
  f70-=vec2f(m1.w);f71-=vec2f(m1.w);f72-=vec2f(m1.w);f73-=vec2f(m1.w);f74-=vec2f(m1.w);f75-=vec2f(m1.w);
  let q_0 = dot(f00,f00)+dot(f01,f01)+dot(f02,f02)+dot(f03,f03)+dot(f04,f04)+dot(f05,f05);
  let q_1 = dot(f10,f10)+dot(f11,f11)+dot(f12,f12)+dot(f13,f13)+dot(f14,f14)+dot(f15,f15);
  let q_2 = dot(f20,f20)+dot(f21,f21)+dot(f22,f22)+dot(f23,f23)+dot(f24,f24)+dot(f25,f25);
  let q_3 = dot(f30,f30)+dot(f31,f31)+dot(f32,f32)+dot(f33,f33)+dot(f34,f34)+dot(f35,f35);
  let q_4 = dot(f40,f40)+dot(f41,f41)+dot(f42,f42)+dot(f43,f43)+dot(f44,f44)+dot(f45,f45);
  let q_5 = dot(f50,f50)+dot(f51,f51)+dot(f52,f52)+dot(f53,f53)+dot(f54,f54)+dot(f55,f55);
  let q_6 = dot(f60,f60)+dot(f61,f61)+dot(f62,f62)+dot(f63,f63)+dot(f64,f64)+dot(f65,f65);
  let q_7 = dot(f70,f70)+dot(f71,f71)+dot(f72,f72)+dot(f73,f73)+dot(f74,f74)+dot(f75,f75);
  let inv0 = inverseSqrt(rowsum8(vec4f(q_0, q_1, q_2, q_3), t) * (1.0 / 96.0) + vec4f(1e-5));
  let inv1 = inverseSqrt(rowsum8(vec4f(q_4, q_5, q_6, q_7), t) * (1.0 / 96.0) + vec4f(1e-5));
  let lgn = load_w_row(n2g_ofs, cg); let lbn = load_w_row(n2b_ofs, cg);
  f00=fma(f00*vec2f(inv0.x),lgn.c0,lbn.c0);f01=fma(f01*vec2f(inv0.x),lgn.c1,lbn.c1);f02=fma(f02*vec2f(inv0.x),lgn.c2,lbn.c2);f03=fma(f03*vec2f(inv0.x),lgn.c3,lbn.c3);f04=fma(f04*vec2f(inv0.x),lgn.c4,lbn.c4);f05=fma(f05*vec2f(inv0.x),lgn.c5,lbn.c5);
  f10=fma(f10*vec2f(inv0.y),lgn.c0,lbn.c0);f11=fma(f11*vec2f(inv0.y),lgn.c1,lbn.c1);f12=fma(f12*vec2f(inv0.y),lgn.c2,lbn.c2);f13=fma(f13*vec2f(inv0.y),lgn.c3,lbn.c3);f14=fma(f14*vec2f(inv0.y),lgn.c4,lbn.c4);f15=fma(f15*vec2f(inv0.y),lgn.c5,lbn.c5);
  f20=fma(f20*vec2f(inv0.z),lgn.c0,lbn.c0);f21=fma(f21*vec2f(inv0.z),lgn.c1,lbn.c1);f22=fma(f22*vec2f(inv0.z),lgn.c2,lbn.c2);f23=fma(f23*vec2f(inv0.z),lgn.c3,lbn.c3);f24=fma(f24*vec2f(inv0.z),lgn.c4,lbn.c4);f25=fma(f25*vec2f(inv0.z),lgn.c5,lbn.c5);
  f30=fma(f30*vec2f(inv0.w),lgn.c0,lbn.c0);f31=fma(f31*vec2f(inv0.w),lgn.c1,lbn.c1);f32=fma(f32*vec2f(inv0.w),lgn.c2,lbn.c2);f33=fma(f33*vec2f(inv0.w),lgn.c3,lbn.c3);f34=fma(f34*vec2f(inv0.w),lgn.c4,lbn.c4);f35=fma(f35*vec2f(inv0.w),lgn.c5,lbn.c5);
  f40=fma(f40*vec2f(inv1.x),lgn.c0,lbn.c0);f41=fma(f41*vec2f(inv1.x),lgn.c1,lbn.c1);f42=fma(f42*vec2f(inv1.x),lgn.c2,lbn.c2);f43=fma(f43*vec2f(inv1.x),lgn.c3,lbn.c3);f44=fma(f44*vec2f(inv1.x),lgn.c4,lbn.c4);f45=fma(f45*vec2f(inv1.x),lgn.c5,lbn.c5);
  f50=fma(f50*vec2f(inv1.y),lgn.c0,lbn.c0);f51=fma(f51*vec2f(inv1.y),lgn.c1,lbn.c1);f52=fma(f52*vec2f(inv1.y),lgn.c2,lbn.c2);f53=fma(f53*vec2f(inv1.y),lgn.c3,lbn.c3);f54=fma(f54*vec2f(inv1.y),lgn.c4,lbn.c4);f55=fma(f55*vec2f(inv1.y),lgn.c5,lbn.c5);
  f60=fma(f60*vec2f(inv1.z),lgn.c0,lbn.c0);f61=fma(f61*vec2f(inv1.z),lgn.c1,lbn.c1);f62=fma(f62*vec2f(inv1.z),lgn.c2,lbn.c2);f63=fma(f63*vec2f(inv1.z),lgn.c3,lbn.c3);f64=fma(f64*vec2f(inv1.z),lgn.c4,lbn.c4);f65=fma(f65*vec2f(inv1.z),lgn.c5,lbn.c5);
  f70=fma(f70*vec2f(inv1.w),lgn.c0,lbn.c0);f71=fma(f71*vec2f(inv1.w),lgn.c1,lbn.c1);f72=fma(f72*vec2f(inv1.w),lgn.c2,lbn.c2);f73=fma(f73*vec2f(inv1.w),lgn.c3,lbn.c3);f74=fma(f74*vec2f(inv1.w),lgn.c4,lbn.c4);f75=fma(f75*vec2f(inv1.w),lgn.c5,lbn.c5);
  workgroupBarrier();
  { let c0 = 4u * cg; let c1 = 32u + c0; let c2 = 64u + c0;
    TA[(c0+0u)*4u+rg] = H8(vec2<f16>(f16(f00.x),f16(f10.x)),vec2<f16>(f16(f20.x),f16(f30.x)),vec2<f16>(f16(f40.x),f16(f50.x)),vec2<f16>(f16(f60.x),f16(f70.x)));
    TA[(c0+1u)*4u+rg] = H8(vec2<f16>(f16(f00.y),f16(f10.y)),vec2<f16>(f16(f20.y),f16(f30.y)),vec2<f16>(f16(f40.y),f16(f50.y)),vec2<f16>(f16(f60.y),f16(f70.y)));
    TA[(c0+2u)*4u+rg] = H8(vec2<f16>(f16(f01.x),f16(f11.x)),vec2<f16>(f16(f21.x),f16(f31.x)),vec2<f16>(f16(f41.x),f16(f51.x)),vec2<f16>(f16(f61.x),f16(f71.x)));
    TA[(c0+3u)*4u+rg] = H8(vec2<f16>(f16(f01.y),f16(f11.y)),vec2<f16>(f16(f21.y),f16(f31.y)),vec2<f16>(f16(f41.y),f16(f51.y)),vec2<f16>(f16(f61.y),f16(f71.y)));
    TA[(c1+0u)*4u+rg] = H8(vec2<f16>(f16(f02.x),f16(f12.x)),vec2<f16>(f16(f22.x),f16(f32.x)),vec2<f16>(f16(f42.x),f16(f52.x)),vec2<f16>(f16(f62.x),f16(f72.x)));
    TA[(c1+1u)*4u+rg] = H8(vec2<f16>(f16(f02.y),f16(f12.y)),vec2<f16>(f16(f22.y),f16(f32.y)),vec2<f16>(f16(f42.y),f16(f52.y)),vec2<f16>(f16(f62.y),f16(f72.y)));
    TA[(c1+2u)*4u+rg] = H8(vec2<f16>(f16(f03.x),f16(f13.x)),vec2<f16>(f16(f23.x),f16(f33.x)),vec2<f16>(f16(f43.x),f16(f53.x)),vec2<f16>(f16(f63.x),f16(f73.x)));
    TA[(c1+3u)*4u+rg] = H8(vec2<f16>(f16(f03.y),f16(f13.y)),vec2<f16>(f16(f23.y),f16(f33.y)),vec2<f16>(f16(f43.y),f16(f53.y)),vec2<f16>(f16(f63.y),f16(f73.y)));
    TA[(c2+0u)*4u+rg] = H8(vec2<f16>(f16(f04.x),f16(f14.x)),vec2<f16>(f16(f24.x),f16(f34.x)),vec2<f16>(f16(f44.x),f16(f54.x)),vec2<f16>(f16(f64.x),f16(f74.x)));
    TA[(c2+1u)*4u+rg] = H8(vec2<f16>(f16(f04.y),f16(f14.y)),vec2<f16>(f16(f24.y),f16(f34.y)),vec2<f16>(f16(f44.y),f16(f54.y)),vec2<f16>(f16(f64.y),f16(f74.y)));
    TA[(c2+2u)*4u+rg] = H8(vec2<f16>(f16(f05.x),f16(f15.x)),vec2<f16>(f16(f25.x),f16(f35.x)),vec2<f16>(f16(f45.x),f16(f55.x)),vec2<f16>(f16(f65.x),f16(f75.x)));
    TA[(c2+3u)*4u+rg] = H8(vec2<f16>(f16(f05.y),f16(f15.y)),vec2<f16>(f16(f25.y),f16(f35.y)),vec2<f16>(f16(f45.y),f16(f55.y)),vec2<f16>(f16(f65.y),f16(f75.y)));
  }
}
fn wp_ln_c_to_ta(w_ofs: u32, pb_ofs: u32, n2g_ofs: u32, n2b_ofs: u32, src_cofs: u32, dst_cofs: u32, row0: u32, count: u32, t: u32, rg: u32, cg: u32) {
  var f00=vec2f(0.0);var f01=vec2f(0.0);var f02=vec2f(0.0);var f03=vec2f(0.0);var f04=vec2f(0.0);var f05=vec2f(0.0);
  var f10=vec2f(0.0);var f11=vec2f(0.0);var f12=vec2f(0.0);var f13=vec2f(0.0);var f14=vec2f(0.0);var f15=vec2f(0.0);
  var f20=vec2f(0.0);var f21=vec2f(0.0);var f22=vec2f(0.0);var f23=vec2f(0.0);var f24=vec2f(0.0);var f25=vec2f(0.0);
  var f30=vec2f(0.0);var f31=vec2f(0.0);var f32=vec2f(0.0);var f33=vec2f(0.0);var f34=vec2f(0.0);var f35=vec2f(0.0);
  var f40=vec2f(0.0);var f41=vec2f(0.0);var f42=vec2f(0.0);var f43=vec2f(0.0);var f44=vec2f(0.0);var f45=vec2f(0.0);
  var f50=vec2f(0.0);var f51=vec2f(0.0);var f52=vec2f(0.0);var f53=vec2f(0.0);var f54=vec2f(0.0);var f55=vec2f(0.0);
  var f60=vec2f(0.0);var f61=vec2f(0.0);var f62=vec2f(0.0);var f63=vec2f(0.0);var f64=vec2f(0.0);var f65=vec2f(0.0);
  var f70=vec2f(0.0);var f71=vec2f(0.0);var f72=vec2f(0.0);var f73=vec2f(0.0);var f74=vec2f(0.0);var f75=vec2f(0.0);
  { var wb = w_ofs + cg; let wstride = 24u; let ws2 = 48u; let ws3 = 72u; let ws4 = 96u;
      var h00=vec2<f16>(0h);var h01=vec2<f16>(0h);var h02=vec2<f16>(0h);var h03=vec2<f16>(0h);var h04=vec2<f16>(0h);var h05=vec2<f16>(0h);
      var h10=vec2<f16>(0h);var h11=vec2<f16>(0h);var h12=vec2<f16>(0h);var h13=vec2<f16>(0h);var h14=vec2<f16>(0h);var h15=vec2<f16>(0h);
      var h20=vec2<f16>(0h);var h21=vec2<f16>(0h);var h22=vec2<f16>(0h);var h23=vec2<f16>(0h);var h24=vec2<f16>(0h);var h25=vec2<f16>(0h);
      var h30=vec2<f16>(0h);var h31=vec2<f16>(0h);var h32=vec2<f16>(0h);var h33=vec2<f16>(0h);var h34=vec2<f16>(0h);var h35=vec2<f16>(0h);
      var h40=vec2<f16>(0h);var h41=vec2<f16>(0h);var h42=vec2<f16>(0h);var h43=vec2<f16>(0h);var h44=vec2<f16>(0h);var h45=vec2<f16>(0h);
      var h50=vec2<f16>(0h);var h51=vec2<f16>(0h);var h52=vec2<f16>(0h);var h53=vec2<f16>(0h);var h54=vec2<f16>(0h);var h55=vec2<f16>(0h);
      var h60=vec2<f16>(0h);var h61=vec2<f16>(0h);var h62=vec2<f16>(0h);var h63=vec2<f16>(0h);var h64=vec2<f16>(0h);var h65=vec2<f16>(0h);
      var h70=vec2<f16>(0h);var h71=vec2<f16>(0h);var h72=vec2<f16>(0h);var h73=vec2<f16>(0h);var h74=vec2<f16>(0h);var h75=vec2<f16>(0h);
      for (var k = 0u; k < 24u; k += 4u) {
        let av0 = TA[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TA[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TA[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TA[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 24u; k < 48u; k += 4u) {
        let av0 = TA[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TA[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TA[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TA[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 48u; k < 72u; k += 4u) {
        let av0 = TA[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TA[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TA[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TA[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 72u; k < 96u; k += 4u) {
        let av0 = TA[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TA[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TA[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TA[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
  }
  { let b = load_w_row(pb_ofs, cg); let r = row0 + 8u * rg;
    if (r + 0u < count) { let p = src_cofs + (r + 0u) * 48u + 2u * cg; f00+=C[p]+b.c0; f01+=C[p+1u]+b.c1; f02+=C[p+16u]+b.c2; f03+=C[p+17u]+b.c3; f04+=C[p+32u]+b.c4; f05+=C[p+33u]+b.c5; } else { f00+=b.c0; f01+=b.c1; f02+=b.c2; f03+=b.c3; f04+=b.c4; f05+=b.c5; }
    if (r + 1u < count) { let p = src_cofs + (r + 1u) * 48u + 2u * cg; f10+=C[p]+b.c0; f11+=C[p+1u]+b.c1; f12+=C[p+16u]+b.c2; f13+=C[p+17u]+b.c3; f14+=C[p+32u]+b.c4; f15+=C[p+33u]+b.c5; } else { f10+=b.c0; f11+=b.c1; f12+=b.c2; f13+=b.c3; f14+=b.c4; f15+=b.c5; }
    if (r + 2u < count) { let p = src_cofs + (r + 2u) * 48u + 2u * cg; f20+=C[p]+b.c0; f21+=C[p+1u]+b.c1; f22+=C[p+16u]+b.c2; f23+=C[p+17u]+b.c3; f24+=C[p+32u]+b.c4; f25+=C[p+33u]+b.c5; } else { f20+=b.c0; f21+=b.c1; f22+=b.c2; f23+=b.c3; f24+=b.c4; f25+=b.c5; }
    if (r + 3u < count) { let p = src_cofs + (r + 3u) * 48u + 2u * cg; f30+=C[p]+b.c0; f31+=C[p+1u]+b.c1; f32+=C[p+16u]+b.c2; f33+=C[p+17u]+b.c3; f34+=C[p+32u]+b.c4; f35+=C[p+33u]+b.c5; } else { f30+=b.c0; f31+=b.c1; f32+=b.c2; f33+=b.c3; f34+=b.c4; f35+=b.c5; }
    if (r + 4u < count) { let p = src_cofs + (r + 4u) * 48u + 2u * cg; f40+=C[p]+b.c0; f41+=C[p+1u]+b.c1; f42+=C[p+16u]+b.c2; f43+=C[p+17u]+b.c3; f44+=C[p+32u]+b.c4; f45+=C[p+33u]+b.c5; } else { f40+=b.c0; f41+=b.c1; f42+=b.c2; f43+=b.c3; f44+=b.c4; f45+=b.c5; }
    if (r + 5u < count) { let p = src_cofs + (r + 5u) * 48u + 2u * cg; f50+=C[p]+b.c0; f51+=C[p+1u]+b.c1; f52+=C[p+16u]+b.c2; f53+=C[p+17u]+b.c3; f54+=C[p+32u]+b.c4; f55+=C[p+33u]+b.c5; } else { f50+=b.c0; f51+=b.c1; f52+=b.c2; f53+=b.c3; f54+=b.c4; f55+=b.c5; }
    if (r + 6u < count) { let p = src_cofs + (r + 6u) * 48u + 2u * cg; f60+=C[p]+b.c0; f61+=C[p+1u]+b.c1; f62+=C[p+16u]+b.c2; f63+=C[p+17u]+b.c3; f64+=C[p+32u]+b.c4; f65+=C[p+33u]+b.c5; } else { f60+=b.c0; f61+=b.c1; f62+=b.c2; f63+=b.c3; f64+=b.c4; f65+=b.c5; }
    if (r + 7u < count) { let p = src_cofs + (r + 7u) * 48u + 2u * cg; f70+=C[p]+b.c0; f71+=C[p+1u]+b.c1; f72+=C[p+16u]+b.c2; f73+=C[p+17u]+b.c3; f74+=C[p+32u]+b.c4; f75+=C[p+33u]+b.c5; } else { f70+=b.c0; f71+=b.c1; f72+=b.c2; f73+=b.c3; f74+=b.c4; f75+=b.c5; }
  }
  { let r = row0 + 8u * rg;
    if (r + 0u < count) { let p = dst_cofs + (r + 0u) * 48u + 2u * cg; C[p]=f00; C[p+1u]=f01; C[p+16u]=f02; C[p+17u]=f03; C[p+32u]=f04; C[p+33u]=f05; }
    if (r + 1u < count) { let p = dst_cofs + (r + 1u) * 48u + 2u * cg; C[p]=f10; C[p+1u]=f11; C[p+16u]=f12; C[p+17u]=f13; C[p+32u]=f14; C[p+33u]=f15; }
    if (r + 2u < count) { let p = dst_cofs + (r + 2u) * 48u + 2u * cg; C[p]=f20; C[p+1u]=f21; C[p+16u]=f22; C[p+17u]=f23; C[p+32u]=f24; C[p+33u]=f25; }
    if (r + 3u < count) { let p = dst_cofs + (r + 3u) * 48u + 2u * cg; C[p]=f30; C[p+1u]=f31; C[p+16u]=f32; C[p+17u]=f33; C[p+32u]=f34; C[p+33u]=f35; }
    if (r + 4u < count) { let p = dst_cofs + (r + 4u) * 48u + 2u * cg; C[p]=f40; C[p+1u]=f41; C[p+16u]=f42; C[p+17u]=f43; C[p+32u]=f44; C[p+33u]=f45; }
    if (r + 5u < count) { let p = dst_cofs + (r + 5u) * 48u + 2u * cg; C[p]=f50; C[p+1u]=f51; C[p+16u]=f52; C[p+17u]=f53; C[p+32u]=f54; C[p+33u]=f55; }
    if (r + 6u < count) { let p = dst_cofs + (r + 6u) * 48u + 2u * cg; C[p]=f60; C[p+1u]=f61; C[p+16u]=f62; C[p+17u]=f63; C[p+32u]=f64; C[p+33u]=f65; }
    if (r + 7u < count) { let p = dst_cofs + (r + 7u) * 48u + 2u * cg; C[p]=f70; C[p+1u]=f71; C[p+16u]=f72; C[p+17u]=f73; C[p+32u]=f74; C[p+33u]=f75; }
  }
  let rs_0 = (f00+f01+f02+f03+f04+f05);
  let rs_1 = (f10+f11+f12+f13+f14+f15);
  let rs_2 = (f20+f21+f22+f23+f24+f25);
  let rs_3 = (f30+f31+f32+f33+f34+f35);
  let rs_4 = (f40+f41+f42+f43+f44+f45);
  let rs_5 = (f50+f51+f52+f53+f54+f55);
  let rs_6 = (f60+f61+f62+f63+f64+f65);
  let rs_7 = (f70+f71+f72+f73+f74+f75);
  let m0 = rowsum8(vec4f(rs_0.x+rs_0.y, rs_1.x+rs_1.y, rs_2.x+rs_2.y, rs_3.x+rs_3.y), t) * (1.0 / 96.0);
  let m1 = rowsum8(vec4f(rs_4.x+rs_4.y, rs_5.x+rs_5.y, rs_6.x+rs_6.y, rs_7.x+rs_7.y), t) * (1.0 / 96.0);
  f00-=vec2f(m0.x);f01-=vec2f(m0.x);f02-=vec2f(m0.x);f03-=vec2f(m0.x);f04-=vec2f(m0.x);f05-=vec2f(m0.x);
  f10-=vec2f(m0.y);f11-=vec2f(m0.y);f12-=vec2f(m0.y);f13-=vec2f(m0.y);f14-=vec2f(m0.y);f15-=vec2f(m0.y);
  f20-=vec2f(m0.z);f21-=vec2f(m0.z);f22-=vec2f(m0.z);f23-=vec2f(m0.z);f24-=vec2f(m0.z);f25-=vec2f(m0.z);
  f30-=vec2f(m0.w);f31-=vec2f(m0.w);f32-=vec2f(m0.w);f33-=vec2f(m0.w);f34-=vec2f(m0.w);f35-=vec2f(m0.w);
  f40-=vec2f(m1.x);f41-=vec2f(m1.x);f42-=vec2f(m1.x);f43-=vec2f(m1.x);f44-=vec2f(m1.x);f45-=vec2f(m1.x);
  f50-=vec2f(m1.y);f51-=vec2f(m1.y);f52-=vec2f(m1.y);f53-=vec2f(m1.y);f54-=vec2f(m1.y);f55-=vec2f(m1.y);
  f60-=vec2f(m1.z);f61-=vec2f(m1.z);f62-=vec2f(m1.z);f63-=vec2f(m1.z);f64-=vec2f(m1.z);f65-=vec2f(m1.z);
  f70-=vec2f(m1.w);f71-=vec2f(m1.w);f72-=vec2f(m1.w);f73-=vec2f(m1.w);f74-=vec2f(m1.w);f75-=vec2f(m1.w);
  let q_0 = dot(f00,f00)+dot(f01,f01)+dot(f02,f02)+dot(f03,f03)+dot(f04,f04)+dot(f05,f05);
  let q_1 = dot(f10,f10)+dot(f11,f11)+dot(f12,f12)+dot(f13,f13)+dot(f14,f14)+dot(f15,f15);
  let q_2 = dot(f20,f20)+dot(f21,f21)+dot(f22,f22)+dot(f23,f23)+dot(f24,f24)+dot(f25,f25);
  let q_3 = dot(f30,f30)+dot(f31,f31)+dot(f32,f32)+dot(f33,f33)+dot(f34,f34)+dot(f35,f35);
  let q_4 = dot(f40,f40)+dot(f41,f41)+dot(f42,f42)+dot(f43,f43)+dot(f44,f44)+dot(f45,f45);
  let q_5 = dot(f50,f50)+dot(f51,f51)+dot(f52,f52)+dot(f53,f53)+dot(f54,f54)+dot(f55,f55);
  let q_6 = dot(f60,f60)+dot(f61,f61)+dot(f62,f62)+dot(f63,f63)+dot(f64,f64)+dot(f65,f65);
  let q_7 = dot(f70,f70)+dot(f71,f71)+dot(f72,f72)+dot(f73,f73)+dot(f74,f74)+dot(f75,f75);
  let inv0 = inverseSqrt(rowsum8(vec4f(q_0, q_1, q_2, q_3), t) * (1.0 / 96.0) + vec4f(1e-5));
  let inv1 = inverseSqrt(rowsum8(vec4f(q_4, q_5, q_6, q_7), t) * (1.0 / 96.0) + vec4f(1e-5));
  let lgn = load_w_row(n2g_ofs, cg); let lbn = load_w_row(n2b_ofs, cg);
  f00=fma(f00*vec2f(inv0.x),lgn.c0,lbn.c0);f01=fma(f01*vec2f(inv0.x),lgn.c1,lbn.c1);f02=fma(f02*vec2f(inv0.x),lgn.c2,lbn.c2);f03=fma(f03*vec2f(inv0.x),lgn.c3,lbn.c3);f04=fma(f04*vec2f(inv0.x),lgn.c4,lbn.c4);f05=fma(f05*vec2f(inv0.x),lgn.c5,lbn.c5);
  f10=fma(f10*vec2f(inv0.y),lgn.c0,lbn.c0);f11=fma(f11*vec2f(inv0.y),lgn.c1,lbn.c1);f12=fma(f12*vec2f(inv0.y),lgn.c2,lbn.c2);f13=fma(f13*vec2f(inv0.y),lgn.c3,lbn.c3);f14=fma(f14*vec2f(inv0.y),lgn.c4,lbn.c4);f15=fma(f15*vec2f(inv0.y),lgn.c5,lbn.c5);
  f20=fma(f20*vec2f(inv0.z),lgn.c0,lbn.c0);f21=fma(f21*vec2f(inv0.z),lgn.c1,lbn.c1);f22=fma(f22*vec2f(inv0.z),lgn.c2,lbn.c2);f23=fma(f23*vec2f(inv0.z),lgn.c3,lbn.c3);f24=fma(f24*vec2f(inv0.z),lgn.c4,lbn.c4);f25=fma(f25*vec2f(inv0.z),lgn.c5,lbn.c5);
  f30=fma(f30*vec2f(inv0.w),lgn.c0,lbn.c0);f31=fma(f31*vec2f(inv0.w),lgn.c1,lbn.c1);f32=fma(f32*vec2f(inv0.w),lgn.c2,lbn.c2);f33=fma(f33*vec2f(inv0.w),lgn.c3,lbn.c3);f34=fma(f34*vec2f(inv0.w),lgn.c4,lbn.c4);f35=fma(f35*vec2f(inv0.w),lgn.c5,lbn.c5);
  f40=fma(f40*vec2f(inv1.x),lgn.c0,lbn.c0);f41=fma(f41*vec2f(inv1.x),lgn.c1,lbn.c1);f42=fma(f42*vec2f(inv1.x),lgn.c2,lbn.c2);f43=fma(f43*vec2f(inv1.x),lgn.c3,lbn.c3);f44=fma(f44*vec2f(inv1.x),lgn.c4,lbn.c4);f45=fma(f45*vec2f(inv1.x),lgn.c5,lbn.c5);
  f50=fma(f50*vec2f(inv1.y),lgn.c0,lbn.c0);f51=fma(f51*vec2f(inv1.y),lgn.c1,lbn.c1);f52=fma(f52*vec2f(inv1.y),lgn.c2,lbn.c2);f53=fma(f53*vec2f(inv1.y),lgn.c3,lbn.c3);f54=fma(f54*vec2f(inv1.y),lgn.c4,lbn.c4);f55=fma(f55*vec2f(inv1.y),lgn.c5,lbn.c5);
  f60=fma(f60*vec2f(inv1.z),lgn.c0,lbn.c0);f61=fma(f61*vec2f(inv1.z),lgn.c1,lbn.c1);f62=fma(f62*vec2f(inv1.z),lgn.c2,lbn.c2);f63=fma(f63*vec2f(inv1.z),lgn.c3,lbn.c3);f64=fma(f64*vec2f(inv1.z),lgn.c4,lbn.c4);f65=fma(f65*vec2f(inv1.z),lgn.c5,lbn.c5);
  f70=fma(f70*vec2f(inv1.w),lgn.c0,lbn.c0);f71=fma(f71*vec2f(inv1.w),lgn.c1,lbn.c1);f72=fma(f72*vec2f(inv1.w),lgn.c2,lbn.c2);f73=fma(f73*vec2f(inv1.w),lgn.c3,lbn.c3);f74=fma(f74*vec2f(inv1.w),lgn.c4,lbn.c4);f75=fma(f75*vec2f(inv1.w),lgn.c5,lbn.c5);
  workgroupBarrier();
  { let c0 = 4u * cg; let c1 = 32u + c0; let c2 = 64u + c0;
    TA[(c0+0u)*4u+rg] = H8(vec2<f16>(f16(f00.x),f16(f10.x)),vec2<f16>(f16(f20.x),f16(f30.x)),vec2<f16>(f16(f40.x),f16(f50.x)),vec2<f16>(f16(f60.x),f16(f70.x)));
    TA[(c0+1u)*4u+rg] = H8(vec2<f16>(f16(f00.y),f16(f10.y)),vec2<f16>(f16(f20.y),f16(f30.y)),vec2<f16>(f16(f40.y),f16(f50.y)),vec2<f16>(f16(f60.y),f16(f70.y)));
    TA[(c0+2u)*4u+rg] = H8(vec2<f16>(f16(f01.x),f16(f11.x)),vec2<f16>(f16(f21.x),f16(f31.x)),vec2<f16>(f16(f41.x),f16(f51.x)),vec2<f16>(f16(f61.x),f16(f71.x)));
    TA[(c0+3u)*4u+rg] = H8(vec2<f16>(f16(f01.y),f16(f11.y)),vec2<f16>(f16(f21.y),f16(f31.y)),vec2<f16>(f16(f41.y),f16(f51.y)),vec2<f16>(f16(f61.y),f16(f71.y)));
    TA[(c1+0u)*4u+rg] = H8(vec2<f16>(f16(f02.x),f16(f12.x)),vec2<f16>(f16(f22.x),f16(f32.x)),vec2<f16>(f16(f42.x),f16(f52.x)),vec2<f16>(f16(f62.x),f16(f72.x)));
    TA[(c1+1u)*4u+rg] = H8(vec2<f16>(f16(f02.y),f16(f12.y)),vec2<f16>(f16(f22.y),f16(f32.y)),vec2<f16>(f16(f42.y),f16(f52.y)),vec2<f16>(f16(f62.y),f16(f72.y)));
    TA[(c1+2u)*4u+rg] = H8(vec2<f16>(f16(f03.x),f16(f13.x)),vec2<f16>(f16(f23.x),f16(f33.x)),vec2<f16>(f16(f43.x),f16(f53.x)),vec2<f16>(f16(f63.x),f16(f73.x)));
    TA[(c1+3u)*4u+rg] = H8(vec2<f16>(f16(f03.y),f16(f13.y)),vec2<f16>(f16(f23.y),f16(f33.y)),vec2<f16>(f16(f43.y),f16(f53.y)),vec2<f16>(f16(f63.y),f16(f73.y)));
    TA[(c2+0u)*4u+rg] = H8(vec2<f16>(f16(f04.x),f16(f14.x)),vec2<f16>(f16(f24.x),f16(f34.x)),vec2<f16>(f16(f44.x),f16(f54.x)),vec2<f16>(f16(f64.x),f16(f74.x)));
    TA[(c2+1u)*4u+rg] = H8(vec2<f16>(f16(f04.y),f16(f14.y)),vec2<f16>(f16(f24.y),f16(f34.y)),vec2<f16>(f16(f44.y),f16(f54.y)),vec2<f16>(f16(f64.y),f16(f74.y)));
    TA[(c2+2u)*4u+rg] = H8(vec2<f16>(f16(f05.x),f16(f15.x)),vec2<f16>(f16(f25.x),f16(f35.x)),vec2<f16>(f16(f45.x),f16(f55.x)),vec2<f16>(f16(f65.x),f16(f75.x)));
    TA[(c2+3u)*4u+rg] = H8(vec2<f16>(f16(f05.y),f16(f15.y)),vec2<f16>(f16(f25.y),f16(f35.y)),vec2<f16>(f16(f45.y),f16(f55.y)),vec2<f16>(f16(f65.y),f16(f75.y)));
  }
}
fn back_c_store(w_ofs: u32, b_ofs: u32, dst_cofs: u32, row0: u32, count: u32, rg: u32, cg: u32) {
  var f00=vec2f(0.0);var f01=vec2f(0.0);var f02=vec2f(0.0);var f03=vec2f(0.0);var f04=vec2f(0.0);var f05=vec2f(0.0);
  var f10=vec2f(0.0);var f11=vec2f(0.0);var f12=vec2f(0.0);var f13=vec2f(0.0);var f14=vec2f(0.0);var f15=vec2f(0.0);
  var f20=vec2f(0.0);var f21=vec2f(0.0);var f22=vec2f(0.0);var f23=vec2f(0.0);var f24=vec2f(0.0);var f25=vec2f(0.0);
  var f30=vec2f(0.0);var f31=vec2f(0.0);var f32=vec2f(0.0);var f33=vec2f(0.0);var f34=vec2f(0.0);var f35=vec2f(0.0);
  var f40=vec2f(0.0);var f41=vec2f(0.0);var f42=vec2f(0.0);var f43=vec2f(0.0);var f44=vec2f(0.0);var f45=vec2f(0.0);
  var f50=vec2f(0.0);var f51=vec2f(0.0);var f52=vec2f(0.0);var f53=vec2f(0.0);var f54=vec2f(0.0);var f55=vec2f(0.0);
  var f60=vec2f(0.0);var f61=vec2f(0.0);var f62=vec2f(0.0);var f63=vec2f(0.0);var f64=vec2f(0.0);var f65=vec2f(0.0);
  var f70=vec2f(0.0);var f71=vec2f(0.0);var f72=vec2f(0.0);var f73=vec2f(0.0);var f74=vec2f(0.0);var f75=vec2f(0.0);
  { var wb = w_ofs + cg; let wstride = 24u; let ws2 = 48u; let ws3 = 72u; let ws4 = 96u;
      var h00=vec2<f16>(0h);var h01=vec2<f16>(0h);var h02=vec2<f16>(0h);var h03=vec2<f16>(0h);var h04=vec2<f16>(0h);var h05=vec2<f16>(0h);
      var h10=vec2<f16>(0h);var h11=vec2<f16>(0h);var h12=vec2<f16>(0h);var h13=vec2<f16>(0h);var h14=vec2<f16>(0h);var h15=vec2<f16>(0h);
      var h20=vec2<f16>(0h);var h21=vec2<f16>(0h);var h22=vec2<f16>(0h);var h23=vec2<f16>(0h);var h24=vec2<f16>(0h);var h25=vec2<f16>(0h);
      var h30=vec2<f16>(0h);var h31=vec2<f16>(0h);var h32=vec2<f16>(0h);var h33=vec2<f16>(0h);var h34=vec2<f16>(0h);var h35=vec2<f16>(0h);
      var h40=vec2<f16>(0h);var h41=vec2<f16>(0h);var h42=vec2<f16>(0h);var h43=vec2<f16>(0h);var h44=vec2<f16>(0h);var h45=vec2<f16>(0h);
      var h50=vec2<f16>(0h);var h51=vec2<f16>(0h);var h52=vec2<f16>(0h);var h53=vec2<f16>(0h);var h54=vec2<f16>(0h);var h55=vec2<f16>(0h);
      var h60=vec2<f16>(0h);var h61=vec2<f16>(0h);var h62=vec2<f16>(0h);var h63=vec2<f16>(0h);var h64=vec2<f16>(0h);var h65=vec2<f16>(0h);
      var h70=vec2<f16>(0h);var h71=vec2<f16>(0h);var h72=vec2<f16>(0h);var h73=vec2<f16>(0h);var h74=vec2<f16>(0h);var h75=vec2<f16>(0h);
      for (var k = 0u; k < 24u; k += 4u) {
        let av0 = TA[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TA[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TA[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TA[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 24u; k < 48u; k += 4u) {
        let av0 = TA[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TA[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TA[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TA[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 48u; k < 72u; k += 4u) {
        let av0 = TA[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TA[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TA[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TA[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 72u; k < 96u; k += 4u) {
        let av0 = TA[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TA[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TA[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TA[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
  }
  { let b = load_w_row(b_ofs, cg);
    f00+=b.c0;f01+=b.c1;f02+=b.c2;f03+=b.c3;f04+=b.c4;f05+=b.c5;
    f10+=b.c0;f11+=b.c1;f12+=b.c2;f13+=b.c3;f14+=b.c4;f15+=b.c5;
    f20+=b.c0;f21+=b.c1;f22+=b.c2;f23+=b.c3;f24+=b.c4;f25+=b.c5;
    f30+=b.c0;f31+=b.c1;f32+=b.c2;f33+=b.c3;f34+=b.c4;f35+=b.c5;
    f40+=b.c0;f41+=b.c1;f42+=b.c2;f43+=b.c3;f44+=b.c4;f45+=b.c5;
    f50+=b.c0;f51+=b.c1;f52+=b.c2;f53+=b.c3;f54+=b.c4;f55+=b.c5;
    f60+=b.c0;f61+=b.c1;f62+=b.c2;f63+=b.c3;f64+=b.c4;f65+=b.c5;
    f70+=b.c0;f71+=b.c1;f72+=b.c2;f73+=b.c3;f74+=b.c4;f75+=b.c5;
  }
  { let r = row0 + 8u * rg;
    if (r + 0u < count) { let p = dst_cofs + (r + 0u) * 48u + 2u * cg; C[p]=f00; C[p+1u]=f01; C[p+16u]=f02; C[p+17u]=f03; C[p+32u]=f04; C[p+33u]=f05; }
    if (r + 1u < count) { let p = dst_cofs + (r + 1u) * 48u + 2u * cg; C[p]=f10; C[p+1u]=f11; C[p+16u]=f12; C[p+17u]=f13; C[p+32u]=f14; C[p+33u]=f15; }
    if (r + 2u < count) { let p = dst_cofs + (r + 2u) * 48u + 2u * cg; C[p]=f20; C[p+1u]=f21; C[p+16u]=f22; C[p+17u]=f23; C[p+32u]=f24; C[p+33u]=f25; }
    if (r + 3u < count) { let p = dst_cofs + (r + 3u) * 48u + 2u * cg; C[p]=f30; C[p+1u]=f31; C[p+16u]=f32; C[p+17u]=f33; C[p+32u]=f34; C[p+33u]=f35; }
    if (r + 4u < count) { let p = dst_cofs + (r + 4u) * 48u + 2u * cg; C[p]=f40; C[p+1u]=f41; C[p+16u]=f42; C[p+17u]=f43; C[p+32u]=f44; C[p+33u]=f45; }
    if (r + 5u < count) { let p = dst_cofs + (r + 5u) * 48u + 2u * cg; C[p]=f50; C[p+1u]=f51; C[p+16u]=f52; C[p+17u]=f53; C[p+32u]=f54; C[p+33u]=f55; }
    if (r + 6u < count) { let p = dst_cofs + (r + 6u) * 48u + 2u * cg; C[p]=f60; C[p+1u]=f61; C[p+16u]=f62; C[p+17u]=f63; C[p+32u]=f64; C[p+33u]=f65; }
    if (r + 7u < count) { let p = dst_cofs + (r + 7u) * 48u + 2u * cg; C[p]=f70; C[p+1u]=f71; C[p+16u]=f72; C[p+17u]=f73; C[p+32u]=f74; C[p+33u]=f75; }
  }
}
fn block_mlp_store_x(b: u32, xofs: u32, row0: u32, count: u32, rg: u32, cg: u32) {
  let o1 = U.blk[3u * b + 1u]; let o2 = U.blk[3u * b + 2u];
  var f00=vec2f(0.0);var f01=vec2f(0.0);var f02=vec2f(0.0);var f03=vec2f(0.0);var f04=vec2f(0.0);var f05=vec2f(0.0);
  var f10=vec2f(0.0);var f11=vec2f(0.0);var f12=vec2f(0.0);var f13=vec2f(0.0);var f14=vec2f(0.0);var f15=vec2f(0.0);
  var f20=vec2f(0.0);var f21=vec2f(0.0);var f22=vec2f(0.0);var f23=vec2f(0.0);var f24=vec2f(0.0);var f25=vec2f(0.0);
  var f30=vec2f(0.0);var f31=vec2f(0.0);var f32=vec2f(0.0);var f33=vec2f(0.0);var f34=vec2f(0.0);var f35=vec2f(0.0);
  var f40=vec2f(0.0);var f41=vec2f(0.0);var f42=vec2f(0.0);var f43=vec2f(0.0);var f44=vec2f(0.0);var f45=vec2f(0.0);
  var f50=vec2f(0.0);var f51=vec2f(0.0);var f52=vec2f(0.0);var f53=vec2f(0.0);var f54=vec2f(0.0);var f55=vec2f(0.0);
  var f60=vec2f(0.0);var f61=vec2f(0.0);var f62=vec2f(0.0);var f63=vec2f(0.0);var f64=vec2f(0.0);var f65=vec2f(0.0);
  var f70=vec2f(0.0);var f71=vec2f(0.0);var f72=vec2f(0.0);var f73=vec2f(0.0);var f74=vec2f(0.0);var f75=vec2f(0.0);
  let w1_base = o1.z >> 1u; let w2_base = o2.x >> 1u;
  for (var c = 0u; c < 4u; c++) {
    let hc = mm_TA(w1_base + 24u * c, 96u, rg, cg);
    workgroupBarrier();
    put_TH_gelu(hc, o1.w + 48u * c, rg, cg);
    workgroupBarrier();
    {
      var wb = w2_base + 96u * 24u * c + cg; let wstride = 24u; let ws2 = 48u; let ws3 = 72u; let ws4 = 96u;
      var h00=vec2<f16>(0h);var h01=vec2<f16>(0h);var h02=vec2<f16>(0h);var h03=vec2<f16>(0h);var h04=vec2<f16>(0h);var h05=vec2<f16>(0h);
      var h10=vec2<f16>(0h);var h11=vec2<f16>(0h);var h12=vec2<f16>(0h);var h13=vec2<f16>(0h);var h14=vec2<f16>(0h);var h15=vec2<f16>(0h);
      var h20=vec2<f16>(0h);var h21=vec2<f16>(0h);var h22=vec2<f16>(0h);var h23=vec2<f16>(0h);var h24=vec2<f16>(0h);var h25=vec2<f16>(0h);
      var h30=vec2<f16>(0h);var h31=vec2<f16>(0h);var h32=vec2<f16>(0h);var h33=vec2<f16>(0h);var h34=vec2<f16>(0h);var h35=vec2<f16>(0h);
      var h40=vec2<f16>(0h);var h41=vec2<f16>(0h);var h42=vec2<f16>(0h);var h43=vec2<f16>(0h);var h44=vec2<f16>(0h);var h45=vec2<f16>(0h);
      var h50=vec2<f16>(0h);var h51=vec2<f16>(0h);var h52=vec2<f16>(0h);var h53=vec2<f16>(0h);var h54=vec2<f16>(0h);var h55=vec2<f16>(0h);
      var h60=vec2<f16>(0h);var h61=vec2<f16>(0h);var h62=vec2<f16>(0h);var h63=vec2<f16>(0h);var h64=vec2<f16>(0h);var h65=vec2<f16>(0h);
      var h70=vec2<f16>(0h);var h71=vec2<f16>(0h);var h72=vec2<f16>(0h);var h73=vec2<f16>(0h);var h74=vec2<f16>(0h);var h75=vec2<f16>(0h);
      for (var k = 0u; k < 24u; k += 4u) {
        let av0 = TH[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TH[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TH[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TH[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 24u; k < 48u; k += 4u) {
        let av0 = TH[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TH[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TH[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TH[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 48u; k < 72u; k += 4u) {
        let av0 = TH[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TH[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TH[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TH[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 72u; k < 96u; k += 4u) {
        let av0 = TH[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TH[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TH[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TH[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
    }
    workgroupBarrier();
  }
  { let b = load_w_row(o2.y, cg); let r = row0 + 8u * rg;
    if (r + 0u < count) { let p = xofs + (r + 0u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f00+=v0.xy+b.c0; f01+=v0.zw+b.c1; f02+=v1.xy+b.c2; f03+=v1.zw+b.c3; f04+=v2.xy+b.c4; f05+=v2.zw+b.c5; } else { f00+=b.c0; f01+=b.c1; f02+=b.c2; f03+=b.c3; f04+=b.c4; f05+=b.c5; }
    if (r + 1u < count) { let p = xofs + (r + 1u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f10+=v0.xy+b.c0; f11+=v0.zw+b.c1; f12+=v1.xy+b.c2; f13+=v1.zw+b.c3; f14+=v2.xy+b.c4; f15+=v2.zw+b.c5; } else { f10+=b.c0; f11+=b.c1; f12+=b.c2; f13+=b.c3; f14+=b.c4; f15+=b.c5; }
    if (r + 2u < count) { let p = xofs + (r + 2u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f20+=v0.xy+b.c0; f21+=v0.zw+b.c1; f22+=v1.xy+b.c2; f23+=v1.zw+b.c3; f24+=v2.xy+b.c4; f25+=v2.zw+b.c5; } else { f20+=b.c0; f21+=b.c1; f22+=b.c2; f23+=b.c3; f24+=b.c4; f25+=b.c5; }
    if (r + 3u < count) { let p = xofs + (r + 3u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f30+=v0.xy+b.c0; f31+=v0.zw+b.c1; f32+=v1.xy+b.c2; f33+=v1.zw+b.c3; f34+=v2.xy+b.c4; f35+=v2.zw+b.c5; } else { f30+=b.c0; f31+=b.c1; f32+=b.c2; f33+=b.c3; f34+=b.c4; f35+=b.c5; }
    if (r + 4u < count) { let p = xofs + (r + 4u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f40+=v0.xy+b.c0; f41+=v0.zw+b.c1; f42+=v1.xy+b.c2; f43+=v1.zw+b.c3; f44+=v2.xy+b.c4; f45+=v2.zw+b.c5; } else { f40+=b.c0; f41+=b.c1; f42+=b.c2; f43+=b.c3; f44+=b.c4; f45+=b.c5; }
    if (r + 5u < count) { let p = xofs + (r + 5u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f50+=v0.xy+b.c0; f51+=v0.zw+b.c1; f52+=v1.xy+b.c2; f53+=v1.zw+b.c3; f54+=v2.xy+b.c4; f55+=v2.zw+b.c5; } else { f50+=b.c0; f51+=b.c1; f52+=b.c2; f53+=b.c3; f54+=b.c4; f55+=b.c5; }
    if (r + 6u < count) { let p = xofs + (r + 6u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f60+=v0.xy+b.c0; f61+=v0.zw+b.c1; f62+=v1.xy+b.c2; f63+=v1.zw+b.c3; f64+=v2.xy+b.c4; f65+=v2.zw+b.c5; } else { f60+=b.c0; f61+=b.c1; f62+=b.c2; f63+=b.c3; f64+=b.c4; f65+=b.c5; }
    if (r + 7u < count) { let p = xofs + (r + 7u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f70+=v0.xy+b.c0; f71+=v0.zw+b.c1; f72+=v1.xy+b.c2; f73+=v1.zw+b.c3; f74+=v2.xy+b.c4; f75+=v2.zw+b.c5; } else { f70+=b.c0; f71+=b.c1; f72+=b.c2; f73+=b.c3; f74+=b.c4; f75+=b.c5; }
  }
  { let r = row0 + 8u * rg;
    if (r + 0u < count) { let p = xofs + (r + 0u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f00),vec2<f16>(f01)); X[p+8u]=vec4<f16>(vec2<f16>(f02),vec2<f16>(f03)); X[p+16u]=vec4<f16>(vec2<f16>(f04),vec2<f16>(f05)); }
    if (r + 1u < count) { let p = xofs + (r + 1u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f10),vec2<f16>(f11)); X[p+8u]=vec4<f16>(vec2<f16>(f12),vec2<f16>(f13)); X[p+16u]=vec4<f16>(vec2<f16>(f14),vec2<f16>(f15)); }
    if (r + 2u < count) { let p = xofs + (r + 2u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f20),vec2<f16>(f21)); X[p+8u]=vec4<f16>(vec2<f16>(f22),vec2<f16>(f23)); X[p+16u]=vec4<f16>(vec2<f16>(f24),vec2<f16>(f25)); }
    if (r + 3u < count) { let p = xofs + (r + 3u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f30),vec2<f16>(f31)); X[p+8u]=vec4<f16>(vec2<f16>(f32),vec2<f16>(f33)); X[p+16u]=vec4<f16>(vec2<f16>(f34),vec2<f16>(f35)); }
    if (r + 4u < count) { let p = xofs + (r + 4u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f40),vec2<f16>(f41)); X[p+8u]=vec4<f16>(vec2<f16>(f42),vec2<f16>(f43)); X[p+16u]=vec4<f16>(vec2<f16>(f44),vec2<f16>(f45)); }
    if (r + 5u < count) { let p = xofs + (r + 5u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f50),vec2<f16>(f51)); X[p+8u]=vec4<f16>(vec2<f16>(f52),vec2<f16>(f53)); X[p+16u]=vec4<f16>(vec2<f16>(f54),vec2<f16>(f55)); }
    if (r + 6u < count) { let p = xofs + (r + 6u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f60),vec2<f16>(f61)); X[p+8u]=vec4<f16>(vec2<f16>(f62),vec2<f16>(f63)); X[p+16u]=vec4<f16>(vec2<f16>(f64),vec2<f16>(f65)); }
    if (r + 7u < count) { let p = xofs + (r + 7u) * RW + cg; X[p]=vec4<f16>(vec2<f16>(f70),vec2<f16>(f71)); X[p+8u]=vec4<f16>(vec2<f16>(f72),vec2<f16>(f73)); X[p+16u]=vec4<f16>(vec2<f16>(f74),vec2<f16>(f75)); }
  }
}
fn block_mlp_put_ta_c(b: u32, cofs: u32, row0: u32, count: u32, rg: u32, cg: u32) {
  let o1 = U.blk[3u * b + 1u]; let o2 = U.blk[3u * b + 2u];
  var f00=vec2f(0.0);var f01=vec2f(0.0);var f02=vec2f(0.0);var f03=vec2f(0.0);var f04=vec2f(0.0);var f05=vec2f(0.0);
  var f10=vec2f(0.0);var f11=vec2f(0.0);var f12=vec2f(0.0);var f13=vec2f(0.0);var f14=vec2f(0.0);var f15=vec2f(0.0);
  var f20=vec2f(0.0);var f21=vec2f(0.0);var f22=vec2f(0.0);var f23=vec2f(0.0);var f24=vec2f(0.0);var f25=vec2f(0.0);
  var f30=vec2f(0.0);var f31=vec2f(0.0);var f32=vec2f(0.0);var f33=vec2f(0.0);var f34=vec2f(0.0);var f35=vec2f(0.0);
  var f40=vec2f(0.0);var f41=vec2f(0.0);var f42=vec2f(0.0);var f43=vec2f(0.0);var f44=vec2f(0.0);var f45=vec2f(0.0);
  var f50=vec2f(0.0);var f51=vec2f(0.0);var f52=vec2f(0.0);var f53=vec2f(0.0);var f54=vec2f(0.0);var f55=vec2f(0.0);
  var f60=vec2f(0.0);var f61=vec2f(0.0);var f62=vec2f(0.0);var f63=vec2f(0.0);var f64=vec2f(0.0);var f65=vec2f(0.0);
  var f70=vec2f(0.0);var f71=vec2f(0.0);var f72=vec2f(0.0);var f73=vec2f(0.0);var f74=vec2f(0.0);var f75=vec2f(0.0);
  let w1_base = o1.z >> 1u; let w2_base = o2.x >> 1u;
  for (var c = 0u; c < 4u; c++) {
    let hc = mm_TA(w1_base + 24u * c, 96u, rg, cg);
    workgroupBarrier();
    put_TH_gelu(hc, o1.w + 48u * c, rg, cg);
    workgroupBarrier();
    {
      var wb = w2_base + 96u * 24u * c + cg; let wstride = 24u; let ws2 = 48u; let ws3 = 72u; let ws4 = 96u;
      var h00=vec2<f16>(0h);var h01=vec2<f16>(0h);var h02=vec2<f16>(0h);var h03=vec2<f16>(0h);var h04=vec2<f16>(0h);var h05=vec2<f16>(0h);
      var h10=vec2<f16>(0h);var h11=vec2<f16>(0h);var h12=vec2<f16>(0h);var h13=vec2<f16>(0h);var h14=vec2<f16>(0h);var h15=vec2<f16>(0h);
      var h20=vec2<f16>(0h);var h21=vec2<f16>(0h);var h22=vec2<f16>(0h);var h23=vec2<f16>(0h);var h24=vec2<f16>(0h);var h25=vec2<f16>(0h);
      var h30=vec2<f16>(0h);var h31=vec2<f16>(0h);var h32=vec2<f16>(0h);var h33=vec2<f16>(0h);var h34=vec2<f16>(0h);var h35=vec2<f16>(0h);
      var h40=vec2<f16>(0h);var h41=vec2<f16>(0h);var h42=vec2<f16>(0h);var h43=vec2<f16>(0h);var h44=vec2<f16>(0h);var h45=vec2<f16>(0h);
      var h50=vec2<f16>(0h);var h51=vec2<f16>(0h);var h52=vec2<f16>(0h);var h53=vec2<f16>(0h);var h54=vec2<f16>(0h);var h55=vec2<f16>(0h);
      var h60=vec2<f16>(0h);var h61=vec2<f16>(0h);var h62=vec2<f16>(0h);var h63=vec2<f16>(0h);var h64=vec2<f16>(0h);var h65=vec2<f16>(0h);
      var h70=vec2<f16>(0h);var h71=vec2<f16>(0h);var h72=vec2<f16>(0h);var h73=vec2<f16>(0h);var h74=vec2<f16>(0h);var h75=vec2<f16>(0h);
      for (var k = 0u; k < 24u; k += 4u) {
        let av0 = TH[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TH[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TH[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TH[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 24u; k < 48u; k += 4u) {
        let av0 = TH[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TH[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TH[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TH[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 48u; k < 72u; k += 4u) {
        let av0 = TH[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TH[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TH[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TH[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 72u; k < 96u; k += 4u) {
        let av0 = TH[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TH[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TH[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TH[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
    }
    workgroupBarrier();
  }
  { let b = load_w_row(o2.y, cg); let r = row0 + 8u * rg;
    if (r + 0u < count) { let p = cofs + (r + 0u) * 48u + 2u * cg; f00+=C[p]+b.c0; f01+=C[p+1u]+b.c1; f02+=C[p+16u]+b.c2; f03+=C[p+17u]+b.c3; f04+=C[p+32u]+b.c4; f05+=C[p+33u]+b.c5; } else { f00+=b.c0; f01+=b.c1; f02+=b.c2; f03+=b.c3; f04+=b.c4; f05+=b.c5; }
    if (r + 1u < count) { let p = cofs + (r + 1u) * 48u + 2u * cg; f10+=C[p]+b.c0; f11+=C[p+1u]+b.c1; f12+=C[p+16u]+b.c2; f13+=C[p+17u]+b.c3; f14+=C[p+32u]+b.c4; f15+=C[p+33u]+b.c5; } else { f10+=b.c0; f11+=b.c1; f12+=b.c2; f13+=b.c3; f14+=b.c4; f15+=b.c5; }
    if (r + 2u < count) { let p = cofs + (r + 2u) * 48u + 2u * cg; f20+=C[p]+b.c0; f21+=C[p+1u]+b.c1; f22+=C[p+16u]+b.c2; f23+=C[p+17u]+b.c3; f24+=C[p+32u]+b.c4; f25+=C[p+33u]+b.c5; } else { f20+=b.c0; f21+=b.c1; f22+=b.c2; f23+=b.c3; f24+=b.c4; f25+=b.c5; }
    if (r + 3u < count) { let p = cofs + (r + 3u) * 48u + 2u * cg; f30+=C[p]+b.c0; f31+=C[p+1u]+b.c1; f32+=C[p+16u]+b.c2; f33+=C[p+17u]+b.c3; f34+=C[p+32u]+b.c4; f35+=C[p+33u]+b.c5; } else { f30+=b.c0; f31+=b.c1; f32+=b.c2; f33+=b.c3; f34+=b.c4; f35+=b.c5; }
    if (r + 4u < count) { let p = cofs + (r + 4u) * 48u + 2u * cg; f40+=C[p]+b.c0; f41+=C[p+1u]+b.c1; f42+=C[p+16u]+b.c2; f43+=C[p+17u]+b.c3; f44+=C[p+32u]+b.c4; f45+=C[p+33u]+b.c5; } else { f40+=b.c0; f41+=b.c1; f42+=b.c2; f43+=b.c3; f44+=b.c4; f45+=b.c5; }
    if (r + 5u < count) { let p = cofs + (r + 5u) * 48u + 2u * cg; f50+=C[p]+b.c0; f51+=C[p+1u]+b.c1; f52+=C[p+16u]+b.c2; f53+=C[p+17u]+b.c3; f54+=C[p+32u]+b.c4; f55+=C[p+33u]+b.c5; } else { f50+=b.c0; f51+=b.c1; f52+=b.c2; f53+=b.c3; f54+=b.c4; f55+=b.c5; }
    if (r + 6u < count) { let p = cofs + (r + 6u) * 48u + 2u * cg; f60+=C[p]+b.c0; f61+=C[p+1u]+b.c1; f62+=C[p+16u]+b.c2; f63+=C[p+17u]+b.c3; f64+=C[p+32u]+b.c4; f65+=C[p+33u]+b.c5; } else { f60+=b.c0; f61+=b.c1; f62+=b.c2; f63+=b.c3; f64+=b.c4; f65+=b.c5; }
    if (r + 7u < count) { let p = cofs + (r + 7u) * 48u + 2u * cg; f70+=C[p]+b.c0; f71+=C[p+1u]+b.c1; f72+=C[p+16u]+b.c2; f73+=C[p+17u]+b.c3; f74+=C[p+32u]+b.c4; f75+=C[p+33u]+b.c5; } else { f70+=b.c0; f71+=b.c1; f72+=b.c2; f73+=b.c3; f74+=b.c4; f75+=b.c5; }
  }
  workgroupBarrier();
  { let c0 = 4u * cg; let c1 = 32u + c0; let c2 = 64u + c0;
    TA[(c0+0u)*4u+rg] = H8(vec2<f16>(f16(f00.x),f16(f10.x)),vec2<f16>(f16(f20.x),f16(f30.x)),vec2<f16>(f16(f40.x),f16(f50.x)),vec2<f16>(f16(f60.x),f16(f70.x)));
    TA[(c0+1u)*4u+rg] = H8(vec2<f16>(f16(f00.y),f16(f10.y)),vec2<f16>(f16(f20.y),f16(f30.y)),vec2<f16>(f16(f40.y),f16(f50.y)),vec2<f16>(f16(f60.y),f16(f70.y)));
    TA[(c0+2u)*4u+rg] = H8(vec2<f16>(f16(f01.x),f16(f11.x)),vec2<f16>(f16(f21.x),f16(f31.x)),vec2<f16>(f16(f41.x),f16(f51.x)),vec2<f16>(f16(f61.x),f16(f71.x)));
    TA[(c0+3u)*4u+rg] = H8(vec2<f16>(f16(f01.y),f16(f11.y)),vec2<f16>(f16(f21.y),f16(f31.y)),vec2<f16>(f16(f41.y),f16(f51.y)),vec2<f16>(f16(f61.y),f16(f71.y)));
    TA[(c1+0u)*4u+rg] = H8(vec2<f16>(f16(f02.x),f16(f12.x)),vec2<f16>(f16(f22.x),f16(f32.x)),vec2<f16>(f16(f42.x),f16(f52.x)),vec2<f16>(f16(f62.x),f16(f72.x)));
    TA[(c1+1u)*4u+rg] = H8(vec2<f16>(f16(f02.y),f16(f12.y)),vec2<f16>(f16(f22.y),f16(f32.y)),vec2<f16>(f16(f42.y),f16(f52.y)),vec2<f16>(f16(f62.y),f16(f72.y)));
    TA[(c1+2u)*4u+rg] = H8(vec2<f16>(f16(f03.x),f16(f13.x)),vec2<f16>(f16(f23.x),f16(f33.x)),vec2<f16>(f16(f43.x),f16(f53.x)),vec2<f16>(f16(f63.x),f16(f73.x)));
    TA[(c1+3u)*4u+rg] = H8(vec2<f16>(f16(f03.y),f16(f13.y)),vec2<f16>(f16(f23.y),f16(f33.y)),vec2<f16>(f16(f43.y),f16(f53.y)),vec2<f16>(f16(f63.y),f16(f73.y)));
    TA[(c2+0u)*4u+rg] = H8(vec2<f16>(f16(f04.x),f16(f14.x)),vec2<f16>(f16(f24.x),f16(f34.x)),vec2<f16>(f16(f44.x),f16(f54.x)),vec2<f16>(f16(f64.x),f16(f74.x)));
    TA[(c2+1u)*4u+rg] = H8(vec2<f16>(f16(f04.y),f16(f14.y)),vec2<f16>(f16(f24.y),f16(f34.y)),vec2<f16>(f16(f44.y),f16(f54.y)),vec2<f16>(f16(f64.y),f16(f74.y)));
    TA[(c2+2u)*4u+rg] = H8(vec2<f16>(f16(f05.x),f16(f15.x)),vec2<f16>(f16(f25.x),f16(f35.x)),vec2<f16>(f16(f45.x),f16(f55.x)),vec2<f16>(f16(f65.x),f16(f75.x)));
    TA[(c2+3u)*4u+rg] = H8(vec2<f16>(f16(f05.y),f16(f15.y)),vec2<f16>(f16(f25.y),f16(f35.y)),vec2<f16>(f16(f45.y),f16(f55.y)),vec2<f16>(f16(f65.y),f16(f75.y)));
  }
}
fn block_mlp_post_pool_ta(xofs: u32, row0: u32, n: u32, wid_x: u32, tile: u32, t: u32, rg: u32, cg: u32) {
  let o1 = U.blk[13]; let o2 = U.blk[14];
  var f00=vec2f(0.0);var f01=vec2f(0.0);var f02=vec2f(0.0);var f03=vec2f(0.0);var f04=vec2f(0.0);var f05=vec2f(0.0);
  var f10=vec2f(0.0);var f11=vec2f(0.0);var f12=vec2f(0.0);var f13=vec2f(0.0);var f14=vec2f(0.0);var f15=vec2f(0.0);
  var f20=vec2f(0.0);var f21=vec2f(0.0);var f22=vec2f(0.0);var f23=vec2f(0.0);var f24=vec2f(0.0);var f25=vec2f(0.0);
  var f30=vec2f(0.0);var f31=vec2f(0.0);var f32=vec2f(0.0);var f33=vec2f(0.0);var f34=vec2f(0.0);var f35=vec2f(0.0);
  var f40=vec2f(0.0);var f41=vec2f(0.0);var f42=vec2f(0.0);var f43=vec2f(0.0);var f44=vec2f(0.0);var f45=vec2f(0.0);
  var f50=vec2f(0.0);var f51=vec2f(0.0);var f52=vec2f(0.0);var f53=vec2f(0.0);var f54=vec2f(0.0);var f55=vec2f(0.0);
  var f60=vec2f(0.0);var f61=vec2f(0.0);var f62=vec2f(0.0);var f63=vec2f(0.0);var f64=vec2f(0.0);var f65=vec2f(0.0);
  var f70=vec2f(0.0);var f71=vec2f(0.0);var f72=vec2f(0.0);var f73=vec2f(0.0);var f74=vec2f(0.0);var f75=vec2f(0.0);
  let w1_base = o1.z >> 1u; let w2_base = o2.x >> 1u;
  for (var c = 0u; c < 4u; c++) {
    let hc = mm_TA(w1_base + 24u * c, 96u, rg, cg);
    workgroupBarrier();
    put_TH_gelu(hc, o1.w + 48u * c, rg, cg);
    workgroupBarrier();
    {
      var wb = w2_base + 96u * 24u * c + cg; let wstride = 24u; let ws2 = 48u; let ws3 = 72u; let ws4 = 96u;
      var h00=vec2<f16>(0h);var h01=vec2<f16>(0h);var h02=vec2<f16>(0h);var h03=vec2<f16>(0h);var h04=vec2<f16>(0h);var h05=vec2<f16>(0h);
      var h10=vec2<f16>(0h);var h11=vec2<f16>(0h);var h12=vec2<f16>(0h);var h13=vec2<f16>(0h);var h14=vec2<f16>(0h);var h15=vec2<f16>(0h);
      var h20=vec2<f16>(0h);var h21=vec2<f16>(0h);var h22=vec2<f16>(0h);var h23=vec2<f16>(0h);var h24=vec2<f16>(0h);var h25=vec2<f16>(0h);
      var h30=vec2<f16>(0h);var h31=vec2<f16>(0h);var h32=vec2<f16>(0h);var h33=vec2<f16>(0h);var h34=vec2<f16>(0h);var h35=vec2<f16>(0h);
      var h40=vec2<f16>(0h);var h41=vec2<f16>(0h);var h42=vec2<f16>(0h);var h43=vec2<f16>(0h);var h44=vec2<f16>(0h);var h45=vec2<f16>(0h);
      var h50=vec2<f16>(0h);var h51=vec2<f16>(0h);var h52=vec2<f16>(0h);var h53=vec2<f16>(0h);var h54=vec2<f16>(0h);var h55=vec2<f16>(0h);
      var h60=vec2<f16>(0h);var h61=vec2<f16>(0h);var h62=vec2<f16>(0h);var h63=vec2<f16>(0h);var h64=vec2<f16>(0h);var h65=vec2<f16>(0h);
      var h70=vec2<f16>(0h);var h71=vec2<f16>(0h);var h72=vec2<f16>(0h);var h73=vec2<f16>(0h);var h74=vec2<f16>(0h);var h75=vec2<f16>(0h);
      for (var k = 0u; k < 24u; k += 4u) {
        let av0 = TH[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TH[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TH[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TH[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 24u; k < 48u; k += 4u) {
        let av0 = TH[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TH[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TH[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TH[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 48u; k < 72u; k += 4u) {
        let av0 = TH[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TH[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TH[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TH[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 72u; k < 96u; k += 4u) {
        let av0 = TH[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TH[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TH[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TH[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
    }
    workgroupBarrier();
  }
  { let b = load_w_row(o2.y, cg); let r = row0 + 8u * rg;
    if (r + 0u < n) { let p = xofs + (r + 0u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f00+=v0.xy+b.c0; f01+=v0.zw+b.c1; f02+=v1.xy+b.c2; f03+=v1.zw+b.c3; f04+=v2.xy+b.c4; f05+=v2.zw+b.c5; } else { f00+=b.c0; f01+=b.c1; f02+=b.c2; f03+=b.c3; f04+=b.c4; f05+=b.c5; }
    if (r + 1u < n) { let p = xofs + (r + 1u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f10+=v0.xy+b.c0; f11+=v0.zw+b.c1; f12+=v1.xy+b.c2; f13+=v1.zw+b.c3; f14+=v2.xy+b.c4; f15+=v2.zw+b.c5; } else { f10+=b.c0; f11+=b.c1; f12+=b.c2; f13+=b.c3; f14+=b.c4; f15+=b.c5; }
    if (r + 2u < n) { let p = xofs + (r + 2u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f20+=v0.xy+b.c0; f21+=v0.zw+b.c1; f22+=v1.xy+b.c2; f23+=v1.zw+b.c3; f24+=v2.xy+b.c4; f25+=v2.zw+b.c5; } else { f20+=b.c0; f21+=b.c1; f22+=b.c2; f23+=b.c3; f24+=b.c4; f25+=b.c5; }
    if (r + 3u < n) { let p = xofs + (r + 3u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f30+=v0.xy+b.c0; f31+=v0.zw+b.c1; f32+=v1.xy+b.c2; f33+=v1.zw+b.c3; f34+=v2.xy+b.c4; f35+=v2.zw+b.c5; } else { f30+=b.c0; f31+=b.c1; f32+=b.c2; f33+=b.c3; f34+=b.c4; f35+=b.c5; }
    if (r + 4u < n) { let p = xofs + (r + 4u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f40+=v0.xy+b.c0; f41+=v0.zw+b.c1; f42+=v1.xy+b.c2; f43+=v1.zw+b.c3; f44+=v2.xy+b.c4; f45+=v2.zw+b.c5; } else { f40+=b.c0; f41+=b.c1; f42+=b.c2; f43+=b.c3; f44+=b.c4; f45+=b.c5; }
    if (r + 5u < n) { let p = xofs + (r + 5u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f50+=v0.xy+b.c0; f51+=v0.zw+b.c1; f52+=v1.xy+b.c2; f53+=v1.zw+b.c3; f54+=v2.xy+b.c4; f55+=v2.zw+b.c5; } else { f50+=b.c0; f51+=b.c1; f52+=b.c2; f53+=b.c3; f54+=b.c4; f55+=b.c5; }
    if (r + 6u < n) { let p = xofs + (r + 6u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f60+=v0.xy+b.c0; f61+=v0.zw+b.c1; f62+=v1.xy+b.c2; f63+=v1.zw+b.c3; f64+=v2.xy+b.c4; f65+=v2.zw+b.c5; } else { f60+=b.c0; f61+=b.c1; f62+=b.c2; f63+=b.c3; f64+=b.c4; f65+=b.c5; }
    if (r + 7u < n) { let p = xofs + (r + 7u) * RW + cg; let v0=vec4f(X[p]); let v1=vec4f(X[p+8u]); let v2=vec4f(X[p+16u]); f70+=v0.xy+b.c0; f71+=v0.zw+b.c1; f72+=v1.xy+b.c2; f73+=v1.zw+b.c3; f74+=v2.xy+b.c4; f75+=v2.zw+b.c5; } else { f70+=b.c0; f71+=b.c1; f72+=b.c2; f73+=b.c3; f74+=b.c4; f75+=b.c5; }
  }
  let rs_0 = (f00+f01+f02+f03+f04+f05);
  let rs_1 = (f10+f11+f12+f13+f14+f15);
  let rs_2 = (f20+f21+f22+f23+f24+f25);
  let rs_3 = (f30+f31+f32+f33+f34+f35);
  let rs_4 = (f40+f41+f42+f43+f44+f45);
  let rs_5 = (f50+f51+f52+f53+f54+f55);
  let rs_6 = (f60+f61+f62+f63+f64+f65);
  let rs_7 = (f70+f71+f72+f73+f74+f75);
  let m0 = rowsum8(vec4f(rs_0.x+rs_0.y, rs_1.x+rs_1.y, rs_2.x+rs_2.y, rs_3.x+rs_3.y), t) * (1.0 / 96.0);
  let m1 = rowsum8(vec4f(rs_4.x+rs_4.y, rs_5.x+rs_5.y, rs_6.x+rs_6.y, rs_7.x+rs_7.y), t) * (1.0 / 96.0);
  f00-=vec2f(m0.x);f01-=vec2f(m0.x);f02-=vec2f(m0.x);f03-=vec2f(m0.x);f04-=vec2f(m0.x);f05-=vec2f(m0.x);
  f10-=vec2f(m0.y);f11-=vec2f(m0.y);f12-=vec2f(m0.y);f13-=vec2f(m0.y);f14-=vec2f(m0.y);f15-=vec2f(m0.y);
  f20-=vec2f(m0.z);f21-=vec2f(m0.z);f22-=vec2f(m0.z);f23-=vec2f(m0.z);f24-=vec2f(m0.z);f25-=vec2f(m0.z);
  f30-=vec2f(m0.w);f31-=vec2f(m0.w);f32-=vec2f(m0.w);f33-=vec2f(m0.w);f34-=vec2f(m0.w);f35-=vec2f(m0.w);
  f40-=vec2f(m1.x);f41-=vec2f(m1.x);f42-=vec2f(m1.x);f43-=vec2f(m1.x);f44-=vec2f(m1.x);f45-=vec2f(m1.x);
  f50-=vec2f(m1.y);f51-=vec2f(m1.y);f52-=vec2f(m1.y);f53-=vec2f(m1.y);f54-=vec2f(m1.y);f55-=vec2f(m1.y);
  f60-=vec2f(m1.z);f61-=vec2f(m1.z);f62-=vec2f(m1.z);f63-=vec2f(m1.z);f64-=vec2f(m1.z);f65-=vec2f(m1.z);
  f70-=vec2f(m1.w);f71-=vec2f(m1.w);f72-=vec2f(m1.w);f73-=vec2f(m1.w);f74-=vec2f(m1.w);f75-=vec2f(m1.w);
  let q_0 = dot(f00,f00)+dot(f01,f01)+dot(f02,f02)+dot(f03,f03)+dot(f04,f04)+dot(f05,f05);
  let q_1 = dot(f10,f10)+dot(f11,f11)+dot(f12,f12)+dot(f13,f13)+dot(f14,f14)+dot(f15,f15);
  let q_2 = dot(f20,f20)+dot(f21,f21)+dot(f22,f22)+dot(f23,f23)+dot(f24,f24)+dot(f25,f25);
  let q_3 = dot(f30,f30)+dot(f31,f31)+dot(f32,f32)+dot(f33,f33)+dot(f34,f34)+dot(f35,f35);
  let q_4 = dot(f40,f40)+dot(f41,f41)+dot(f42,f42)+dot(f43,f43)+dot(f44,f44)+dot(f45,f45);
  let q_5 = dot(f50,f50)+dot(f51,f51)+dot(f52,f52)+dot(f53,f53)+dot(f54,f54)+dot(f55,f55);
  let q_6 = dot(f60,f60)+dot(f61,f61)+dot(f62,f62)+dot(f63,f63)+dot(f64,f64)+dot(f65,f65);
  let q_7 = dot(f70,f70)+dot(f71,f71)+dot(f72,f72)+dot(f73,f73)+dot(f74,f74)+dot(f75,f75);
  let inv0 = inverseSqrt(rowsum8(vec4f(q_0, q_1, q_2, q_3), t) * (1.0 / 96.0) + vec4f(1e-5));
  let inv1 = inverseSqrt(rowsum8(vec4f(q_4, q_5, q_6, q_7), t) * (1.0 / 96.0) + vec4f(1e-5));
  let lgn = load_w_row(U.wo1.x, cg); let lbn = load_w_row(U.wo1.y, cg);
  f00=fma(f00*vec2f(inv0.x),lgn.c0,lbn.c0);f01=fma(f01*vec2f(inv0.x),lgn.c1,lbn.c1);f02=fma(f02*vec2f(inv0.x),lgn.c2,lbn.c2);f03=fma(f03*vec2f(inv0.x),lgn.c3,lbn.c3);f04=fma(f04*vec2f(inv0.x),lgn.c4,lbn.c4);f05=fma(f05*vec2f(inv0.x),lgn.c5,lbn.c5);
  f10=fma(f10*vec2f(inv0.y),lgn.c0,lbn.c0);f11=fma(f11*vec2f(inv0.y),lgn.c1,lbn.c1);f12=fma(f12*vec2f(inv0.y),lgn.c2,lbn.c2);f13=fma(f13*vec2f(inv0.y),lgn.c3,lbn.c3);f14=fma(f14*vec2f(inv0.y),lgn.c4,lbn.c4);f15=fma(f15*vec2f(inv0.y),lgn.c5,lbn.c5);
  f20=fma(f20*vec2f(inv0.z),lgn.c0,lbn.c0);f21=fma(f21*vec2f(inv0.z),lgn.c1,lbn.c1);f22=fma(f22*vec2f(inv0.z),lgn.c2,lbn.c2);f23=fma(f23*vec2f(inv0.z),lgn.c3,lbn.c3);f24=fma(f24*vec2f(inv0.z),lgn.c4,lbn.c4);f25=fma(f25*vec2f(inv0.z),lgn.c5,lbn.c5);
  f30=fma(f30*vec2f(inv0.w),lgn.c0,lbn.c0);f31=fma(f31*vec2f(inv0.w),lgn.c1,lbn.c1);f32=fma(f32*vec2f(inv0.w),lgn.c2,lbn.c2);f33=fma(f33*vec2f(inv0.w),lgn.c3,lbn.c3);f34=fma(f34*vec2f(inv0.w),lgn.c4,lbn.c4);f35=fma(f35*vec2f(inv0.w),lgn.c5,lbn.c5);
  f40=fma(f40*vec2f(inv1.x),lgn.c0,lbn.c0);f41=fma(f41*vec2f(inv1.x),lgn.c1,lbn.c1);f42=fma(f42*vec2f(inv1.x),lgn.c2,lbn.c2);f43=fma(f43*vec2f(inv1.x),lgn.c3,lbn.c3);f44=fma(f44*vec2f(inv1.x),lgn.c4,lbn.c4);f45=fma(f45*vec2f(inv1.x),lgn.c5,lbn.c5);
  f50=fma(f50*vec2f(inv1.y),lgn.c0,lbn.c0);f51=fma(f51*vec2f(inv1.y),lgn.c1,lbn.c1);f52=fma(f52*vec2f(inv1.y),lgn.c2,lbn.c2);f53=fma(f53*vec2f(inv1.y),lgn.c3,lbn.c3);f54=fma(f54*vec2f(inv1.y),lgn.c4,lbn.c4);f55=fma(f55*vec2f(inv1.y),lgn.c5,lbn.c5);
  f60=fma(f60*vec2f(inv1.z),lgn.c0,lbn.c0);f61=fma(f61*vec2f(inv1.z),lgn.c1,lbn.c1);f62=fma(f62*vec2f(inv1.z),lgn.c2,lbn.c2);f63=fma(f63*vec2f(inv1.z),lgn.c3,lbn.c3);f64=fma(f64*vec2f(inv1.z),lgn.c4,lbn.c4);f65=fma(f65*vec2f(inv1.z),lgn.c5,lbn.c5);
  f70=fma(f70*vec2f(inv1.w),lgn.c0,lbn.c0);f71=fma(f71*vec2f(inv1.w),lgn.c1,lbn.c1);f72=fma(f72*vec2f(inv1.w),lgn.c2,lbn.c2);f73=fma(f73*vec2f(inv1.w),lgn.c3,lbn.c3);f74=fma(f74*vec2f(inv1.w),lgn.c4,lbn.c4);f75=fma(f75*vec2f(inv1.w),lgn.c5,lbn.c5);
  {
    let r = row0 + 8u * rg;
    var p0=vec2f(0.0); var p1=vec2f(0.0); var p2=vec2f(0.0); var p3=vec2f(0.0); var p4=vec2f(0.0); var p5=vec2f(0.0);
    if (r+0u<n){p0+=f00;p1+=f01;p2+=f02;p3+=f03;p4+=f04;p5+=f05;}
    if (r+1u<n){p0+=f10;p1+=f11;p2+=f12;p3+=f13;p4+=f14;p5+=f15;}
    if (r+2u<n){p0+=f20;p1+=f21;p2+=f22;p3+=f23;p4+=f24;p5+=f25;}
    if (r+3u<n){p0+=f30;p1+=f31;p2+=f32;p3+=f33;p4+=f34;p5+=f35;}
    if (r+4u<n){p0+=f40;p1+=f41;p2+=f42;p3+=f43;p4+=f44;p5+=f45;}
    if (r+5u<n){p0+=f50;p1+=f51;p2+=f52;p3+=f53;p4+=f54;p5+=f55;}
    if (r+6u<n){p0+=f60;p1+=f61;p2+=f62;p3+=f63;p4+=f64;p5+=f65;}
    if (r+7u<n){p0+=f70;p1+=f71;p2+=f72;p3+=f73;p4+=f74;p5+=f75;}
    p0=rgsum4(p0,t); p1=rgsum4(p1,t); p2=rgsum4(p2,t); p3=rgsum4(p3,t); p4=rgsum4(p4,t); p5=rgsum4(p5,t);
    if (rg == 0u) {
      let base = U.fo2.x + wid_x * 96u + 4u * cg;
      if (tile == wid_x) { F[base]=p0.x;F[base+1u]=p0.y;F[base+2u]=p1.x;F[base+3u]=p1.y;F[base+32u]=p2.x;F[base+33u]=p2.y;F[base+34u]=p3.x;F[base+35u]=p3.y;F[base+64u]=p4.x;F[base+65u]=p4.y;F[base+66u]=p5.x;F[base+67u]=p5.y; }
      else { F[base]+=p0.x;F[base+1u]+=p0.y;F[base+2u]+=p1.x;F[base+3u]+=p1.y;F[base+32u]+=p2.x;F[base+33u]+=p2.y;F[base+34u]+=p3.x;F[base+35u]+=p3.y;F[base+64u]+=p4.x;F[base+65u]+=p4.y;F[base+66u]+=p5.x;F[base+67u]+=p5.y; }
    }
  }
  workgroupBarrier();
  { let c0 = 4u * cg; let c1 = 32u + c0; let c2 = 64u + c0;
    TA[(c0+0u)*4u+rg] = H8(vec2<f16>(f16(f00.x),f16(f10.x)),vec2<f16>(f16(f20.x),f16(f30.x)),vec2<f16>(f16(f40.x),f16(f50.x)),vec2<f16>(f16(f60.x),f16(f70.x)));
    TA[(c0+1u)*4u+rg] = H8(vec2<f16>(f16(f00.y),f16(f10.y)),vec2<f16>(f16(f20.y),f16(f30.y)),vec2<f16>(f16(f40.y),f16(f50.y)),vec2<f16>(f16(f60.y),f16(f70.y)));
    TA[(c0+2u)*4u+rg] = H8(vec2<f16>(f16(f01.x),f16(f11.x)),vec2<f16>(f16(f21.x),f16(f31.x)),vec2<f16>(f16(f41.x),f16(f51.x)),vec2<f16>(f16(f61.x),f16(f71.x)));
    TA[(c0+3u)*4u+rg] = H8(vec2<f16>(f16(f01.y),f16(f11.y)),vec2<f16>(f16(f21.y),f16(f31.y)),vec2<f16>(f16(f41.y),f16(f51.y)),vec2<f16>(f16(f61.y),f16(f71.y)));
    TA[(c1+0u)*4u+rg] = H8(vec2<f16>(f16(f02.x),f16(f12.x)),vec2<f16>(f16(f22.x),f16(f32.x)),vec2<f16>(f16(f42.x),f16(f52.x)),vec2<f16>(f16(f62.x),f16(f72.x)));
    TA[(c1+1u)*4u+rg] = H8(vec2<f16>(f16(f02.y),f16(f12.y)),vec2<f16>(f16(f22.y),f16(f32.y)),vec2<f16>(f16(f42.y),f16(f52.y)),vec2<f16>(f16(f62.y),f16(f72.y)));
    TA[(c1+2u)*4u+rg] = H8(vec2<f16>(f16(f03.x),f16(f13.x)),vec2<f16>(f16(f23.x),f16(f33.x)),vec2<f16>(f16(f43.x),f16(f53.x)),vec2<f16>(f16(f63.x),f16(f73.x)));
    TA[(c1+3u)*4u+rg] = H8(vec2<f16>(f16(f03.y),f16(f13.y)),vec2<f16>(f16(f23.y),f16(f33.y)),vec2<f16>(f16(f43.y),f16(f53.y)),vec2<f16>(f16(f63.y),f16(f73.y)));
    TA[(c2+0u)*4u+rg] = H8(vec2<f16>(f16(f04.x),f16(f14.x)),vec2<f16>(f16(f24.x),f16(f34.x)),vec2<f16>(f16(f44.x),f16(f54.x)),vec2<f16>(f16(f64.x),f16(f74.x)));
    TA[(c2+1u)*4u+rg] = H8(vec2<f16>(f16(f04.y),f16(f14.y)),vec2<f16>(f16(f24.y),f16(f34.y)),vec2<f16>(f16(f44.y),f16(f54.y)),vec2<f16>(f16(f64.y),f16(f74.y)));
    TA[(c2+2u)*4u+rg] = H8(vec2<f16>(f16(f05.x),f16(f15.x)),vec2<f16>(f16(f25.x),f16(f35.x)),vec2<f16>(f16(f45.x),f16(f55.x)),vec2<f16>(f16(f65.x),f16(f75.x)));
    TA[(c2+3u)*4u+rg] = H8(vec2<f16>(f16(f05.y),f16(f15.y)),vec2<f16>(f16(f25.y),f16(f35.y)),vec2<f16>(f16(f45.y),f16(f55.y)),vec2<f16>(f16(f65.y),f16(f75.y)));
  }
}
fn dir_head_store(row0: u32, n: u32, t: u32, rg: u32, cg: u32) {
  var f00=vec2f(0.0);var f01=vec2f(0.0);var f02=vec2f(0.0);var f03=vec2f(0.0);var f04=vec2f(0.0);var f05=vec2f(0.0);
  var f10=vec2f(0.0);var f11=vec2f(0.0);var f12=vec2f(0.0);var f13=vec2f(0.0);var f14=vec2f(0.0);var f15=vec2f(0.0);
  var f20=vec2f(0.0);var f21=vec2f(0.0);var f22=vec2f(0.0);var f23=vec2f(0.0);var f24=vec2f(0.0);var f25=vec2f(0.0);
  var f30=vec2f(0.0);var f31=vec2f(0.0);var f32=vec2f(0.0);var f33=vec2f(0.0);var f34=vec2f(0.0);var f35=vec2f(0.0);
  var f40=vec2f(0.0);var f41=vec2f(0.0);var f42=vec2f(0.0);var f43=vec2f(0.0);var f44=vec2f(0.0);var f45=vec2f(0.0);
  var f50=vec2f(0.0);var f51=vec2f(0.0);var f52=vec2f(0.0);var f53=vec2f(0.0);var f54=vec2f(0.0);var f55=vec2f(0.0);
  var f60=vec2f(0.0);var f61=vec2f(0.0);var f62=vec2f(0.0);var f63=vec2f(0.0);var f64=vec2f(0.0);var f65=vec2f(0.0);
  var f70=vec2f(0.0);var f71=vec2f(0.0);var f72=vec2f(0.0);var f73=vec2f(0.0);var f74=vec2f(0.0);var f75=vec2f(0.0);
  { var wb = (U.wo1.z >> 1u) + cg; let wstride = 24u; let ws2 = 48u; let ws3 = 72u; let ws4 = 96u;
      var h00=vec2<f16>(0h);var h01=vec2<f16>(0h);var h02=vec2<f16>(0h);var h03=vec2<f16>(0h);var h04=vec2<f16>(0h);var h05=vec2<f16>(0h);
      var h10=vec2<f16>(0h);var h11=vec2<f16>(0h);var h12=vec2<f16>(0h);var h13=vec2<f16>(0h);var h14=vec2<f16>(0h);var h15=vec2<f16>(0h);
      var h20=vec2<f16>(0h);var h21=vec2<f16>(0h);var h22=vec2<f16>(0h);var h23=vec2<f16>(0h);var h24=vec2<f16>(0h);var h25=vec2<f16>(0h);
      var h30=vec2<f16>(0h);var h31=vec2<f16>(0h);var h32=vec2<f16>(0h);var h33=vec2<f16>(0h);var h34=vec2<f16>(0h);var h35=vec2<f16>(0h);
      var h40=vec2<f16>(0h);var h41=vec2<f16>(0h);var h42=vec2<f16>(0h);var h43=vec2<f16>(0h);var h44=vec2<f16>(0h);var h45=vec2<f16>(0h);
      var h50=vec2<f16>(0h);var h51=vec2<f16>(0h);var h52=vec2<f16>(0h);var h53=vec2<f16>(0h);var h54=vec2<f16>(0h);var h55=vec2<f16>(0h);
      var h60=vec2<f16>(0h);var h61=vec2<f16>(0h);var h62=vec2<f16>(0h);var h63=vec2<f16>(0h);var h64=vec2<f16>(0h);var h65=vec2<f16>(0h);
      var h70=vec2<f16>(0h);var h71=vec2<f16>(0h);var h72=vec2<f16>(0h);var h73=vec2<f16>(0h);var h74=vec2<f16>(0h);var h75=vec2<f16>(0h);
      for (var k = 0u; k < 24u; k += 4u) {
        let av0 = TA[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TA[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TA[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TA[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 24u; k < 48u; k += 4u) {
        let av0 = TA[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TA[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TA[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TA[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 48u; k < 72u; k += 4u) {
        let av0 = TA[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TA[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TA[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TA[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
      h00=vec2<f16>(0h);h01=vec2<f16>(0h);h02=vec2<f16>(0h);h03=vec2<f16>(0h);h04=vec2<f16>(0h);h05=vec2<f16>(0h);
      h10=vec2<f16>(0h);h11=vec2<f16>(0h);h12=vec2<f16>(0h);h13=vec2<f16>(0h);h14=vec2<f16>(0h);h15=vec2<f16>(0h);
      h20=vec2<f16>(0h);h21=vec2<f16>(0h);h22=vec2<f16>(0h);h23=vec2<f16>(0h);h24=vec2<f16>(0h);h25=vec2<f16>(0h);
      h30=vec2<f16>(0h);h31=vec2<f16>(0h);h32=vec2<f16>(0h);h33=vec2<f16>(0h);h34=vec2<f16>(0h);h35=vec2<f16>(0h);
      h40=vec2<f16>(0h);h41=vec2<f16>(0h);h42=vec2<f16>(0h);h43=vec2<f16>(0h);h44=vec2<f16>(0h);h45=vec2<f16>(0h);
      h50=vec2<f16>(0h);h51=vec2<f16>(0h);h52=vec2<f16>(0h);h53=vec2<f16>(0h);h54=vec2<f16>(0h);h55=vec2<f16>(0h);
      h60=vec2<f16>(0h);h61=vec2<f16>(0h);h62=vec2<f16>(0h);h63=vec2<f16>(0h);h64=vec2<f16>(0h);h65=vec2<f16>(0h);
      h70=vec2<f16>(0h);h71=vec2<f16>(0h);h72=vec2<f16>(0h);h73=vec2<f16>(0h);h74=vec2<f16>(0h);h75=vec2<f16>(0h);
      for (var k = 72u; k < 96u; k += 4u) {
        let av0 = TA[(k + 0u) * 4u + rg];
        let a0 = WH[wb]; let a1 = WH[wb + 8u]; let a2 = WH[wb + 16u];
        let av1 = TA[(k + 1u) * 4u + rg];
        let b0 = WH[wb + wstride]; let b1 = WH[wb + wstride + 8u]; let b2 = WH[wb + wstride + 16u];
        { let w0=a0.xy; let w1=a0.zw; let w2=a1.xy; let w3=a1.zw; let w4=a2.xy; let w5=a2.zw;
          h00=fma(av0.a.xx,w0,h00);h01=fma(av0.a.xx,w1,h01);h02=fma(av0.a.xx,w2,h02);h03=fma(av0.a.xx,w3,h03);h04=fma(av0.a.xx,w4,h04);h05=fma(av0.a.xx,w5,h05);
          h10=fma(av0.a.yy,w0,h10);h11=fma(av0.a.yy,w1,h11);h12=fma(av0.a.yy,w2,h12);h13=fma(av0.a.yy,w3,h13);h14=fma(av0.a.yy,w4,h14);h15=fma(av0.a.yy,w5,h15);
          h20=fma(av0.b.xx,w0,h20);h21=fma(av0.b.xx,w1,h21);h22=fma(av0.b.xx,w2,h22);h23=fma(av0.b.xx,w3,h23);h24=fma(av0.b.xx,w4,h24);h25=fma(av0.b.xx,w5,h25);
          h30=fma(av0.b.yy,w0,h30);h31=fma(av0.b.yy,w1,h31);h32=fma(av0.b.yy,w2,h32);h33=fma(av0.b.yy,w3,h33);h34=fma(av0.b.yy,w4,h34);h35=fma(av0.b.yy,w5,h35);
          h40=fma(av0.c.xx,w0,h40);h41=fma(av0.c.xx,w1,h41);h42=fma(av0.c.xx,w2,h42);h43=fma(av0.c.xx,w3,h43);h44=fma(av0.c.xx,w4,h44);h45=fma(av0.c.xx,w5,h45);
          h50=fma(av0.c.yy,w0,h50);h51=fma(av0.c.yy,w1,h51);h52=fma(av0.c.yy,w2,h52);h53=fma(av0.c.yy,w3,h53);h54=fma(av0.c.yy,w4,h54);h55=fma(av0.c.yy,w5,h55);
          h60=fma(av0.d.xx,w0,h60);h61=fma(av0.d.xx,w1,h61);h62=fma(av0.d.xx,w2,h62);h63=fma(av0.d.xx,w3,h63);h64=fma(av0.d.xx,w4,h64);h65=fma(av0.d.xx,w5,h65);
          h70=fma(av0.d.yy,w0,h70);h71=fma(av0.d.yy,w1,h71);h72=fma(av0.d.yy,w2,h72);h73=fma(av0.d.yy,w3,h73);h74=fma(av0.d.yy,w4,h74);h75=fma(av0.d.yy,w5,h75);
        }
        let av2 = TA[(k + 2u) * 4u + rg];
        let c0 = WH[wb + ws2]; let c1 = WH[wb + ws2 + 8u]; let c2 = WH[wb + ws2 + 16u];
        { let w0=b0.xy; let w1=b0.zw; let w2=b1.xy; let w3=b1.zw; let w4=b2.xy; let w5=b2.zw;
          h00=fma(av1.a.xx,w0,h00);h01=fma(av1.a.xx,w1,h01);h02=fma(av1.a.xx,w2,h02);h03=fma(av1.a.xx,w3,h03);h04=fma(av1.a.xx,w4,h04);h05=fma(av1.a.xx,w5,h05);
          h10=fma(av1.a.yy,w0,h10);h11=fma(av1.a.yy,w1,h11);h12=fma(av1.a.yy,w2,h12);h13=fma(av1.a.yy,w3,h13);h14=fma(av1.a.yy,w4,h14);h15=fma(av1.a.yy,w5,h15);
          h20=fma(av1.b.xx,w0,h20);h21=fma(av1.b.xx,w1,h21);h22=fma(av1.b.xx,w2,h22);h23=fma(av1.b.xx,w3,h23);h24=fma(av1.b.xx,w4,h24);h25=fma(av1.b.xx,w5,h25);
          h30=fma(av1.b.yy,w0,h30);h31=fma(av1.b.yy,w1,h31);h32=fma(av1.b.yy,w2,h32);h33=fma(av1.b.yy,w3,h33);h34=fma(av1.b.yy,w4,h34);h35=fma(av1.b.yy,w5,h35);
          h40=fma(av1.c.xx,w0,h40);h41=fma(av1.c.xx,w1,h41);h42=fma(av1.c.xx,w2,h42);h43=fma(av1.c.xx,w3,h43);h44=fma(av1.c.xx,w4,h44);h45=fma(av1.c.xx,w5,h45);
          h50=fma(av1.c.yy,w0,h50);h51=fma(av1.c.yy,w1,h51);h52=fma(av1.c.yy,w2,h52);h53=fma(av1.c.yy,w3,h53);h54=fma(av1.c.yy,w4,h54);h55=fma(av1.c.yy,w5,h55);
          h60=fma(av1.d.xx,w0,h60);h61=fma(av1.d.xx,w1,h61);h62=fma(av1.d.xx,w2,h62);h63=fma(av1.d.xx,w3,h63);h64=fma(av1.d.xx,w4,h64);h65=fma(av1.d.xx,w5,h65);
          h70=fma(av1.d.yy,w0,h70);h71=fma(av1.d.yy,w1,h71);h72=fma(av1.d.yy,w2,h72);h73=fma(av1.d.yy,w3,h73);h74=fma(av1.d.yy,w4,h74);h75=fma(av1.d.yy,w5,h75);
        }
        let av3 = TA[(k + 3u) * 4u + rg];
        let d0 = WH[wb + ws3]; let d1 = WH[wb + ws3 + 8u]; let d2 = WH[wb + ws3 + 16u];
        { let w0=c0.xy; let w1=c0.zw; let w2=c1.xy; let w3=c1.zw; let w4=c2.xy; let w5=c2.zw;
          h00=fma(av2.a.xx,w0,h00);h01=fma(av2.a.xx,w1,h01);h02=fma(av2.a.xx,w2,h02);h03=fma(av2.a.xx,w3,h03);h04=fma(av2.a.xx,w4,h04);h05=fma(av2.a.xx,w5,h05);
          h10=fma(av2.a.yy,w0,h10);h11=fma(av2.a.yy,w1,h11);h12=fma(av2.a.yy,w2,h12);h13=fma(av2.a.yy,w3,h13);h14=fma(av2.a.yy,w4,h14);h15=fma(av2.a.yy,w5,h15);
          h20=fma(av2.b.xx,w0,h20);h21=fma(av2.b.xx,w1,h21);h22=fma(av2.b.xx,w2,h22);h23=fma(av2.b.xx,w3,h23);h24=fma(av2.b.xx,w4,h24);h25=fma(av2.b.xx,w5,h25);
          h30=fma(av2.b.yy,w0,h30);h31=fma(av2.b.yy,w1,h31);h32=fma(av2.b.yy,w2,h32);h33=fma(av2.b.yy,w3,h33);h34=fma(av2.b.yy,w4,h34);h35=fma(av2.b.yy,w5,h35);
          h40=fma(av2.c.xx,w0,h40);h41=fma(av2.c.xx,w1,h41);h42=fma(av2.c.xx,w2,h42);h43=fma(av2.c.xx,w3,h43);h44=fma(av2.c.xx,w4,h44);h45=fma(av2.c.xx,w5,h45);
          h50=fma(av2.c.yy,w0,h50);h51=fma(av2.c.yy,w1,h51);h52=fma(av2.c.yy,w2,h52);h53=fma(av2.c.yy,w3,h53);h54=fma(av2.c.yy,w4,h54);h55=fma(av2.c.yy,w5,h55);
          h60=fma(av2.d.xx,w0,h60);h61=fma(av2.d.xx,w1,h61);h62=fma(av2.d.xx,w2,h62);h63=fma(av2.d.xx,w3,h63);h64=fma(av2.d.xx,w4,h64);h65=fma(av2.d.xx,w5,h65);
          h70=fma(av2.d.yy,w0,h70);h71=fma(av2.d.yy,w1,h71);h72=fma(av2.d.yy,w2,h72);h73=fma(av2.d.yy,w3,h73);h74=fma(av2.d.yy,w4,h74);h75=fma(av2.d.yy,w5,h75);
        }
        { let w0=d0.xy; let w1=d0.zw; let w2=d1.xy; let w3=d1.zw; let w4=d2.xy; let w5=d2.zw;
          h00=fma(av3.a.xx,w0,h00);h01=fma(av3.a.xx,w1,h01);h02=fma(av3.a.xx,w2,h02);h03=fma(av3.a.xx,w3,h03);h04=fma(av3.a.xx,w4,h04);h05=fma(av3.a.xx,w5,h05);
          h10=fma(av3.a.yy,w0,h10);h11=fma(av3.a.yy,w1,h11);h12=fma(av3.a.yy,w2,h12);h13=fma(av3.a.yy,w3,h13);h14=fma(av3.a.yy,w4,h14);h15=fma(av3.a.yy,w5,h15);
          h20=fma(av3.b.xx,w0,h20);h21=fma(av3.b.xx,w1,h21);h22=fma(av3.b.xx,w2,h22);h23=fma(av3.b.xx,w3,h23);h24=fma(av3.b.xx,w4,h24);h25=fma(av3.b.xx,w5,h25);
          h30=fma(av3.b.yy,w0,h30);h31=fma(av3.b.yy,w1,h31);h32=fma(av3.b.yy,w2,h32);h33=fma(av3.b.yy,w3,h33);h34=fma(av3.b.yy,w4,h34);h35=fma(av3.b.yy,w5,h35);
          h40=fma(av3.c.xx,w0,h40);h41=fma(av3.c.xx,w1,h41);h42=fma(av3.c.xx,w2,h42);h43=fma(av3.c.xx,w3,h43);h44=fma(av3.c.xx,w4,h44);h45=fma(av3.c.xx,w5,h45);
          h50=fma(av3.c.yy,w0,h50);h51=fma(av3.c.yy,w1,h51);h52=fma(av3.c.yy,w2,h52);h53=fma(av3.c.yy,w3,h53);h54=fma(av3.c.yy,w4,h54);h55=fma(av3.c.yy,w5,h55);
          h60=fma(av3.d.xx,w0,h60);h61=fma(av3.d.xx,w1,h61);h62=fma(av3.d.xx,w2,h62);h63=fma(av3.d.xx,w3,h63);h64=fma(av3.d.xx,w4,h64);h65=fma(av3.d.xx,w5,h65);
          h70=fma(av3.d.yy,w0,h70);h71=fma(av3.d.yy,w1,h71);h72=fma(av3.d.yy,w2,h72);h73=fma(av3.d.yy,w3,h73);h74=fma(av3.d.yy,w4,h74);h75=fma(av3.d.yy,w5,h75);
        }
        wb += ws4;
      }
      f00+=vec2f(h00);f01+=vec2f(h01);f02+=vec2f(h02);f03+=vec2f(h03);f04+=vec2f(h04);f05+=vec2f(h05);
      f10+=vec2f(h10);f11+=vec2f(h11);f12+=vec2f(h12);f13+=vec2f(h13);f14+=vec2f(h14);f15+=vec2f(h15);
      f20+=vec2f(h20);f21+=vec2f(h21);f22+=vec2f(h22);f23+=vec2f(h23);f24+=vec2f(h24);f25+=vec2f(h25);
      f30+=vec2f(h30);f31+=vec2f(h31);f32+=vec2f(h32);f33+=vec2f(h33);f34+=vec2f(h34);f35+=vec2f(h35);
      f40+=vec2f(h40);f41+=vec2f(h41);f42+=vec2f(h42);f43+=vec2f(h43);f44+=vec2f(h44);f45+=vec2f(h45);
      f50+=vec2f(h50);f51+=vec2f(h51);f52+=vec2f(h52);f53+=vec2f(h53);f54+=vec2f(h54);f55+=vec2f(h55);
      f60+=vec2f(h60);f61+=vec2f(h61);f62+=vec2f(h62);f63+=vec2f(h63);f64+=vec2f(h64);f65+=vec2f(h65);
      f70+=vec2f(h70);f71+=vec2f(h71);f72+=vec2f(h72);f73+=vec2f(h73);f74+=vec2f(h74);f75+=vec2f(h75);
  }
  let d1b = load_w_row(U.wo1.w, cg); let wx = load_w_row(U.wo2.x, cg); let wy = load_w_row(U.wo2.x + 48u, cg); let d2b = W[U.wo2.y];
  let d0=dir_row_dot_f(FRow(f00,f01,f02,f03,f04,f05),d1b,wx,wy); let d1=dir_row_dot_f(FRow(f10,f11,f12,f13,f14,f15),d1b,wx,wy);
  let d2=dir_row_dot_f(FRow(f20,f21,f22,f23,f24,f25),d1b,wx,wy); let d3=dir_row_dot_f(FRow(f30,f31,f32,f33,f34,f35),d1b,wx,wy);
  let d4=dir_row_dot_f(FRow(f40,f41,f42,f43,f44,f45),d1b,wx,wy); let d5=dir_row_dot_f(FRow(f50,f51,f52,f53,f54,f55),d1b,wx,wy);
  let d6=dir_row_dot_f(FRow(f60,f61,f62,f63,f64,f65),d1b,wx,wy); let d7=dir_row_dot_f(FRow(f70,f71,f72,f73,f74,f75),d1b,wx,wy);
  let ox0=rowsum8(vec4f(d0.x,d1.x,d2.x,d3.x),t); let oy0=rowsum8(vec4f(d0.y,d1.y,d2.y,d3.y),t);
  let ox1=rowsum8(vec4f(d4.x,d5.x,d6.x,d7.x),t); let oy1=rowsum8(vec4f(d4.y,d5.y,d6.y,d7.y),t);
  let r = row0 + 8u * rg;
  if (cg == 0u) {
    if (r+0u<n){PS[ps(S_DIR,r+0u)]=vec2f(tanh_s(ox0.x+d2b.x),tanh_s(oy0.x+d2b.y));} if (r+1u<n){PS[ps(S_DIR,r+1u)]=vec2f(tanh_s(ox0.y+d2b.x),tanh_s(oy0.y+d2b.y));}
    if (r+2u<n){PS[ps(S_DIR,r+2u)]=vec2f(tanh_s(ox0.z+d2b.x),tanh_s(oy0.z+d2b.y));} if (r+3u<n){PS[ps(S_DIR,r+3u)]=vec2f(tanh_s(ox0.w+d2b.x),tanh_s(oy0.w+d2b.y));}
    if (r+4u<n){PS[ps(S_DIR,r+4u)]=vec2f(tanh_s(ox1.x+d2b.x),tanh_s(oy1.x+d2b.y));} if (r+5u<n){PS[ps(S_DIR,r+5u)]=vec2f(tanh_s(ox1.y+d2b.x),tanh_s(oy1.y+d2b.y));}
    if (r+6u<n){PS[ps(S_DIR,r+6u)]=vec2f(tanh_s(ox1.z+d2b.x),tanh_s(oy1.z+d2b.y));} if (r+7u<n){PS[ps(S_DIR,r+7u)]=vec2f(tanh_s(ox1.w+d2b.x),tanh_s(oy1.w+d2b.y));}
  }
}
// features -> encoder (e1 fp32, e2 4x24 HFMA2->fp32) -> h0 and y0 = LN1; coarse cluster ids and ranks
@compute @workgroup_size(32)
fn k_encode(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let n = N();
  let rg = t >> 3u;
  let cg = t & 7u;
  let rb = U.fo2.y;
  let rms = F[rb + R_RMS];
  let us = vec2f(F[rb + R_US], F[rb + R_US + 1u]);
  let e1b = load_w_row(U.wo0.y, cg);
  let c0 = 4u * cg; let c1 = 32u + c0; let c2 = 64u + c0;
  for (var tile = wid.x; tile < U.tl.x; tile += nwg.x) {
    let row0 = tile * ROWS;
    let i = row0 + t;
    var f0 = vec2f(0.0); var f1 = vec2f(0.0); var f2 = vec2f(0.0);
    if (i < n) {
      let xi = PS[ps(S_CAND, i)];
      for (var L = 0u; L < U.sz2.y; L++) {
        let id = u32(atomicLoad(&A[U.cmap[L] + coarse_key(L, xi)]));
        I[U.io2.y + L * n + i] = id;
        I[U.io2.z + L * n + i] = u32(atomicAdd(&A[U.ao2.x + L * n + id], 1));
      }
      f0 = soft_clip(PS[ps(S_G, i)] / rms);
      f1 = soft_clip(PS[ps(S_LG, i)] / rms);
      f2 = soft_clip(PS[ps(S_LU, i)] / us);
    }
    TF[0u * 32u + t] = f0.x; TF[1u * 32u + t] = f0.y;
    TF[2u * 32u + t] = f1.x; TF[3u * 32u + t] = f1.y;
    TF[4u * 32u + t] = f2.x; TF[5u * 32u + t] = f2.y;
    workgroupBarrier();
    var r0 = e1b; var r1 = e1b; var r2 = e1b; var r3 = e1b;
    var r4 = e1b; var r5 = e1b; var r6 = e1b; var r7 = e1b;
    let rb8 = 8u * rg;
    for (var k = 0u; k < 6u; k++) {
      let w = load_w_row(U.wo0.x + k * 48u, cg);
      let a0 = TF[k * 32u + rb8 + 0u]; let a1 = TF[k * 32u + rb8 + 1u];
      let a2 = TF[k * 32u + rb8 + 2u]; let a3 = TF[k * 32u + rb8 + 3u];
      let a4 = TF[k * 32u + rb8 + 4u]; let a5 = TF[k * 32u + rb8 + 5u];
      let a6 = TF[k * 32u + rb8 + 6u]; let a7 = TF[k * 32u + rb8 + 7u];
      r0 = FRow(fma(vec2f(a0),w.c0,r0.c0),fma(vec2f(a0),w.c1,r0.c1),fma(vec2f(a0),w.c2,r0.c2),fma(vec2f(a0),w.c3,r0.c3),fma(vec2f(a0),w.c4,r0.c4),fma(vec2f(a0),w.c5,r0.c5));
      r1 = FRow(fma(vec2f(a1),w.c0,r1.c0),fma(vec2f(a1),w.c1,r1.c1),fma(vec2f(a1),w.c2,r1.c2),fma(vec2f(a1),w.c3,r1.c3),fma(vec2f(a1),w.c4,r1.c4),fma(vec2f(a1),w.c5,r1.c5));
      r2 = FRow(fma(vec2f(a2),w.c0,r2.c0),fma(vec2f(a2),w.c1,r2.c1),fma(vec2f(a2),w.c2,r2.c2),fma(vec2f(a2),w.c3,r2.c3),fma(vec2f(a2),w.c4,r2.c4),fma(vec2f(a2),w.c5,r2.c5));
      r3 = FRow(fma(vec2f(a3),w.c0,r3.c0),fma(vec2f(a3),w.c1,r3.c1),fma(vec2f(a3),w.c2,r3.c2),fma(vec2f(a3),w.c3,r3.c3),fma(vec2f(a3),w.c4,r3.c4),fma(vec2f(a3),w.c5,r3.c5));
      r4 = FRow(fma(vec2f(a4),w.c0,r4.c0),fma(vec2f(a4),w.c1,r4.c1),fma(vec2f(a4),w.c2,r4.c2),fma(vec2f(a4),w.c3,r4.c3),fma(vec2f(a4),w.c4,r4.c4),fma(vec2f(a4),w.c5,r4.c5));
      r5 = FRow(fma(vec2f(a5),w.c0,r5.c0),fma(vec2f(a5),w.c1,r5.c1),fma(vec2f(a5),w.c2,r5.c2),fma(vec2f(a5),w.c3,r5.c3),fma(vec2f(a5),w.c4,r5.c4),fma(vec2f(a5),w.c5,r5.c5));
      r6 = FRow(fma(vec2f(a6),w.c0,r6.c0),fma(vec2f(a6),w.c1,r6.c1),fma(vec2f(a6),w.c2,r6.c2),fma(vec2f(a6),w.c3,r6.c3),fma(vec2f(a6),w.c4,r6.c4),fma(vec2f(a6),w.c5,r6.c5));
      r7 = FRow(fma(vec2f(a7),w.c0,r7.c0),fma(vec2f(a7),w.c1,r7.c1),fma(vec2f(a7),w.c2,r7.c2),fma(vec2f(a7),w.c3,r7.c3),fma(vec2f(a7),w.c4,r7.c4),fma(vec2f(a7),w.c5,r7.c5));
    }
    TA[(c0+0u)*4u+rg]=H8(vec2<f16>(f16(silu(r0.c0.x)),f16(silu(r1.c0.x))),vec2<f16>(f16(silu(r2.c0.x)),f16(silu(r3.c0.x))),vec2<f16>(f16(silu(r4.c0.x)),f16(silu(r5.c0.x))),vec2<f16>(f16(silu(r6.c0.x)),f16(silu(r7.c0.x))));
    TA[(c0+1u)*4u+rg]=H8(vec2<f16>(f16(silu(r0.c0.y)),f16(silu(r1.c0.y))),vec2<f16>(f16(silu(r2.c0.y)),f16(silu(r3.c0.y))),vec2<f16>(f16(silu(r4.c0.y)),f16(silu(r5.c0.y))),vec2<f16>(f16(silu(r6.c0.y)),f16(silu(r7.c0.y))));
    TA[(c0+2u)*4u+rg]=H8(vec2<f16>(f16(silu(r0.c1.x)),f16(silu(r1.c1.x))),vec2<f16>(f16(silu(r2.c1.x)),f16(silu(r3.c1.x))),vec2<f16>(f16(silu(r4.c1.x)),f16(silu(r5.c1.x))),vec2<f16>(f16(silu(r6.c1.x)),f16(silu(r7.c1.x))));
    TA[(c0+3u)*4u+rg]=H8(vec2<f16>(f16(silu(r0.c1.y)),f16(silu(r1.c1.y))),vec2<f16>(f16(silu(r2.c1.y)),f16(silu(r3.c1.y))),vec2<f16>(f16(silu(r4.c1.y)),f16(silu(r5.c1.y))),vec2<f16>(f16(silu(r6.c1.y)),f16(silu(r7.c1.y))));
    TA[(c1+0u)*4u+rg]=H8(vec2<f16>(f16(silu(r0.c2.x)),f16(silu(r1.c2.x))),vec2<f16>(f16(silu(r2.c2.x)),f16(silu(r3.c2.x))),vec2<f16>(f16(silu(r4.c2.x)),f16(silu(r5.c2.x))),vec2<f16>(f16(silu(r6.c2.x)),f16(silu(r7.c2.x))));
    TA[(c1+1u)*4u+rg]=H8(vec2<f16>(f16(silu(r0.c2.y)),f16(silu(r1.c2.y))),vec2<f16>(f16(silu(r2.c2.y)),f16(silu(r3.c2.y))),vec2<f16>(f16(silu(r4.c2.y)),f16(silu(r5.c2.y))),vec2<f16>(f16(silu(r6.c2.y)),f16(silu(r7.c2.y))));
    TA[(c1+2u)*4u+rg]=H8(vec2<f16>(f16(silu(r0.c3.x)),f16(silu(r1.c3.x))),vec2<f16>(f16(silu(r2.c3.x)),f16(silu(r3.c3.x))),vec2<f16>(f16(silu(r4.c3.x)),f16(silu(r5.c3.x))),vec2<f16>(f16(silu(r6.c3.x)),f16(silu(r7.c3.x))));
    TA[(c1+3u)*4u+rg]=H8(vec2<f16>(f16(silu(r0.c3.y)),f16(silu(r1.c3.y))),vec2<f16>(f16(silu(r2.c3.y)),f16(silu(r3.c3.y))),vec2<f16>(f16(silu(r4.c3.y)),f16(silu(r5.c3.y))),vec2<f16>(f16(silu(r6.c3.y)),f16(silu(r7.c3.y))));
    TA[(c2+0u)*4u+rg]=H8(vec2<f16>(f16(silu(r0.c4.x)),f16(silu(r1.c4.x))),vec2<f16>(f16(silu(r2.c4.x)),f16(silu(r3.c4.x))),vec2<f16>(f16(silu(r4.c4.x)),f16(silu(r5.c4.x))),vec2<f16>(f16(silu(r6.c4.x)),f16(silu(r7.c4.x))));
    TA[(c2+1u)*4u+rg]=H8(vec2<f16>(f16(silu(r0.c4.y)),f16(silu(r1.c4.y))),vec2<f16>(f16(silu(r2.c4.y)),f16(silu(r3.c4.y))),vec2<f16>(f16(silu(r4.c4.y)),f16(silu(r5.c4.y))),vec2<f16>(f16(silu(r6.c4.y)),f16(silu(r7.c4.y))));
    TA[(c2+2u)*4u+rg]=H8(vec2<f16>(f16(silu(r0.c5.x)),f16(silu(r1.c5.x))),vec2<f16>(f16(silu(r2.c5.x)),f16(silu(r3.c5.x))),vec2<f16>(f16(silu(r4.c5.x)),f16(silu(r5.c5.x))),vec2<f16>(f16(silu(r6.c5.x)),f16(silu(r7.c5.x))));
    TA[(c2+3u)*4u+rg]=H8(vec2<f16>(f16(silu(r0.c5.y)),f16(silu(r1.c5.y))),vec2<f16>(f16(silu(r2.c5.y)),f16(silu(r3.c5.y))),vec2<f16>(f16(silu(r4.c5.y)),f16(silu(r5.c5.y))),vec2<f16>(f16(silu(r6.c5.y)),f16(silu(r7.c5.y))));
    workgroupBarrier();
    enc_e2_ln_store(row0, n, t, rg, cg);
    workgroupBarrier();
  }
}

// fine block: h2 = block(h0)
@compute @workgroup_size(32)
fn k_block_fine(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let n = N(); let rg = t >> 3u; let cg = t & 7u;
  let o0 = U.blk[0]; let o1 = U.blk[1];
  for (var tile = wid.x; tile < U.tl.x; tile += nwg.x) {
    let row0 = tile * ROWS;
    gather_fine(U.xo.y * 2u, row0, rg, cg);
    workgroupBarrier();
    wp_ln_x_to_ta(o1.x >> 1u, o1.y, o0.z, o0.w, U.xo.x * 2u, U.xo.z * 2u, row0, n, t, rg, cg);
    workgroupBarrier();
    block_mlp_store_x(0u, U.xo.z * 2u, row0, n, rg, cg);
    workgroupBarrier();
  }
}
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

var<workgroup> cp_part: array<vec4f, 384>;
var<workgroup> cp_val: array<f32, 96>;
var<workgroup> cp_dev: array<f32, 96>;
var<workgroup> cp_count: u32;

@compute @workgroup_size(192)
fn k_coarse_pre(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let n = N();
  let L = LVL;
  if (t == 0u) { cp_count = u32(atomicLoad(&A[U.ao.y + L])); }
  let count = workgroupUniformLoad(&cp_count);
  let o0 = U.blk[3u * (1u + L)];
  let mg = t / 12u;
  let ch = t % 12u;
  let h2_ofs = U.xo.z * 2u;
  let cy_ofs = U.cy[L] * 2u;
  for (var c = wid.x; c < count; c += nwg.x) {
    let slot = L * n + c;
    let begin = I[U.io2.w + slot] + I[U.io4.x + (slot >> 12u)];
    let size = u32(atomicLoad(&A[U.ao2.x + slot]));
    var a0 = vec4f(0.0);
    var a1 = vec4f(0.0);
    for (var m = mg; m < size; m += 16u) {
      let i = I[U.io3.x + begin + m];
      let xb = h2_ofs + i * RW + 2u * ch;
      a0 += vec4f(X[xb]);
      a1 += vec4f(X[xb + 1u]);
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
      cp_dev[t] = val;
    }
    workgroupBarrier();
    if (t < 32u) { cp_dev[t] += cp_dev[t + 64u]; }
    workgroupBarrier();
    for (var o = 32u; o > 0u; o >>= 1u) {
      if (t < o) { cp_dev[t] += cp_dev[t + o]; }
      workgroupBarrier();
    }
    let mean = cp_dev[0] * (1.0 / 96.0);
    workgroupBarrier();
    if (t < 96u) { let d = val - mean; cp_dev[t] = d * d; }
    workgroupBarrier();
    if (t < 32u) { cp_dev[t] += cp_dev[t + 64u]; }
    workgroupBarrier();
    for (var o = 32u; o > 0u; o >>= 1u) {
      if (t < o) { cp_dev[t] += cp_dev[t + o]; }
      workgroupBarrier();
    }
    let rstd = inverseSqrt(cp_dev[0] * (1.0 / 96.0) + 1e-5);
    workgroupBarrier();
    if (t < 96u) {
      let g = W[o0.x + (t >> 1u)][t & 1u];
      let b = W[o0.y + (t >> 1u)][t & 1u];
      cp_val[t] = (val - mean) * rstd * g + b;
    }
    workgroupBarrier();
    if (t < 24u) {
      X[cy_ofs + c * RW + t] = vec4<f16>(f16(cp_val[4u * t]), f16(cp_val[4u * t + 1u]), f16(cp_val[4u * t + 2u]), f16(cp_val[4u * t + 3u]));
    }
    workgroupBarrier();
  }
}

var<workgroup> tile_count: u32;

// 32-row coarse block
@compute @workgroup_size(32)
fn k_coarse_block(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let L = LVL; let rg = t >> 3u; let cg = t & 7u;
  if (t == 0u) { tile_count = u32(atomicLoad(&A[U.ao.y + L])); }
  let count = workgroupUniformLoad(&tile_count);
  let o0 = U.blk[3u * (1u + L)]; let o1 = U.blk[3u * (1u + L) + 1u]; let o2 = U.blk[3u * (1u + L) + 2u];
  for (var row0 = wid.x * ROWS; row0 < count; row0 += nwg.x * ROWS) {
    gather_coarse(L, row0, count, rg, cg);
    workgroupBarrier();
    wp_ln_c_to_ta(o1.x >> 1u, o1.y, o0.z, o0.w, U.cmean[L], U.cdelta[L], row0, count, t, rg, cg);
    workgroupBarrier();
    block_mlp_put_ta_c(1u + L, U.cdelta[L], row0, count, rg, cg);
    workgroupBarrier();
    back_c_store(o2.z >> 1u, o2.w, U.cdelta[L], row0, count, rg, cg);
    workgroupBarrier();
  }
}
// 8-row coarse block (2x12 per thread, 3 KB smem -> 4x more workgroups & 4x24 FP32 accum everywhere!)
@compute @workgroup_size(32)
fn k_coarse_block_8r(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let L = LVL;
  let rg = t >> 3u;
  let cg = t & 7u;
  if (t == 0u) { tile_count = u32(atomicLoad(&A[U.ao.y + L])); }
  let count = workgroupUniformLoad(&tile_count);
  let o0 = U.blk[3u * (1u + L)];
  let o1 = U.blk[3u * (1u + L) + 1u];
  let o2 = U.blk[3u * (1u + L) + 2u];
  for (var row0 = wid.x * 8u; row0 < count; row0 += nwg.x * 8u) {
    let r = row0 + 2u * rg;
    let g0 = gather_coarse_row(L, r + 0u, count, cg);
    let g1 = gather_coarse_row(L, r + 1u, count, cg);
    put_TA2_f(g0, g1, rg, cg);
    workgroupBarrier();
    let hp = mm2_TA_f32(o1.x >> 1u, 24u, rg, cg);
    let pb = load_w_row(o1.y, cg);
    let x0 = frow_add(frow_add(load_c_row(U.cmean[L], r + 0u, count, cg), pb), hp.r0);
    let x1 = frow_add(frow_add(load_c_row(U.cmean[L], r + 1u, count, cg), pb), hp.r1);
    let m = rowsum8(vec4f(frow_sum(x0), frow_sum(x1), 0.0, 0.0), t) * (1.0 / 96.0);
    let rs = inverseSqrt(rowsum8(vec4f(frow_sqdev(x0, m.x), frow_sqdev(x1, m.y), 0.0, 0.0), t) * (1.0 / 96.0) + vec4f(1e-5));
    let gn = load_w_row(o0.z, cg); let bn = load_w_row(o0.w, cg);
    let y0 = frow_norm(x0, m.x, rs.x, gn, bn);
    let y1 = frow_norm(x1, m.y, rs.y, gn, bn);
    workgroupBarrier();
    put_TA2_f(y0, y1, rg, cg);
    workgroupBarrier();
    let z = FRow(vec2f(0.0), vec2f(0.0), vec2f(0.0), vec2f(0.0), vec2f(0.0), vec2f(0.0));
    var mlp = FFrag2(z, z);
    let w1_base = o1.z >> 1u; let w2_base = o2.x >> 1u;
    for (var c = 0u; c < 4u; c++) {
      let hc = mm2_TA_f32(w1_base + 24u * c, 96u, rg, cg);
      workgroupBarrier();
      put_TH2_gelu_f(hc, o1.w + 48u * c, rg, cg);
      workgroupBarrier();
      mlp = mm2_TH_acc(mlp, w2_base + 96u * 24u * c, 24u, rg, cg);
      workgroupBarrier();
    }
    let b2 = load_w_row(o2.y, cg);
    let out0 = frow_add(frow_add(x0, b2), mlp.r0);
    let out1 = frow_add(frow_add(x1, b2), mlp.r1);
    workgroupBarrier();
    put_TA2_f(out0, out1, rg, cg);
    workgroupBarrier();
    let hd = mm2_TA_f32(o2.z >> 1u, 24u, rg, cg);
    let bb = load_w_row(o2.w, cg);
    store_c_row(U.cdelta[L], r + 0u, count, cg, frow_add(bb, hd.r0));
    store_c_row(U.cdelta[L], r + 1u, count, cg, frow_add(bb, hd.r1));
    workgroupBarrier();
  }
}

// h4 = h2 + coarse deltas -> store h4 into h0 slot (xo.x, dead after block_fine; leaves h2 intact for check.py),
// and LN1(h4) -> y4 (xo.w). 16 particles per 128-thread workgroup!
@compute @workgroup_size(128)
fn k_post_pre(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let n = N();
  let cg = t & 7u;
  let o0 = U.blk[12];
  let g = load_w_row(o0.x, cg);
  let b = load_w_row(o0.y, cg);
  let groups = (n + 15u) >> 4u;
  for (var grp = wid.x; grp < groups; grp += nwg.x) {
    let i = grp * 16u + (t >> 3u);
    var v = load_half_row(U.xo.z * 2u, i, n, cg);
    v = add_deltas_row(v, U.sz2.y, i, cg);
    store_half_row(U.xo.x * 2u, i, n, cg, v);
    let s = frow_sum(v);
    let m = rowsum8(vec4f(s, 0.0, 0.0, 0.0), t).x * (1.0 / 96.0);
    let q = frow_sqdev(v, m);
    let rs = inverseSqrt(rowsum8(vec4f(q, 0.0, 0.0, 0.0), t).x * (1.0 / 96.0) + 1e-5);
    let y = frow_norm(v, m, rs, g, b);
    store_half_row(U.xo.w * 2u, i, n, cg, y);
  }
}

// post block, output norm, pooled output sum, direction head (100% in-place FP32, zero by-value FFrag!)
@compute @workgroup_size(32)
fn k_post_block(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let n = N(); let rg = t >> 3u; let cg = t & 7u;
  let o0 = U.blk[12]; let o1 = U.blk[13];
  for (var tile = wid.x; tile < U.tl.x; tile += nwg.x) {
    let row0 = tile * ROWS;
    gather_fine(U.xo.w * 2u, row0, rg, cg);
    workgroupBarrier();
    wp_ln_x_to_ta(o1.x >> 1u, o1.y, o0.z, o0.w, U.xo.x * 2u, U.xo.x * 2u, row0, n, t, rg, cg);
    workgroupBarrier();
    block_mlp_post_pool_ta(U.xo.x * 2u, row0, n, wid.x, tile, t, rg, cg);
    workgroupBarrier();
    dir_head_store(row0, n, t, rg, cg);
    workgroupBarrier();
  }
}
var<workgroup> sc_part: array<f32, 192>;
var<workgroup> sc_pool: array<f32, 96>;
var<workgroup> sc_hid: array<f32, 96>;
var<workgroup> sc_out: array<f32, 64>;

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
