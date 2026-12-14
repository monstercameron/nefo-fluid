// MAC-grid FLIP / APIC liquid for the glass fish tank (tank3d_flip.html), plus the same heightfield, caustic, foam,
// ripple and rigid-body code paths as the PBF tank (pbf3d.wgsl), so the renderer (tank3d_flip_render.wgsl) reads the
// same buffers. Everything stays on the GPU; the host writes uniforms, pokes and dropped bodies, and reads a small stats
// block and a slosh-history ring a few times a second.
//
// Grid: nx x ny x nz cells (hx = W / nx, hz = D / nz, hy about the same), staggered (MAC) velocities on the faces. The
// glass panes and the floor are grid faces, so free slip is exact: u_n = 0 on those faces, tangential faces free.
//
// Per substep:
//   body predict (x* = x + v dt; clears the fluid -> body force sums)
//   -> clear -> P2G (trilinear, atomic fixed point: sum w v and sum w per face, sum w per cell; APIC adds C (x_f - x_p))
//   -> normalise (u = sum w v / sum w, saved as u_old; cell volume fraction f = sum w Vp / V_cell)
//   -> columns: the free surface as a column level set phi = y - h(x, z), h = hy * sum of f from the floor up to the
//      first two-cell gap (droplets above it do not count; a body in the column counts as full). Because trilinear
//      weights are a partition of unity, h is exactly the column's water volume and moves continuously with the
//      particles, so the surface has no sub-cell bias. Cells: liquid (y_c < h), air, or solid (inside a body)
//   -> face prep (walls and bodies: prescribed normal velocity; gravity on the v faces)
//   -> RHS: div u - kappa (f - 1) / dt (a light volume correction in the interior, with a dead band)
//   -> red-black SOR on Lap q = RHS (q = p dt / rho), warm-started from the last substep. Ghost fluid at the free
//      surface (Gibou / Enright): an air neighbour adds 1 / (theta h^2) to the diagonal, theta = phi_l / (phi_l - phi_a)
//   -> project (u -= grad q on faces next to liquid; the pressure on the body faces is summed as a force on the body)
//   -> extrapolate two layers of liquid velocity into the air faces
//   -> G2P (FLIP blend u_p = a (u_p + u - u_old) + (1 - a) u, or APIC u_p = u, C = grad u) and RK2 advection through
//      the grid velocity, with an anti-clustering shift down the gradient of the excess volume fraction
//   -> body resolve (pressure force with an added-mass stabiliser, gravity, glass and body contacts).
// Then stats, the slosh probe (column heights) and the render heightfield maps.

const S_X: u32 = 0u;    // positions (w = foam)
const S_V: u32 = 1u;    // velocities
const S_C0: u32 = 2u;   // APIC affine matrix rows: C0 = grad u, C1 = grad v, C2 = grad w

const NBODY: u32 = 8u;
const BSTRIDE: u32 = 32u;
const VSCALE: f32 = 4194304.0;   // 2^22: fixed point of the P2G sums (velocity, weight, volume)
const FSCALE: f32 = 1.0e4;       // fixed point of the fluid -> body force sums (N, N m)
const T_AIR: f32 = 0.0;
const T_LIQ: f32 = 1.0;          // cell types (in G): 0 air, 1 liquid, 2 + b inside body b
const F_FREE: f32 = 0.0;
const F_LIQ: f32 = 1.0;          // face types: 0 free (air), 1 next to liquid, 2 solid (glass or body)
const F_SOLID: f32 = 2.0;

// counters in A at U.ao.w
const C_STEP: u32 = 0u;     // substeps since reset

// scalars in F at U.fo.x (the renderer reads 12..14; slots 0..29 match pbf3d.wgsl)
const EX_KE: u32 = 0u;
const EX_MY: u32 = 1u;
const EX_VMAX: u32 = 2u;
const EX_DENS: u32 = 3u;     // mean volume fraction at the particles of the lower half
const EX_SPRAY: u32 = 4u;
const EX_HRMS: u32 = 11u;
const EX_HMIN: u32 = 12u;
const EX_HMAX: u32 = 13u;
const EX_HMEAN: u32 = 14u;
const EX_FOAM: u32 = 15u;
const EX_POKE: u32 = 16u;    // host: centre xyz, radius, direction xyz, speed (m/s), outward burst (m/s)
const EX_HSLOPE: u32 = 25u;
const EX_RIPPLE: u32 = 26u;  // host: ripple kick centre x, z, radius, depth (m)
const EX_RES_MAX: u32 = 30u; // pressure residual after the last solve: max |r|, rms r, max |rhs|
const EX_RES_RMS: u32 = 31u;
const EX_RHS_MAX: u32 = 32u;
const EX_FINT: u32 = 33u;    // mean volume fraction of interior liquid cells (no air neighbour)
const EX_HL: u32 = 34u;      // column surface height, left end (x = hx / 2), mean over z
const EX_HR: u32 = 35u;      // right end
const EX_A1: u32 = 36u;      // first slosh mode amplitude at the ends: 2 sum h cos(pi x / W) / nx (mean over z)
const EX_HCOL: u32 = 37u;    // mean column height
const EX_LIQ: u32 = 38u;     // liquid cells
const EX_FMAX: u32 = 39u;    // max volume fraction of a liquid cell
const EX_FORCE: u32 = 40u;   // body 0 pressure force y (N), for the coupling check
const EX_VOCC: u32 = 41u;    // occupied volume sum min(f, 1) V_cell over the particle volume n Vp (clustering lowers it)

struct Params {
  sz: vec4u,     // n, workgroups over n, substeps, mode (0 FLIP/PIC blend, 1 APIC)
  gd: vec4u,     // nx, ny, nz, cells
  gf: vec4u,     // nu, nv, nw, faces
  go: vec4u,     // G: u_old (= faces), pressure q, volume fraction, rhs
  go2: vec4u,    // G: cell type, face type, extrapolation mark, column heights
  ao: vec4u,     // A: weight sums (= faces), cell volume sums, body force sums, counters
  fo: vec4u,     // F: scalars, bodies, bulk (per particle), dens (per particle)
  fo2: vec4u,    // F: stats partials, slosh history ring, ring length, residual partials
  hf: vec4u,     // heightfield nx, nz, blur radius (cells), columns (nx nz)
  h: vec4f,      // hx, hy, hz, dt
  ih: vec4f,     // 1 / hx, 1 / hy, 1 / hz, 1 / dt
  ph: vec4f,     // gravity, FLIP fraction, SOR omega, Vp / V_cell
  ph2: vec4f,    // tank W, tank D, max speed, volume correction kappa
  ph3: vec4f,    // anti-clustering gamma, volume dead band, theta min, grid top y
  ph4: vec4f,    // particle spacing s, rest depth, 1 / n, body margin (m)
  ph5: vec4f,    // foam v0, 1 / (v1 - v0), foam decay per substep, bulk threshold (spray below)
  ph6: vec4f,    // body linear drag (1/s), angular drag (1/s), added-mass coefficient, water density
  hf2: vec4f,    // heightfield cell x, cell z, splat radius, blur sigma (cells)
  hf3: vec4f,    // splat half-height (top particle to surface), refraction 1 / 1.33, caustic max, surface band
}

@group(0) @binding(0) var<uniform> U: Params;
@group(0) @binding(1) var<storage, read_write> PS: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> G: array<f32>;
@group(0) @binding(3) var<storage, read_write> A: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> F: array<f32>;
@group(0) @binding(5) var<storage, read_write> HFA: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> HF: array<vec4f>;

override COLOR: u32 = 0u;   // SOR: red (0) or black (1) cells, (i + j + k) & 1
override LAYER: u32 = 1u;   // extrapolation layer

fn N() -> u32 { return U.sz.x; }
fn ps(seg: u32, i: u32) -> u32 { return seg * U.sz.x + i; }

// ------------------------------------------------------------------------------------------- grid indexing

fn gdims() -> vec3i { return vec3i(i32(U.gd.x), i32(U.gd.y), i32(U.gd.z)); }
fn fdims(a: u32) -> vec3i { var d = gdims(); d[a] = d[a] + 1; return d; }
fn foff(a: u32) -> u32 { return select(select(U.gf.x + U.gf.y, U.gf.x, a == 1u), 0u, a == 0u); }
fn foffv(a: u32) -> vec3f { var o = vec3f(0.5); o[a] = 0.0; return o; }   // face a's grid offset in cells
fn lin(c: vec3i, d: vec3i) -> u32 { return u32((c.z * d.y + c.y) * d.x + c.x); }
fn cidx(c: vec3i) -> u32 { return lin(c, gdims()); }
fn fidx(a: u32, c: vec3i) -> u32 { return foff(a) + lin(c, fdims(a)); }
fn unlin(l: u32, d: vec3i) -> vec3i {
  let x = i32(l % u32(d.x));
  let r = i32(l / u32(d.x));
  return vec3i(x, r % d.y, r / d.y);
}
fn face_axis(f: u32) -> u32 { return select(select(2u, 1u, f < U.gf.x + U.gf.y), 0u, f < U.gf.x); }
fn ctype(c: vec3i) -> f32 { return G[U.go2.x + cidx(c)]; }
fn colh(c: vec3i) -> f32 { return G[U.go2.w + u32(c.z * i32(U.gd.x) + c.x)]; }
fn cell_center(c: vec3i) -> vec3f { return (vec3f(c) + 0.5) * U.h.xyz; }
fn face_pos(a: u32, c: vec3i) -> vec3f { return (vec3f(c) + foffv(a)) * U.h.xyz; }

// trilinear stencil of x on a grid with node offset `off` (cells) and dims d, nodes clamped into the grid: a clamped
// pair folds onto one node (weights add, gradients cancel), the mirror of a free-slip wall
struct St { i0: vec3i, i1: vec3i, f: vec3f, d: vec3i, base: u32, off: vec3f }

fn stencil(x: vec3f, off: vec3f, d: vec3i, base: u32) -> St {
  var s: St;
  let g = x * U.ih.xyz - off;
  let b = floor(g);
  s.f = g - b;
  let bi = vec3i(b);
  s.i0 = clamp(bi, vec3i(0), d - 1);
  s.i1 = clamp(bi + 1, vec3i(0), d - 1);
  s.d = d;
  s.base = base;
  s.off = off;
  return s;
}
fn st_hi(k: u32) -> vec3<bool> { return vec3<bool>((k & 1u) != 0u, (k & 2u) != 0u, (k & 4u) != 0u); }
fn st_node(s: St, k: u32) -> vec3i { return select(s.i0, s.i1, st_hi(k)); }
fn st_idx(s: St, k: u32) -> u32 { return s.base + lin(st_node(s, k), s.d); }
fn st_w(s: St, k: u32) -> f32 { let w = select(1.0 - s.f, s.f, st_hi(k)); return w.x * w.y * w.z; }
fn st_dw(s: St, k: u32) -> vec3f {
  let w = select(1.0 - s.f, s.f, st_hi(k));
  let d = select(vec3f(-1.0), vec3f(1.0), st_hi(k)) * U.ih.xyz;
  return vec3f(d.x * w.y * w.z, w.x * d.y * w.z, w.x * w.y * d.z);
}
fn st_pos(s: St, k: u32) -> vec3f { return (vec3f(st_node(s, k)) + s.off) * U.h.xyz; }

fn face_st(x: vec3f, a: u32) -> St { return stencil(x, foffv(a), fdims(a), foff(a)); }

// grid velocity at x (base 0: current, U.go.x: u_old)
fn sample_vel(x: vec3f, base: u32) -> vec3f {
  var u = vec3f(0.0);
  for (var a = 0u; a < 3u; a++) {
    let s = face_st(x, a);
    var acc = 0.0;
    for (var k = 0u; k < 8u; k++) { acc += st_w(s, k) * G[base + st_idx(s, k)]; }
    u[a] = acc;
  }
  return u;
}

// ------------------------------------------------------------------------------------------- bodies

fn bbase(b: u32) -> u32 { return U.fo.y + b * BSTRIDE; }
fn btype(b: u32) -> f32 { return F[bbase(b) + 3u]; }
fn bpred(b: u32) -> vec3f { let o = bbase(b) + 24u; return vec3f(F[o], F[o + 1u], F[o + 2u]); }
fn bquat(b: u32) -> vec4f { let o = bbase(b) + 28u; return vec4f(F[o], F[o + 1u], F[o + 2u], F[o + 3u]); }
fn bbound(b: u32) -> f32 { return F[bbase(b) + 15u]; }

fn qrot(q: vec4f, v: vec3f) -> vec3f {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}
fn qinv(q: vec4f) -> vec4f { return vec4f(-q.xyz, q.w); }
fn qmul(a: vec4f, b: vec4f) -> vec4f {
  return vec4f(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

// signed distance of p to body b at its predicted pose and the outward unit normal: (d, n)
fn body_sdf(b: u32, p: vec3f) -> vec4f {
  let o = bbase(b);
  let c = bpred(b);
  if (F[o + 3u] < 1.5) {   // sphere
    let r = p - c;
    let l = length(r);
    return vec4f(l - F[o + 15u], r / max(l, 1e-9));
  }
  let q = bquat(b);
  let he = vec3f(F[o + 16u], F[o + 17u], F[o + 18u]);
  let pl = qrot(qinv(q), p - c);
  let e = abs(pl) - he;
  let sg = select(vec3f(-1.0), vec3f(1.0), pl >= vec3f(0.0));
  var d: f32;
  var nl: vec3f;
  if (any(e > vec3f(0.0))) {
    let m = max(e, vec3f(0.0));
    d = length(m);
    nl = sg * m / max(d, 1e-9);
  } else if (e.x >= e.y && e.x >= e.z) {
    d = e.x; nl = vec3f(sg.x, 0.0, 0.0);
  } else if (e.y >= e.z) {
    d = e.y; nl = vec3f(0.0, sg.y, 0.0);
  } else {
    d = e.z; nl = vec3f(0.0, 0.0, sg.z);
  }
  return vec4f(d, qrot(q, nl));
}

fn body_near(b: u32, p: vec3f, margin: f32) -> bool {
  if (btype(b) < 0.5) { return false; }
  let r = bbound(b) + margin;
  let d = p - bpred(b);
  return dot(d, d) < r * r;
}

fn body_at(p: vec3f) -> i32 {   // the body whose interior holds p, or -1
  for (var b = 0u; b < NBODY; b++) {
    if (!body_near(b, p, 0.0)) { continue; }
    if (body_sdf(b, p).x < 0.0) { return i32(b); }
  }
  return -1;
}

fn body_vel_at(b: u32, p: vec3f) -> vec3f {
  let o = bbase(b);
  let v = vec3f(F[o + 4u], F[o + 5u], F[o + 6u]);
  let w = vec3f(F[o + 12u], F[o + 13u], F[o + 14u]);
  return v + cross(w, p - bpred(b));
}

// ------------------------------------------------------------------------------------------- frame

// poke before the frame (held for a few frames by the host): particle v pulled toward speed * dir + burst * outward
// with weight (1 - r / R)^2 (as pbf3d.wgsl)
@compute @workgroup_size(256)
fn k_poke(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let e = U.fo.x + EX_POKE;
  let c = vec3f(F[e], F[e + 1u], F[e + 2u]);
  let R = F[e + 3u];
  let d = PS[ps(S_X, i)].xyz - c;
  let r = length(d);
  if (r >= R) { return; }
  let w = (1.0 - r / R) * (1.0 - r / R);
  let dir = vec3f(F[e + 4u], F[e + 5u], F[e + 6u]);
  let v = PS[ps(S_V, i)];
  let goal = F[e + 7u] * dir + F[e + 8u] * d / max(r, 1e-6);
  PS[ps(S_V, i)] = vec4f(v.xyz + w * (goal - v.xyz), v.w);
}

// one thread: bodies x* = x + v dt, q* (drag when wet); clear the force sums; count the substep
@compute @workgroup_size(64)
fn k_body_predict(@builtin(local_invocation_index) t: u32) {
  if (t == 0u) { atomicAdd(&A[U.ao.w + C_STEP], 1); }
  if (t >= NBODY) { return; }
  let b = t;
  let o = bbase(b);
  for (var k = 0u; k < 6u; k++) { atomicStore(&A[U.ao.z + 6u * b + k], 0); }
  if (F[o + 3u] < 0.5) { return; }
  let dt = U.h.w;
  var x = vec3f(F[o], F[o + 1u], F[o + 2u]);
  var v = vec3f(F[o + 4u], F[o + 5u], F[o + 6u]);
  var w = vec3f(F[o + 12u], F[o + 13u], F[o + 14u]);
  var q = vec4f(F[o + 8u], F[o + 9u], F[o + 10u], F[o + 11u]);
  // light drag near or under the water line (form drag and viscosity the coarse grid under-resolves)
  let wet = clamp((U.ph4.y + bbound(b) - x.y) / (2.0 * bbound(b)), 0.0, 1.0);
  v *= 1.0 / (1.0 + U.ph6.x * wet * dt);
  w *= 1.0 / (1.0 + U.ph6.y * (0.25 + wet) * dt);
  x += v * dt;
  q = normalize(q + 0.5 * dt * qmul(vec4f(w, 0.0), q));
  F[o + 4u] = v.x; F[o + 5u] = v.y; F[o + 6u] = v.z;
  F[o + 12u] = w.x; F[o + 13u] = w.y; F[o + 14u] = w.z;
  F[o + 24u] = x.x; F[o + 25u] = x.y; F[o + 26u] = x.z;
  F[o + 28u] = q.x; F[o + 29u] = q.y; F[o + 30u] = q.z; F[o + 31u] = q.w;
}

// zero the P2G sums: [0, faces) sum w v, [faces, 2 faces) sum w, then cells sum w
@compute @workgroup_size(256)
fn k_clear(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < 2u * U.gf.w + U.gd.w) { atomicStore(&A[gid.x], 0); }
}

// P2G: trilinear weights to the 8 faces of each component (FLIP: w u_p; APIC: w (u_p + C (x_f - x_p))) and to the 8
// cell centres (volume)
@compute @workgroup_size(256)
fn k_p2g(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let x = PS[ps(S_X, i)].xyz;
  let v = PS[ps(S_V, i)].xyz;
  let apic = U.sz.w == 1u;
  for (var a = 0u; a < 3u; a++) {
    let s = face_st(x, a);
    let C = PS[ps(S_C0 + a, i)].xyz;
    for (var k = 0u; k < 8u; k++) {
      let w = st_w(s, k);
      if (w <= 0.0) { continue; }
      var val = v[a];
      if (apic) { val += dot(C, st_pos(s, k) - x); }
      val = clamp(val, -12.0, 12.0);
      let f = st_idx(s, k);
      atomicAdd(&A[f], i32(round(w * val * VSCALE)));
      atomicAdd(&A[U.ao.x + f], i32(round(w * VSCALE)));
    }
  }
  let s = stencil(x, vec3f(0.5), gdims(), 0u);
  for (var k = 0u; k < 8u; k++) {
    let w = st_w(s, k);
    if (w > 0.0) { atomicAdd(&A[U.ao.y + st_idx(s, k)], i32(round(w * VSCALE))); }
  }
}

// u = sum w u / sum w (0 where no particle reaches), saved as u_old
@compute @workgroup_size(256)
fn k_norm_faces(@builtin(global_invocation_id) gid: vec3u) {
  let f = gid.x;
  if (f >= U.gf.w) { return; }
  let wt = atomicLoad(&A[U.ao.x + f]);
  var u = 0.0;
  if (wt > 0) { u = f32(atomicLoad(&A[f])) / f32(wt); }
  G[f] = u;
  G[U.go.x + f] = u;
}

@compute @workgroup_size(256)
fn k_norm_cells(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  if (c >= U.gd.w) { return; }
  G[U.go.z + c] = f32(atomicLoad(&A[U.ao.y + c])) / VSCALE * U.ph.w;
}

// one thread per column: the surface height h (column water volume / area) and the cell types
@compute @workgroup_size(64)
fn k_columns(@builtin(global_invocation_id) gid: vec3u) {
  let col = gid.x;
  if (col >= U.hf.w) { return; }
  let nx = i32(U.gd.x);
  let ny = i32(U.gd.y);
  let ix = i32(col) % nx;
  let iz = i32(col) / nx;
  var sum = 0.0;
  var gap = 0;
  for (var j = 0; j < ny; j++) {
    let c = vec3i(ix, j, iz);
    let b = body_at(cell_center(c));
    if (b >= 0) {
      G[U.go2.x + cidx(c)] = 2.0 + f32(b);
      if (gap == 0) { sum += 1.0; }
      continue;
    }
    if (gap >= 2) { continue; }
    let f = G[U.go.z + cidx(c)];
    if (f < 0.02) { gap++; } else { gap = 0; sum += f; }
  }
  let h = sum * U.h.y;
  G[U.go2.w + col] = h;
  for (var j = 0; j < ny; j++) {
    let c = vec3i(ix, j, iz);
    let k = U.go2.x + cidx(c);
    if (G[k] >= 2.0 && body_at(cell_center(c)) >= 0) { continue; }
    G[k] = select(T_AIR, T_LIQ, (f32(j) + 0.5) * U.h.y < h);
  }
}

// face types and prescribed velocities (glass, floor and bodies), gravity on the free v faces, extrapolation marks
@compute @workgroup_size(256)
fn k_face_prep(@builtin(global_invocation_id) gid: vec3u) {
  let f = gid.x;
  if (f >= U.gf.w) { return; }
  let a = face_axis(f);
  let d = fdims(a);
  let c = unlin(f - foff(a), d);
  let n = d[a] - 1;   // cells along a
  var lo = c;
  lo[a] = lo[a] - 1;
  var ft = F_FREE;
  var u = G[f];
  if (c[a] == 0 || (c[a] == n && a != 1u)) {   // a glass pane or the floor: u_n = 0
    ft = F_SOLID;
    u = 0.0;
  } else {
    let tl = ctype(lo);
    var th = T_AIR;
    if (c[a] < n) { th = ctype(c); }
    if (tl >= 2.0 || th >= 2.0) {
      let b = u32(select(tl, th, th >= 2.0) - 2.0);
      ft = F_SOLID;
      u = body_vel_at(b, face_pos(a, c))[a];
    } else {
      if (tl == T_LIQ || th == T_LIQ) { ft = F_LIQ; }
      if (a == 1u) { u -= U.ph.x * U.h.w; }
    }
  }
  G[f] = u;
  G[U.go2.y + f] = ft;
  G[U.go2.z + f] = select(select(255.0, 0.0, ft == F_LIQ), 254.0, ft == F_SOLID);
}

// ghost-fluid fraction of the way from liquid cell l to the surface toward air cell n
fn phi(c: vec3i) -> f32 { return (f32(c.y) + 0.5) * U.h.y - colh(c); }
fn theta(l: vec3i, n: vec3i) -> f32 {
  let pl = phi(l);
  let pa = phi(n);
  return clamp(pl / min(pl - pa, -1e-9), U.ph3.z, 1.0);
}

// one row of the ghost-fluid Laplacian: (sum c_n q_n over liquid neighbours, diagonal)
fn lap_row(c: vec3i) -> vec2f {
  var s = 0.0;
  var dg = 0.0;
  let dims = gdims();
  for (var a = 0u; a < 3u; a++) {
    let k = U.ih[a] * U.ih[a];
    for (var sg = -1; sg <= 1; sg += 2) {
      var n = c;
      n[a] = n[a] + sg;
      if (n[a] < 0 || n[a] >= dims[a]) {
        if (a == 1u && n.y >= dims.y) { dg += k; }   // open top of the grid
        continue;
      }
      let t = ctype(n);
      if (t == T_LIQ) { dg += k; s += k * G[U.go.y + cidx(n)]; }
      else if (t == T_AIR) { dg += k / theta(c, n); }
    }
  }
  return vec2f(s, dg);
}

fn is_interior(c: vec3i) -> bool {   // a liquid cell with no air neighbour
  let dims = gdims();
  if (c.y + 1 >= dims.y) { return false; }   // the open top of the grid
  var ok = true;
  for (var k = 0u; k < 6u; k++) {
    let a = k >> 1u;
    var n = c;
    n[a] = n[a] + select(-1, 1, (k & 1u) != 0u);
    let inside = n[a] >= 0 && n[a] < dims[a];
    if (inside) { ok = ok && ctype(n) != T_AIR; }
  }
  return ok;
}

// rhs = div u - kappa (f - 1) / dt on interior liquid cells (dead band); q = 0 outside the liquid
@compute @workgroup_size(256)
fn k_rhs(@builtin(global_invocation_id) gid: vec3u) {
  let ci = gid.x;
  if (ci >= U.gd.w) { return; }
  let c = unlin(ci, gdims());
  if (ctype(c) != T_LIQ) { G[U.go.w + ci] = 0.0; G[U.go.y + ci] = 0.0; return; }
  var div = 0.0;
  for (var a = 0u; a < 3u; a++) {
    var hi = c;
    hi[a] = hi[a] + 1;
    div += (G[fidx(a, hi)] - G[fidx(a, c)]) * U.ih[a];
  }
  if (is_interior(c)) {
    let e = G[U.go.z + ci] - 1.0;
    let corr = sign(e) * max(abs(e) - U.ph3.y, 0.0);
    div -= U.ph2.w * clamp(corr, -0.5, 0.5) * U.ih.w;
  }
  G[U.go.w + ci] = div;
}

// red-black SOR sweep on Lap q = rhs, q_i = (sum c_n q_n - rhs_i) / diag_i
@compute @workgroup_size(256)
fn k_sor(@builtin(global_invocation_id) gid: vec3u) {
  let ci = gid.x;
  if (ci >= U.gd.w) { return; }
  let c = unlin(ci, gdims());
  if (((c.x + c.y + c.z) & 1) != i32(COLOR)) { return; }
  if (ctype(c) != T_LIQ) { return; }
  let r = lap_row(c);
  let q = (r.x - G[U.go.w + ci]) / r.y;
  G[U.go.y + ci] = mix(G[U.go.y + ci], q, U.ph.z);
}

var<workgroup> st: array<array<f32, 256>, 6>;

// residual of the last solve and interior volume fraction: per-workgroup partials (max |r|, sum r^2, max |rhs|, cells,
// sum f interior, interior cells)
@compute @workgroup_size(256)
fn k_resid(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) t: u32,
           @builtin(workgroup_id) wid: vec3u) {
  let ci = gid.x;
  var v = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  if (ci < U.gd.w) {
    let c = unlin(ci, gdims());
    if (ctype(c) == T_LIQ) {
      let row = lap_row(c);
      let rhs = G[U.go.w + ci];
      let r = rhs - (row.x - row.y * G[U.go.y + ci]);
      v[0] = abs(r); v[1] = r * r; v[2] = abs(rhs); v[3] = 1.0;
      if (is_interior(c)) { v[4] = G[U.go.z + ci]; v[5] = 1.0; }
    }
  }
  for (var k = 0u; k < 6u; k++) { st[k][t] = v[k]; }
  workgroupBarrier();
  for (var o = 128u; o > 0u; o >>= 1u) {
    if (t < o) {
      st[0][t] = max(st[0][t], st[0][t + o]);
      st[1][t] += st[1][t + o];
      st[2][t] = max(st[2][t], st[2][t + o]);
      st[3][t] += st[3][t + o];
      st[4][t] += st[4][t + o];
      st[5][t] += st[5][t + o];
    }
    workgroupBarrier();
  }
  if (t == 0u) {
    let p = U.fo2.w + 6u * wid.x;
    for (var k = 0u; k < 6u; k++) { F[p + k] = st[k][0]; }
  }
}

@compute @workgroup_size(256)
fn k_resid_total(@builtin(local_invocation_index) t: u32) {
  var v = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  let nwg = (U.gd.w + 255u) / 256u;
  for (var b = t; b < nwg; b += 256u) {
    let p = U.fo2.w + 6u * b;
    v[0] = max(v[0], F[p]); v[1] += F[p + 1u]; v[2] = max(v[2], F[p + 2u]);
    v[3] += F[p + 3u]; v[4] += F[p + 4u]; v[5] += F[p + 5u];
  }
  for (var k = 0u; k < 6u; k++) { st[k][t] = v[k]; }
  workgroupBarrier();
  for (var o = 128u; o > 0u; o >>= 1u) {
    if (t < o) {
      st[0][t] = max(st[0][t], st[0][t + o]);
      st[1][t] += st[1][t + o];
      st[2][t] = max(st[2][t], st[2][t + o]);
      st[3][t] += st[3][t + o];
      st[4][t] += st[4][t + o];
      st[5][t] += st[5][t + o];
    }
    workgroupBarrier();
  }
  if (t == 0u) {
    let e = U.fo.x;
    F[e + EX_RES_MAX] = st[0][0];
    F[e + EX_RES_RMS] = sqrt(st[1][0] / max(st[3][0], 1.0));
    F[e + EX_RHS_MAX] = st[2][0];
    F[e + EX_LIQ] = st[3][0];
    F[e + EX_FINT] = st[4][0] / max(st[5][0], 1.0);
  }
}

// q on one side of a face: the cell's own value if liquid, the ghost value q_l (1 - 1 / theta) if air
fn q_side(c: vec3i, other: vec3i, inside: bool) -> f32 {
  if (!inside) { return 0.0; }
  let t = ctype(c);
  if (t == T_LIQ) { return G[U.go.y + cidx(c)]; }
  let ql = G[U.go.y + cidx(other)];
  return ql * (1.0 - 1.0 / theta(other, c));
}

// u -= grad q on the faces next to liquid; the pressure p = rho q / dt on a liquid cell's face against a body is
// summed as a force (and torque) on that body
@compute @workgroup_size(256)
fn k_project(@builtin(global_invocation_id) gid: vec3u) {
  let f = gid.x;
  if (f >= U.gf.w) { return; }
  let a = face_axis(f);
  let d = fdims(a);
  let c = unlin(f - foff(a), d);
  let n = d[a] - 1;
  var lo = c;
  lo[a] = lo[a] - 1;
  let ft = G[U.go2.y + f];
  if (ft == F_LIQ) {
    let hi_in = c[a] < n;
    let qh = q_side(c, lo, hi_in);
    let ql = q_side(lo, c, true);
    G[f] = G[f] - (qh - ql) * U.ih[a];
    return;
  }
  if (ft != F_SOLID || c[a] == 0 || c[a] >= n) { return; }
  let tl = ctype(lo);
  let th = ctype(c);
  var b = 0u;
  var sgn = 0.0;
  var q = 0.0;
  if (tl == T_LIQ && th >= 2.0) { b = u32(th - 2.0); sgn = 1.0; q = G[U.go.y + cidx(lo)]; }
  else if (th == T_LIQ && tl >= 2.0) { b = u32(tl - 2.0); sgn = -1.0; q = G[U.go.y + cidx(c)]; }
  else { return; }
  let area = U.h.x * U.h.y * U.h.z * U.ih[a];
  var fv = vec3f(0.0);
  fv[a] = sgn * U.ph6.w * q * U.ih.w * area;
  let tq = cross(face_pos(a, c) - bpred(b), fv);
  let base = U.ao.z + 6u * b;
  atomicAdd(&A[base + 0u], i32(round(fv.x * FSCALE)));
  atomicAdd(&A[base + 1u], i32(round(fv.y * FSCALE)));
  atomicAdd(&A[base + 2u], i32(round(fv.z * FSCALE)));
  atomicAdd(&A[base + 3u], i32(round(tq.x * FSCALE)));
  atomicAdd(&A[base + 4u], i32(round(tq.y * FSCALE)));
  atomicAdd(&A[base + 5u], i32(round(tq.z * FSCALE)));
}

// one layer of velocity extrapolation into the free faces: the mean of the same-component neighbours already valid
// (mark < LAYER); solid faces are never sources
@compute @workgroup_size(256)
fn k_extrap(@builtin(global_invocation_id) gid: vec3u) {
  let f = gid.x;
  if (f >= U.gf.w) { return; }
  if (G[U.go2.z + f] != 255.0) { return; }
  let a = face_axis(f);
  let d = fdims(a);
  let c = unlin(f - foff(a), d);
  var s = 0.0;
  var cnt = 0.0;
  for (var b = 0u; b < 3u; b++) {
    for (var sg = -1; sg <= 1; sg += 2) {
      var n = c;
      n[b] = n[b] + sg;
      if (n[b] < 0 || n[b] >= d[b]) { continue; }
      let g = foff(a) + lin(n, d);
      if (G[U.go2.z + g] < f32(LAYER)) { s += G[g]; cnt += 1.0; }
    }
  }
  if (cnt > 0.0) {
    G[f] = s / cnt;
    G[U.go2.z + f] = f32(LAYER);
  }
}

// volume fraction at x (trilinear) and the gradient of its excess over 1 + dead band
fn frac_at(x: vec3f) -> vec4f {
  let s = stencil(x, vec3f(0.5), gdims(), U.go.z);
  var f = 0.0;
  var g = vec3f(0.0);
  for (var k = 0u; k < 8u; k++) {
    let v = G[st_idx(s, k)];
    f += st_w(s, k) * v;
    g += st_dw(s, k) * max(v - 1.0 - U.ph3.y, 0.0);
  }
  return vec4f(f, g);
}

fn clamp_tank(p: vec3f) -> vec3f {
  let e = 0.002 * U.h.x;
  return vec3f(clamp(p.x, e, U.ph2.x - e), clamp(p.y, e, U.ph3.w - e), clamp(p.z, e, U.ph2.y - e));
}

// G2P (FLIP blend or APIC), foam, bulk-ness, then RK2 advection through the grid velocity, the anti-clustering shift,
// and the push out of bodies and glass
@compute @workgroup_size(256)
fn k_g2p(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let x4 = PS[ps(S_X, i)];
  let x = x4.xyz;
  let vp = PS[ps(S_V, i)].xyz;
  var pic = vec3f(0.0);
  var dflip = vec3f(0.0);
  for (var a = 0u; a < 3u; a++) {
    let s = face_st(x, a);
    var un = 0.0;
    var uo = 0.0;
    var C = vec3f(0.0);
    for (var k = 0u; k < 8u; k++) {
      let id = st_idx(s, k);
      let w = st_w(s, k);
      let g = G[id];
      un += w * g;
      uo += w * G[U.go.x + id];
      C += st_dw(s, k) * g;
    }
    pic[a] = un;
    dflip[a] = un - uo;
    PS[ps(S_C0 + a, i)] = vec4f(C, 0.0);
  }
  var v = pic;
  if (U.sz.w == 0u) { v = U.ph.y * (vp + dflip) + (1.0 - U.ph.y) * pic; }
  let sp = length(v);
  if (sp > U.ph2.z) { v *= U.ph2.z / sp; }
  PS[ps(S_V, i)] = vec4f(v, 0.0);
  // bulk-ness = volume fraction at the particle (1 inside, about 0.5 on the surface, near 0 for a droplet)
  let fr = frac_at(x);
  F[U.fo.z + i] = fr.x;
  F[U.fo.w + i] = fr.x;
  let surface = clamp((0.95 - fr.x) / 0.35, 0.0, 1.0);
  let gen = clamp((length(v) - U.ph5.x) * U.ph5.y, 0.0, 1.0) * surface;
  let foam = max(x4.w * U.ph5.z, gen);
  // RK2 (midpoint) through the projected grid velocity
  let dt = U.h.w;
  let x1 = clamp_tank(x + 0.5 * dt * pic);
  var p = x + dt * sample_vel(x1, 0u);
  // anti-clustering: move down the gradient of the excess volume fraction (no velocity change)
  p -= U.ph3.x * U.h.xyz * U.h.xyz * frac_at(clamp_tank(p)).yzw;
  p = clamp_tank(p);
  for (var b = 0u; b < NBODY; b++) {
    if (!body_near(b, p, U.ph4.w)) { continue; }
    let s = body_sdf(b, p);
    if (s.x < U.ph4.w) { p += (U.ph4.w - s.x) * s.yzw; }
  }
  PS[ps(S_X, i)] = vec4f(clamp_tank(p), foam);
}

// ------------------------------------------------------------------------------------------- rigid bodies

fn inv_inertia_world(o: u32, q: vec4f, t: vec3f) -> vec3f {   // I_world^-1 t = R I_body^-1 R^T t
  let ii = vec3f(F[o + 20u], F[o + 21u], F[o + 22u]);
  return qrot(q, ii * qrot(qinv(q), t));
}

struct Body { x: vec3f, v: vec3f, w: vec3f, q: vec4f, kind: f32, r: f32, he: vec3f, im: f32 }

fn load_body(b: u32) -> Body {
  let o = bbase(b);
  var B: Body;
  B.x = vec3f(F[o + 24u], F[o + 25u], F[o + 26u]);
  B.v = vec3f(F[o + 4u], F[o + 5u], F[o + 6u]);
  B.w = vec3f(F[o + 12u], F[o + 13u], F[o + 14u]);
  B.q = vec4f(F[o + 28u], F[o + 29u], F[o + 30u], F[o + 31u]);
  B.kind = F[o + 3u];
  B.r = F[o + 15u];
  B.he = vec3f(F[o + 16u], F[o + 17u], F[o + 18u]);
  B.im = F[o + 7u];
  return B;
}

fn store_body(b: u32, B: Body) {
  let o = bbase(b);
  F[o] = B.x.x; F[o + 1u] = B.x.y; F[o + 2u] = B.x.z;
  F[o + 24u] = B.x.x; F[o + 25u] = B.x.y; F[o + 26u] = B.x.z;
  F[o + 4u] = B.v.x; F[o + 5u] = B.v.y; F[o + 6u] = B.v.z;
  F[o + 12u] = B.w.x; F[o + 13u] = B.w.y; F[o + 14u] = B.w.z;
  let q = normalize(B.q);
  F[o + 8u] = q.x; F[o + 9u] = q.y; F[o + 10u] = q.z; F[o + 11u] = q.w;
  F[o + 28u] = q.x; F[o + 29u] = q.y; F[o + 30u] = q.z; F[o + 31u] = q.w;
}

// contact of body point p (penetration depth pen along unit n, pointing out of the obstacle): positional push and a
// velocity impulse at p (restitution e, Coulomb friction mu)
fn contact(b: u32, B: ptr<function, Body>, p: vec3f, n: vec3f, pen: f32, e: f32, mu: f32) {
  let o = bbase(b);
  let r = p - (*B).x;
  let vp = (*B).v + cross((*B).w, r);
  let vn = dot(vp, n);
  let rn = cross(r, n);
  let kn = (*B).im + dot(rn, inv_inertia_world(o, (*B).q, rn));
  if (vn < 0.0) {
    let jn = -(1.0 + e) * vn / kn;
    var J = jn * n;
    let vt = vp - vn * n;
    let vtl = length(vt);
    if (vtl > 1e-6) {
      let tdir = vt / vtl;
      let rt = cross(r, tdir);
      let kt = (*B).im + dot(rt, inv_inertia_world(o, (*B).q, rt));
      J -= min(mu * jn, vtl / kt) * tdir;
    }
    (*B).v += (*B).im * J;
    (*B).w += inv_inertia_world(o, (*B).q, cross(r, J));
  }
  (*B).x += pen * n;
}

fn body_glass(b: u32, B: ptr<function, Body>) {
  let W = U.ph2.x;
  let D = U.ph2.y;
  let e = 0.15;
  let mu = 0.5;
  if ((*B).kind < 1.5) {
    let r = (*B).r;
    let c = (*B).x;
    if (c.y < r) { contact(b, B, c - vec3f(0.0, r, 0.0), vec3f(0.0, 1.0, 0.0), r - c.y, e, mu); }
    if (c.x < r) { contact(b, B, c - vec3f(r, 0.0, 0.0), vec3f(1.0, 0.0, 0.0), r - c.x, e, mu); }
    if (c.x > W - r) { contact(b, B, c + vec3f(r, 0.0, 0.0), vec3f(-1.0, 0.0, 0.0), c.x - (W - r), e, mu); }
    if (c.z < r) { contact(b, B, c - vec3f(0.0, 0.0, r), vec3f(0.0, 0.0, 1.0), r - c.z, e, mu); }
    if (c.z > D - r) { contact(b, B, c + vec3f(0.0, 0.0, r), vec3f(0.0, 0.0, -1.0), c.z - (D - r), e, mu); }
    return;
  }
  for (var pl = 0u; pl < 5u; pl++) {
    var deepest = 0.0;
    var at = vec3f(0.0);
    var nrm = vec3f(0.0);
    for (var k = 0u; k < 8u; k++) {
      let s = vec3f(select(-1.0, 1.0, (k & 1u) != 0u), select(-1.0, 1.0, (k & 2u) != 0u), select(-1.0, 1.0, (k & 4u) != 0u));
      let p = (*B).x + qrot((*B).q, s * (*B).he);
      var pen = 0.0;
      var nn = vec3f(0.0);
      if (pl == 0u) { pen = -p.y; nn = vec3f(0.0, 1.0, 0.0); }
      else if (pl == 1u) { pen = -p.x; nn = vec3f(1.0, 0.0, 0.0); }
      else if (pl == 2u) { pen = p.x - W; nn = vec3f(-1.0, 0.0, 0.0); }
      else if (pl == 3u) { pen = -p.z; nn = vec3f(0.0, 0.0, 1.0); }
      else { pen = p.z - D; nn = vec3f(0.0, 0.0, -1.0); }
      if (pen > deepest) { deepest = pen; at = p; nrm = nn; }
    }
    if (deepest > 0.0) { contact(b, B, at, nrm, deepest, e, mu); }
  }
}

// one thread: v += dt (F_p + m g) / (m + m_a), w likewise, with the added mass m_a = c rho V_sub (V_sub from the
// buoyant part of the pressure force) damping the explicit coupling; x = x + v dt; glass and body-body contacts
@compute @workgroup_size(64)
fn k_body_resolve(@builtin(local_invocation_index) t: u32) {
  if (t != 0u) { return; }
  let dt = U.h.w;
  let rho = U.ph6.w;
  for (var b = 0u; b < NBODY; b++) {
    if (btype(b) < 0.5) { continue; }
    var B = load_body(b);
    let o = bbase(b);
    let base = U.ao.z + 6u * b;
    let Fp = vec3f(f32(atomicLoad(&A[base])), f32(atomicLoad(&A[base + 1u])), f32(atomicLoad(&A[base + 2u]))) / FSCALE;
    let T = vec3f(f32(atomicLoad(&A[base + 3u])), f32(atomicLoad(&A[base + 4u])), f32(atomicLoad(&A[base + 5u]))) / FSCALE;
    if (b == 0u) { F[U.fo.x + EX_FORCE] = Fp.y; }
    let m = 1.0 / B.im;
    var vol = 8.0 * B.he.x * B.he.y * B.he.z;
    if (B.kind < 1.5) { vol = 4.18879 * B.r * B.r * B.r; }
    let vsub = clamp(Fp.y / (rho * U.ph.x), 0.0, vol);
    let k = m / (m + U.ph6.z * rho * vsub);
    let x0 = vec3f(F[o], F[o + 1u], F[o + 2u]);
    let q0 = vec4f(F[o + 8u], F[o + 9u], F[o + 10u], F[o + 11u]);
    B.v += dt * k * (Fp * B.im - vec3f(0.0, U.ph.x, 0.0));
    B.w += dt * k * inv_inertia_world(o, B.q, T);
    B.x = x0 + B.v * dt;
    B.q = normalize(q0 + 0.5 * dt * qmul(vec4f(B.w, 0.0), q0));
    body_glass(b, &B);
    store_body(b, B);
  }
  for (var a = 0u; a < NBODY; a++) {
    if (btype(a) < 0.5) { continue; }
    for (var b = a + 1u; b < NBODY; b++) {
      if (btype(b) < 0.5) { continue; }
      var A0 = load_body(a);
      var B0 = load_body(b);
      let dc = B0.x - A0.x;
      let rr = A0.r + B0.r;
      if (dot(dc, dc) > rr * rr) { continue; }
      var n = vec3f(0.0, 1.0, 0.0);
      var pen = 0.0;
      var p = vec3f(0.0);
      if (A0.kind < 1.5 && B0.kind < 1.5) {
        let l = length(dc);
        n = dc / max(l, 1e-6);
        pen = rr - l;
        p = A0.x + n * A0.r;
      } else {
        for (var side = 0u; side < 2u; side++) {
          var S = B0;
          var O = a;
          if (side == 0u) { S = A0; O = b; }
          let sgn = select(-1.0, 1.0, side == 0u);
          if (S.kind < 1.5) {
            let s = body_sdf(O, S.x);
            let d = s.x - S.r;
            if (-d > pen) { pen = -d; n = -sgn * s.yzw; p = S.x - s.yzw * S.r; }
          } else {
            for (var k = 0u; k < 8u; k++) {
              let sv = vec3f(select(-1.0, 1.0, (k & 1u) != 0u), select(-1.0, 1.0, (k & 2u) != 0u), select(-1.0, 1.0, (k & 4u) != 0u));
              let c = S.x + qrot(S.q, sv * S.he);
              let s = body_sdf(O, c);
              if (-s.x > pen) { pen = -s.x; n = -sgn * s.yzw; p = c; }
            }
          }
        }
      }
      if (pen <= 0.0) { continue; }
      let ma = A0.im / (A0.im + B0.im);
      let rel = dot((B0.v + cross(B0.w, p - B0.x)) - (A0.v + cross(A0.w, p - A0.x)), n);
      if (rel < 0.0) {
        let j = -1.1 * rel / (A0.im + B0.im);
        A0.v -= A0.im * j * n;
        B0.v += B0.im * j * n;
        A0.w -= inv_inertia_world(bbase(a), A0.q, cross(p - A0.x, j * n));
        B0.w += inv_inertia_world(bbase(b), B0.q, cross(p - B0.x, j * n));
      }
      A0.x -= ma * pen * n;
      B0.x += (1.0 - ma) * pen * n;
      store_body(a, A0);
      store_body(b, B0);
    }
  }
}

// ------------------------------------------------------------------------------------------- stats + slosh probe

@compute @workgroup_size(256)
fn k_stats_part(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) t: u32,
                @builtin(workgroup_id) wid: vec3u) {
  let n = N();
  let i = gid.x;
  var ke = 0.0;
  var y = 0.0;
  var dsum = 0.0;
  var dcnt = 0.0;
  var spray = 0.0;
  var vm = 0.0;
  if (i < n) {
    let v = PS[ps(S_V, i)].xyz;
    let x = PS[ps(S_X, i)].xyz;
    ke = 0.5 * dot(v, v);
    vm = length(v);
    y = x.y;
    if (x.y < 0.5 * U.ph4.y) { dsum = F[U.fo.w + i]; dcnt = 1.0; }
    spray = select(0.0, 1.0, F[U.fo.z + i] < U.ph5.w);
  }
  st[0][t] = ke; st[1][t] = y; st[2][t] = dsum; st[3][t] = dcnt; st[4][t] = spray; st[5][t] = vm;
  workgroupBarrier();
  for (var o = 128u; o > 0u; o >>= 1u) {
    if (t < o) {
      for (var k = 0u; k < 5u; k++) { st[k][t] += st[k][t + o]; }
      st[5][t] = max(st[5][t], st[5][t + o]);
    }
    workgroupBarrier();
  }
  if (t == 0u) {
    let p = U.fo2.x + 6u * wid.x;
    for (var k = 0u; k < 6u; k++) { F[p + k] = st[k][0]; }
  }
}

@compute @workgroup_size(256)
fn k_stats_total(@builtin(local_invocation_index) t: u32) {
  var a: array<f32, 6>;
  for (var k = 0u; k < 6u; k++) { a[k] = 0.0; }
  for (var b = t; b < U.sz.y; b += 256u) {
    let p = U.fo2.x + 6u * b;
    for (var k = 0u; k < 5u; k++) { a[k] += F[p + k]; }
    a[5] = max(a[5], F[p + 5u]);
  }
  for (var k = 0u; k < 6u; k++) { st[k][t] = a[k]; }
  workgroupBarrier();
  for (var o = 128u; o > 0u; o >>= 1u) {
    if (t < o) {
      for (var k = 0u; k < 5u; k++) { st[k][t] += st[k][t + o]; }
      st[5][t] = max(st[5][t], st[5][t + o]);
    }
    workgroupBarrier();
  }
  if (t == 0u) {
    let e = U.fo.x;
    let inv_n = U.ph4.z;
    F[e + EX_KE] = st[0][0] * inv_n;
    F[e + EX_MY] = st[1][0] * inv_n;
    F[e + EX_DENS] = st[2][0] / max(st[3][0], 1.0);
    F[e + EX_SPRAY] = st[4][0];
    F[e + EX_VMAX] = st[5][0];
  }
}

// slosh probe from the column heights (one workgroup): end heights, first-mode amplitude, mean, max cell fraction,
// occupied volume;
// one history row per frame (t, left, right, mode-1) into the ring
@compute @workgroup_size(256)
fn k_probe(@builtin(local_invocation_index) t: u32) {
  let nx = U.gd.x;
  let ncol = U.hf.w;
  var v = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  for (var c = t; c < ncol; c += 256u) {
    let ix = c % nx;
    let h = G[U.go2.w + c];
    let x = (f32(ix) + 0.5) * U.h.x;
    v[0] += h * cos(3.14159265 * x / U.ph2.x);
    v[1] += h;
    if (ix == 0u) { v[2] += h; }
    if (ix == nx - 1u) { v[3] += h; }
  }
  for (var c = t; c < U.gd.w; c += 256u) {
    let f = G[U.go.z + c];
    if (G[U.go2.x + c] == T_LIQ) { v[4] = max(v[4], f); }
    v[5] += min(f, 1.0);
  }
  for (var k = 0u; k < 6u; k++) { st[k][t] = v[k]; }
  workgroupBarrier();
  for (var o = 128u; o > 0u; o >>= 1u) {
    if (t < o) {
      for (var k = 0u; k < 4u; k++) { st[k][t] += st[k][t + o]; }
      st[4][t] = max(st[4][t], st[4][t + o]);
      st[5][t] += st[5][t + o];
    }
    workgroupBarrier();
  }
  if (t == 0u) {
    let e = U.fo.x;
    let nz = f32(U.gd.z);
    let a1 = 2.0 * st[0][0] / (f32(nx) * nz);
    let hl = st[2][0] / nz;
    let hr = st[3][0] / nz;
    F[e + EX_A1] = a1;
    F[e + EX_HL] = hl;
    F[e + EX_HR] = hr;
    F[e + EX_HCOL] = st[1][0] / f32(ncol);
    F[e + EX_FMAX] = st[4][0];
    F[e + EX_VOCC] = st[5][0] / (f32(N()) * U.ph.w);
    let step = u32(atomicLoad(&A[U.ao.w + C_STEP]));
    let frame = step / max(U.sz.z, 1u);
    let row = U.fo2.y + 4u * (frame % U.fo2.z);
    F[row] = f32(frame);
    F[row + 1u] = hl;
    F[row + 2u] = hr;
    F[row + 3u] = a1;
  }
}

// ------------------------------------------------------------------------------------------- heightfield maps
// As pbf3d.wgsl. HFA: [0, nxz) max splat height (f32 bits), [nxz, 2 nxz) max foam, [2 nxz] sum w y, [3 nxz] sum w.
// HF (vec4) regions of nxz: 0 blur-x, 1 blur-z, 2 final (h, dh/dx, dh/dz, foam), 3 caustic offsets, 4 caustic, 5 ripple.

fn nxz() -> u32 { return U.hf.x * U.hf.y; }

@compute @workgroup_size(256)
fn k_hf_clear(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < 4u * nxz()) { atomicStore(&HFA[gid.x], 0u); }
}

const HF_FIX: f32 = 1.0e6;

fn hf_column(c: u32) -> f32 {
  let top = bitcast<f32>(atomicLoad(&HFA[c]));
  let sw = f32(atomicLoad(&HFA[3u * nxz() + c]));
  if (sw < 0.05 * HF_FIX) { return top; }
  let avg = f32(atomicLoad(&HFA[2u * nxz() + c])) / sw;
  return clamp(avg, top - U.hf3.w, top);
}

@compute @workgroup_size(256)
fn k_hf_splat(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  if (F[U.fo.z + i] < U.ph5.w) { return; }
  let x = PS[ps(S_X, i)];
  let R = U.hf2.z;
  let hs = U.hf3.x;
  let cx = U.hf2.x;
  let cz = U.hf2.y;
  let x0 = max(i32(floor((x.x - R) / cx)), 0);
  let x1 = min(i32(floor((x.x + R) / cx)), i32(U.hf.x) - 1);
  let z0 = max(i32(floor((x.z - R) / cz)), 0);
  let z1 = min(i32(floor((x.z + R) / cz)), i32(U.hf.y) - 1);
  let foam = x.w;
  let surf = F[U.fo.z + i] < 0.85;
  for (var gz = z0; gz <= z1; gz++) {
    for (var gx = x0; gx <= x1; gx++) {
      let dx = (f32(gx) + 0.5) * cx - x.x;
      let dz = (f32(gz) + 0.5) * cz - x.z;
      let q = (dx * dx + dz * dz) / (R * R);
      if (q < 1.0) {
        let c = u32(gz) * U.hf.x + u32(gx);
        atomicMax(&HFA[c], bitcast<u32>(max(x.y + hs * sqrt(1.0 - q), 0.0)));
        if (surf) {
          let w = (1.0 - q) * (1.0 - q);
          atomicAdd(&HFA[2u * nxz() + c], u32(w * max(x.y + hs, 0.0) * HF_FIX));
          atomicAdd(&HFA[3u * nxz() + c], u32(w * HF_FIX));
        }
        if (foam > 0.02) { atomicMax(&HFA[nxz() + c], bitcast<u32>(foam * (1.0 - q))); }
      }
    }
  }
}

fn gauss(k: i32) -> f32 { let s = U.hf2.w; return exp(-0.5 * f32(k * k) / (s * s)); }

@compute @workgroup_size(256)
fn k_hf_blur_x(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  if (c >= nxz()) { return; }
  let gx = i32(c % U.hf.x);
  let row = c - u32(gx);
  let R = i32(U.hf.z);
  var h = 0.0;
  var f = 0.0;
  var w = 0.0;
  for (var k = -R; k <= R; k++) {
    let x = gx + k;
    if (x < 0 || x >= i32(U.hf.x)) { continue; }
    let g = gauss(k);
    h += g * hf_column(row + u32(x));
    f += g * bitcast<f32>(atomicLoad(&HFA[nxz() + row + u32(x)]));
    w += g;
  }
  HF[c] = vec4f(h / w, f / w, 0.0, 0.0);
}

@compute @workgroup_size(256)
fn k_hf_blur_z(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  let m = nxz();
  if (c >= m) { return; }
  let gx = c % U.hf.x;
  let gz = i32(c / U.hf.x);
  let R = i32(U.hf.z);
  var a = vec2f(0.0);
  var w = 0.0;
  for (var k = -R; k <= R; k++) {
    let z = gz + k;
    if (z < 0 || z >= i32(U.hf.y)) { continue; }
    let g = gauss(k);
    a += g * HF[u32(z) * U.hf.x + gx].xy;
    w += g;
  }
  HF[m + c] = vec4f(a / w, 0.0, 0.0);
}

fn hf1(x: i32, z: i32) -> f32 {
  let cx = clamp(x, 0, i32(U.hf.x) - 1);
  let cz = clamp(z, 0, i32(U.hf.y) - 1);
  let c = u32(cz) * U.hf.x + u32(cx);
  return HF[nxz() + c].x + HF[5u * nxz() + c].x;
}

@compute @workgroup_size(256)
fn k_hf_grad(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  let m = nxz();
  if (c >= m) { return; }
  let gx = i32(c % U.hf.x);
  let gz = i32(c / U.hf.x);
  let h = vec2f(HF[m + c].x + HF[5u * m + c].x, HF[m + c].y);
  let dx = (hf1(gx + 1, gz) - hf1(gx - 1, gz)) / (2.0 * U.hf2.x);
  let dz = (hf1(gx, gz + 1) - hf1(gx, gz - 1)) / (2.0 * U.hf2.y);
  HF[2u * m + c] = vec4f(h.x, dx, dz, h.y);
  let nrm = normalize(vec3f(-dx, 1.0, -dz));
  let t = refract(vec3f(0.0, -1.0, 0.0), nrm, U.hf3.y);
  let o = t.xz * (h.x / max(-t.y, 0.2));
  HF[3u * m + c] = vec4f(o, 0.0, 0.0);
}

// render-only ripple layer (as pbf3d.wgsl): u_tt = c^2 lap u on the heightfield grid, kicked by poke and splash
const RIPPLE_C: f32 = 0.25;
const RIPPLE_DAMP: f32 = 0.996;

fn rip(x: i32, z: i32) -> f32 {
  let cx = clamp(x, 0, i32(U.hf.x) - 1);
  let cz = clamp(z, 0, i32(U.hf.y) - 1);
  return HF[5u * nxz() + u32(cz) * U.hf.x + u32(cx)].x;
}

@compute @workgroup_size(256)
fn k_ripple_kick(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  let m = nxz();
  if (c >= m) { return; }
  let e = U.fo.x + EX_RIPPLE;
  let p = vec2f((f32(c % U.hf.x) + 0.5) * U.hf2.x, (f32(c / U.hf.x) + 0.5) * U.hf2.y);
  let r = length(p - vec2f(F[e], F[e + 1u]));
  if (r >= F[e + 2u]) { return; }
  let dent = -F[e + 3u] * 0.5 * (1.0 + cos(3.14159265 * r / F[e + 2u]));
  let v = HF[5u * m + c];
  HF[5u * m + c] = vec4f(v.x + dent, v.y + dent, v.z, 0.0);
}

@compute @workgroup_size(256)
fn k_ripple_step(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  let m = nxz();
  if (c >= m) { return; }
  let gx = i32(c % U.hf.x);
  let gz = i32(c / U.hf.x);
  let v = HF[5u * m + c];
  let k = RIPPLE_C / 120.0;
  let ax = (k / U.hf2.x) * (k / U.hf2.x);
  let az = (k / U.hf2.y) * (k / U.hf2.y);
  let lap = ax * (rip(gx + 1, gz) + rip(gx - 1, gz) - 2.0 * v.x) + az * (rip(gx, gz + 1) + rip(gx, gz - 1) - 2.0 * v.x);
  HF[5u * m + c] = vec4f(v.x, v.y, v.x + RIPPLE_DAMP * (v.x - v.y) + lap, 0.0);
}

@compute @workgroup_size(256)
fn k_ripple_swap(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  let m = nxz();
  if (c >= m) { return; }
  let v = HF[5u * m + c];
  HF[5u * m + c] = vec4f(v.z, v.x, 0.0, 0.0);
}

fn hoff(x: i32, z: i32) -> vec2f {
  let cx = clamp(x, 0, i32(U.hf.x) - 1);
  let cz = clamp(z, 0, i32(U.hf.y) - 1);
  return HF[3u * nxz() + u32(cz) * U.hf.x + u32(cx)].xy;
}

@compute @workgroup_size(256)
fn k_hf_caustic(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  let m = nxz();
  if (c >= m) { return; }
  let gx = i32(c % U.hf.x);
  let gz = i32(c / U.hf.x);
  let ox = (hoff(gx + 1, gz) - hoff(gx - 1, gz)) / (2.0 * U.hf2.x);
  let oz = (hoff(gx, gz + 1) - hoff(gx, gz - 1)) / (2.0 * U.hf2.y);
  let det = (1.0 + ox.x) * (1.0 + oz.y) - ox.y * oz.x;
  HF[4u * m + c] = vec4f(min(1.0 / max(abs(det), 1e-3), U.hf3.z), 0.0, 0.0, 0.0);
}

// surface statistics over the interior of the map (2 spacings from the glass): mean, rms, min, max, max slope, foam
@compute @workgroup_size(256)
fn k_hf_stats(@builtin(local_invocation_index) t: u32) {
  let m = nxz();
  let mx = i32(ceil(2.0 * U.ph4.x / U.hf2.x));
  let mz = i32(ceil(2.0 * U.ph4.x / U.hf2.y));
  let ref_h = U.ph4.y;
  var s = 0.0;
  var s2 = 0.0;
  var cnt = 0.0;
  var lo = 1e9;
  var hi = -1e9;
  var slope = 0.0;
  var fm = 0.0;
  for (var c = t; c < m; c += 256u) {
    let gx = i32(c % U.hf.x);
    let gz = i32(c / U.hf.x);
    let v = HF[2u * m + c];
    lo = min(lo, v.x);
    hi = max(hi, v.x);
    fm = max(fm, v.w);
    if (gx < mx || gz < mz || gx >= i32(U.hf.x) - mx || gz >= i32(U.hf.y) - mz) { continue; }
    let d = v.x - ref_h;
    s += d;
    s2 += d * d;
    cnt += 1.0;
    slope = max(slope, length(v.yz));
  }
  st[0][t] = s; st[1][t] = s2; st[2][t] = cnt; st[3][t] = lo; st[4][t] = hi; st[5][t] = slope;
  workgroupBarrier();
  for (var o = 128u; o > 0u; o >>= 1u) {
    if (t < o) {
      st[0][t] += st[0][t + o];
      st[1][t] += st[1][t + o];
      st[2][t] += st[2][t + o];
      st[3][t] = min(st[3][t], st[3][t + o]);
      st[4][t] = max(st[4][t], st[4][t + o]);
      st[5][t] = max(st[5][t], st[5][t + o]);
    }
    workgroupBarrier();
  }
  let slope_max = st[5][0];
  workgroupBarrier();
  st[5][t] = fm;
  workgroupBarrier();
  for (var o = 128u; o > 0u; o >>= 1u) {
    if (t < o) { st[5][t] = max(st[5][t], st[5][t + o]); }
    workgroupBarrier();
  }
  if (t == 0u) {
    let e = U.fo.x;
    let mean = st[0][0] / max(st[2][0], 1.0);
    F[e + EX_HMEAN] = ref_h + mean;
    F[e + EX_HRMS] = sqrt(max(st[1][0] / max(st[2][0], 1.0) - mean * mean, 0.0));
    F[e + EX_HMIN] = st[3][0];
    F[e + EX_HMAX] = st[4][0];
    F[e + EX_HSLOPE] = slope_max;
    F[e + EX_FOAM] = st[5][0];
  }
}
