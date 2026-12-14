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
//      the grid velocity, with an anti-clustering shift down the gradient of the excess volume fraction. A particle
//      that leaves the water (alone in its cell, above the column surface) becomes spray: it flies ballistically and
//      skips P2G until it falls back below the surface or into filled cells
//   -> body resolve (analytic buoyancy of the submerged volume against the column surface around the body, the
//      surface slope's horizontal push, drag toward the local water, gravity, glass, floor friction and body contacts).
// A splash is a kinematic "slap" sphere driven down through the surface for a few substeps: a solid like a body, its
// faces moving at its velocity, so the projection makes the crater, the crown and (when it is gone) the rebound jet.
// Then stats, the slosh probe (column heights) and the render heightfield maps, drawn from the column heights.

const S_X: u32 = 0u;    // positions (w = foam)
const S_V: u32 = 1u;    // velocities
const S_C0: u32 = 2u;   // APIC affine matrix rows: C0 = grad u, C1 = grad v, C2 = grad w

const NBODY: u32 = 8u;   // body slots; solid index NBODY is the slap sphere
const BSTRIDE: u32 = 32u;
const VSCALE: f32 = 4194304.0;   // 2^22: fixed point of the P2G sums (velocity, weight, volume)
const T_AIR: f32 = 0.0;
const T_LIQ: f32 = 1.0;          // cell types (in G): 0 air, 1 liquid, 2 + b inside body b (b = NBODY: the slap)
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
const EX_FORCE: u32 = 40u;   // body 0 buoyancy (N)
const EX_SLAP: u32 = 42u;    // host: slap sphere centre xyz, radius, velocity xyz, time left (s); radius 0 = none
const EX_VOCC: u32 = 41u;    // occupied volume (sum min(f, 1) V_cell + spray Vp) over the particle volume n Vp
const EX_HCOLI: u32 = 50u;   // mean of the drawn column surface over the same interior region as EX_HMEAN
const EX_RIPM: u32 = 51u;    // mean of the ripple layer (removed each step: the ripples are zero-mean)
const EX_CROWN: u32 = 52u;   // host: splash centre x, z, cavity radius R, launch speed (m/s)

struct Params {
  sz: vec4u,     // n, workgroups over n, substeps, mode (0 FLIP/PIC blend, 1 APIC)
  gd: vec4u,     // nx, ny, nz, cells
  gf: vec4u,     // nu, nv, nw, faces
  go: vec4u,     // G: u_old (= faces), pressure q, volume fraction, rhs
  go2: vec4u,    // G: cell type, face type, extrapolation mark, column heights
  ao: vec4u,     // A: weight sums (= faces), cell volume sums, unused, counters
  fo: vec4u,     // F: scalars, bodies, bulk (per particle), dens (per particle)
  fo2: vec4u,    // F: stats partials, slosh history ring, ring length, residual partials
  hf: vec4u,     // heightfield nx, nz, blur radius (cells), columns (nx nz)
  h: vec4f,      // hx, hy, hz, dt
  ih: vec4f,     // 1 / hx, 1 / hy, 1 / hz, 1 / dt
  ph: vec4f,     // gravity, FLIP fraction, SOR omega, Vp / V_cell
  ph2: vec4f,    // tank W, tank D, max speed, volume correction kappa
  ph3: vec4f,    // anti-clustering gamma, volume dead band, theta min, grid top y
  ph4: vec4f,    // particle spacing s, rest depth, 1 / n, glass rim height (spray above it may leave the tank)
  ph5: vec4f,    // foam v0, 1 / (v1 - v0), foam decay per substep, bulk threshold (spray below)
  ph6: vec4f,    // body drag toward the local water (1/s, times the submerged fraction), angular drag (1/s), added-mass
                 // coefficient, water density
  hf2: vec4f,    // heightfield cell x, cell z, splat radius, blur sigma (cells)
  hf3: vec4f,    // splat half-height (top particle to surface), refraction 1 / 1.33, caustic max, surface band
  go3: vec4u,    // G: column heights (-1 where a floating body covers the column), the same filled under bodies (drawn)
  bd: vec4f,     // floor static-friction speed (m/s), spray max volume fraction, particle detail gain, wide sigma (cells)
  wd: vec4f,     // wall friction speed of the glass, of the floor (m/s), ripple kick gains: body, droplet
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

fn slap_c() -> vec4f { let e = U.fo.x + EX_SLAP; return vec4f(F[e], F[e + 1u], F[e + 2u], F[e + 3u]); }
fn slap_v() -> vec3f { let e = U.fo.x + EX_SLAP + 4u; return vec3f(F[e], F[e + 1u], F[e + 2u]); }

fn body_at(p: vec3f) -> i32 {   // the solid whose interior holds p (a body, or NBODY for the slap), or -1
  for (var b = 0u; b < NBODY; b++) {
    if (!body_near(b, p, 0.0)) { continue; }
    if (body_sdf(b, p).x < 0.0) { return i32(b); }
  }
  let sl = slap_c();
  if (sl.w > 0.0 && length(p - sl.xyz) < sl.w) { return i32(NBODY); }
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

// the crown of a splash (before the frame, held for a few frames by the host): the water in a thin band under the
// surface around the cavity (R < r < 2 R) is launched up and out at 55 degrees, fastest at the cavity, with a
// cos(5 theta) ripple of the speed so the sheet breaks into fingers. The sheet is thinner than a cell (the projection
// would flatten it), so its particles leave as ballistic spray and rejoin the grid where they land
@compute @workgroup_size(256)
fn k_crown(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let v4 = PS[ps(S_V, i)];
  if (v4.w > 0.5) { return; }
  let x = PS[ps(S_X, i)].xyz;
  let e = U.fo.x + EX_CROWN;
  let R = F[e + 2u];
  let d = x.xz - vec2f(F[e], F[e + 1u]);
  let r = length(d);
  if (r < R || r > 2.0 * R) { return; }
  let depth = col_h(x, U.go2.w) - x.y;
  if (depth > 0.025 || depth < -0.02) { return; }
  let th = atan2(d.y, d.x);
  let sp = F[e + 3u] * (1.0 - 0.5 * (r - R) / R) * (1.0 + 0.35 * cos(5.0 * th + 1.3));
  let n = d / r;
  let goal = sp * vec3f(0.574 * n.x, 0.819, 0.574 * n.y);
  let w = clamp(1.0 - max(depth, 0.0) / 0.025, 0.0, 1.0);
  PS[ps(S_V, i)] = vec4f(mix(v4.xyz, goal, w), select(0.0, 1.0, w > 0.3));
}

// one thread per body: x* = x + v dt, q*; count the substep; advance the slap sphere
@compute @workgroup_size(64)
fn k_body_predict(@builtin(local_invocation_index) t: u32) {
  if (t == 0u) { atomicAdd(&A[U.ao.w + C_STEP], 1); }
  if (t == NBODY) {   // the slap sphere moves on, and is removed when its time is up
    let e = U.fo.x + EX_SLAP;
    if (F[e + 3u] > 0.0) {
      F[e] += F[e + 4u] * U.h.w; F[e + 1u] += F[e + 5u] * U.h.w; F[e + 2u] += F[e + 6u] * U.h.w;
      F[e + 7u] -= U.h.w;
      if (F[e + 7u] <= 0.0) { F[e + 3u] = 0.0; }
    }
  }
  if (t >= NBODY) { return; }
  let b = t;
  let o = bbase(b);
  if (F[o + 3u] < 0.5) { return; }
  let dt = U.h.w;
  var x = vec3f(F[o], F[o + 1u], F[o + 2u]);
  var v = vec3f(F[o + 4u], F[o + 5u], F[o + 6u]);
  var w = vec3f(F[o + 12u], F[o + 13u], F[o + 14u]);
  var q = vec4f(F[o + 8u], F[o + 9u], F[o + 10u], F[o + 11u]);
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
  let v4 = PS[ps(S_V, i)];
  if (v4.w > 0.5) { return; }   // ballistic spray (or spilled) is not on the grid
  let x = PS[ps(S_X, i)].xyz;
  let v = v4.xyz;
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

// solid fraction of cell c (bodies and the slap) from 8 sub-points; 0 without a solid near
fn solid_frac(c: vec3i) -> f32 {
  let x = cell_center(c);
  let r = 0.87 * length(U.h.xyz);
  var near = false;
  for (var b = 0u; b < NBODY; b++) { near = near || body_near(b, x, r); }
  let sl = slap_c();
  near = near || (sl.w > 0.0 && length(x - sl.xyz) < sl.w + r);
  if (!near) { return 0.0; }
  var fs = 0.0;
  for (var k = 0u; k < 8u; k++) {
    let o = (vec3f(st_hi(k)) - 0.5) * 0.5 * U.h.xyz;
    if (body_at(x + o) >= 0) { fs += 0.125; }
  }
  return fs;
}

// one thread per column: the surface height h (column water volume / area) and the cell types. A cell partly inside a
// solid counts its water as f / (1 - solid fraction); a solid cell counts as filled only when water lies above it
// (a submerged stone, the part of a body under water), so a floating body's dry top is not water. h stops at the
// first two-cell gap. Also the column height for the surface map: -1 where a floating body covers the column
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
  var pend = 0.0;           // solid cells since the last water cell
  var pend_body = false;    // one of them belongs to a body (not the slap)
  var covered = false;
  for (var j = 0; j < ny; j++) {
    let c = vec3i(ix, j, iz);
    let b = body_at(cell_center(c));
    if (b >= 0) {
      G[U.go2.x + cidx(c)] = 2.0 + f32(b);
      if (gap == 0) { pend += 1.0; pend_body = pend_body || u32(b) < NBODY; }
      continue;
    }
    if (gap >= 2) { continue; }
    let fs = solid_frac(c);
    let f0 = G[U.go.z + cidx(c)];
    let f = select(f0, min(f0 / max(1.0 - fs, 0.05), 1.0), fs > 0.0);   // (open cells uncapped: exact volume)
    if (f < 0.02) {
      if (gap == 0 && pend_body) { covered = true; }
      gap++;
      pend = 0.0;
      pend_body = false;
    } else {
      gap = 0;
      sum += pend + f;
      pend = 0.0;
      pend_body = false;
    }
  }
  if (gap == 0 && pend_body) { covered = true; }
  let h = sum * U.h.y;
  G[U.go2.w + col] = h;
  G[U.go3.x + col] = select(h, -1.0, covered);
  for (var j = 0; j < ny; j++) {
    let c = vec3i(ix, j, iz);
    let k = U.go2.x + cidx(c);
    if (G[k] >= 2.0 && body_at(cell_center(c)) >= 0) { continue; }
    G[k] = select(T_AIR, T_LIQ, (f32(j) + 0.5) * U.h.y < h);
  }
}

// the drawn column heights: under a floating body, the mean of the nearest ring of uncovered columns
@compute @workgroup_size(64)
fn k_col_fill(@builtin(global_invocation_id) gid: vec3u) {
  let col = gid.x;
  if (col >= U.hf.w) { return; }
  let hf = G[U.go3.x + col];
  if (hf >= 0.0) { G[U.go3.y + col] = hf; return; }
  let nx = i32(U.gd.x);
  let nz = i32(U.gd.z);
  let ix = i32(col) % nx;
  let iz = i32(col) / nx;
  for (var r = 1; r <= 8; r++) {
    var s = 0.0;
    var n = 0.0;
    for (var dz = -r; dz <= r; dz++) {
      for (var dx = -r; dx <= r; dx++) {
        if (max(abs(dx), abs(dz)) != r) { continue; }
        let x = ix + dx;
        let z = iz + dz;
        if (x < 0 || x >= nx || z < 0 || z >= nz) { continue; }
        let v = G[U.go3.x + u32(z * nx + x)];
        if (v >= 0.0) { s += v; n += 1.0; }
      }
    }
    if (n > 0.0) { G[U.go3.y + col] = s / n; return; }
  }
  G[U.go3.y + col] = G[U.go2.w + col];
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
      if (b == NBODY) { u = slap_v()[a]; } else { u = body_vel_at(b, face_pos(a, c))[a]; }
    } else {
      if (tl == T_LIQ || th == T_LIQ) { ft = F_LIQ; }
      // sub-grid wall friction: the first tangential faces next to the glass and the floor lose u_t at the rate c / h_n
      // (the boundary layer is far thinner than a cell; dividing by the cell size makes the total loss independent of
      // the grid). After u_old is saved, so FLIP particles see it
      let gd = gdims();
      var kd = 0.0;
      for (var b2 = 0u; b2 < 3u; b2++) {
        if (b2 == a) { continue; }
        let cw = select(U.wd.x, U.wd.y, b2 == 1u);
        if (c[b2] == 0) { kd += cw * U.ih[b2]; }
        if (b2 != 1u && c[b2] == gd[b2] - 1) { kd += cw * U.ih[b2]; }
      }
      u /= 1.0 + kd * U.h.w;
      if (a == 1u) { u -= U.ph.x * U.h.w; }   // gravity after the friction (it must not weaken gravity at the wall)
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
  // a liquid cell shut in by solids and glass (a body in a corner) has no row: q = 0. A tiny diagonal shift keeps an
  // enclosed pocket (no air, singular Neumann problem) bounded; 1e-4 of one neighbour's weight changes nothing else
  if (r.y <= 0.0) { G[U.go.y + ci] = 0.0; return; }
  let q = (r.x - G[U.go.w + ci]) / (r.y + 1.0e-4 * U.ih.y * U.ih.y);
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

// u -= grad q on the faces next to liquid
@compute @workgroup_size(256)
fn k_project(@builtin(global_invocation_id) gid: vec3u) {
  let f = gid.x;
  if (f >= U.gf.w) { return; }
  if (G[U.go2.y + f] != F_LIQ) { return; }
  let a = face_axis(f);
  let d = fdims(a);
  let c = unlin(f - foff(a), d);
  var lo = c;
  lo[a] = lo[a] - 1;
  let qh = q_side(c, lo, c[a] < d[a] - 1);
  let ql = q_side(lo, c, true);
  G[f] = G[f] - (qh - ql) * U.ih[a];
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

// the column height (base: U.go2.w solver, U.go3.y drawn) of the column holding p (clamped into the tank)
fn col_h(p: vec3f, base: u32) -> f32 {
  let ix = clamp(i32(floor(p.x * U.ih.x)), 0, i32(U.gd.x) - 1);
  let iz = clamp(i32(floor(p.z * U.ih.z)), 0, i32(U.gd.z) - 1);
  return G[base + u32(iz * i32(U.gd.x) + ix)];
}

// push p out of the bodies and the slap; a ballistic particle also loses its velocity into the solid
fn push_solids(p: ptr<function, vec3f>, v: ptr<function, vec3f>, ballistic: bool) {
  for (var b = 0u; b < NBODY; b++) {
    if (!body_near(b, *p, 0.0)) { continue; }
    let s = body_sdf(b, *p);
    if (s.x < 0.0) {
      *p += -s.x * s.yzw;
      if (ballistic) {
        let vn = dot(*v - body_vel_at(b, *p), s.yzw);
        if (vn < 0.0) { *v -= vn * s.yzw; }
      }
    }
  }
  let sl = slap_c();
  if (sl.w > 0.0) {
    let d = *p - sl.xyz;
    let l = length(d);
    if (l < sl.w) {
      let n = d / max(l, 1e-6);
      *p = sl.xyz + n * sl.w;
      if (ballistic) {
        let vn = dot(*v - slap_v(), n);
        if (vn < 0.0) { *v -= vn * n; }
      }
    }
  }
}

// a droplet that fell back into the water: a small dent in the ripple layer (HFA region 4, i32 bits, micrometres)
fn ripple_dent(p: vec3f, depth: f32) {
  let gx = clamp(i32(p.x / U.hf2.x), 0, i32(U.hf.x) - 1);
  let gz = clamp(i32(p.z / U.hf2.y), 0, i32(U.hf.y) - 1);
  atomicAdd(&HFA[4u * nxz() + u32(gz) * U.hf.x + u32(gx)], bitcast<u32>(i32(round(-depth * 1.0e6))));
}

// G2P (FLIP blend or APIC), foam, bulk-ness, then RK2 advection through the grid velocity, the anti-clustering shift,
// and the push out of the solids. V.w is the particle state: 0 on the grid, 1 ballistic spray, 2 spilled over the
// rim (parked below the tank, out of the simulation). A grid particle more than a cell above its column's surface
// with little water around it becomes spray; spray flies under gravity alone (no grid velocity, no P2G) until it is
// back below the surface + a quarter cell or in filled cells, then deposits its mass and momentum by P2G again
@compute @workgroup_size(256)
fn k_g2p(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let x4 = PS[ps(S_X, i)];
  let x = x4.xyz;
  let v4 = PS[ps(S_V, i)];
  if (v4.w > 1.5) { return; }
  let dt = U.h.w;
  if (v4.w > 0.5) {
    var v = v4.xyz;
    v.y -= U.ph.x * dt;
    var p = x + v * dt;
    let W = U.ph2.x;
    let D = U.ph2.y;
    let e = 0.002 * U.h.x;
    let was_in = x.x >= 0.0 && x.x <= W && x.z >= 0.0 && x.z <= D;
    var state = 1.0;
    if (p.y < U.ph4.w) {
      if (was_in) {   // the glass below its rim: an inelastic bounce
        if (p.x < e || p.x > W - e) { p.x = clamp(p.x, e, W - e); v.x *= -0.2; }
        if (p.z < e || p.z > D - e) { p.z = clamp(p.z, e, D - e); v.z *= -0.2; }
      } else {        // over the rim and down outside the glass: spilled
        PS[ps(S_X, i)] = vec4f(0.5 * W, -50.0, 0.5 * D, 0.0);
        PS[ps(S_V, i)] = vec4f(0.0, 0.0, 0.0, 2.0);
        F[U.fo.z + i] = 1.0;
        F[U.fo.w + i] = 0.0;
        return;
      }
    }
    p.y = max(p.y, e);
    push_solids(&p, &v, true);
    let inside = p.x > 0.0 && p.x < W && p.z > 0.0 && p.z < D && p.y < U.ph3.w;
    if (inside) {
      let hc = col_h(p, U.go2.w);
      if (p.y < hc + 0.25 * U.h.y || frac_at(p).x > U.bd.y + 0.25) {
        state = 0.0;
        ripple_dent(p, U.wd.w * max(-v.y, 0.0));
      }
    }
    PS[ps(S_X, i)] = vec4f(p, x4.w * U.ph5.z);
    PS[ps(S_V, i)] = vec4f(v, state);
    F[U.fo.z + i] = -1.0;   // bulk < 0: a ballistic droplet (drawn small)
    F[U.fo.w + i] = 0.0;
    return;
  }
  let vp = v4.xyz;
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
  // bulk-ness = volume fraction at the particle (1 inside, about 0.5 on the surface, near 0 for a droplet)
  let fr = frac_at(x);
  F[U.fo.z + i] = fr.x;
  F[U.fo.w + i] = fr.x;
  let surface = clamp((0.95 - fr.x) / 0.35, 0.0, 1.0);
  let gen = clamp((length(v) - U.ph5.x) * U.ph5.y, 0.0, 1.0) * surface;
  let foam = max(x4.w * U.ph5.z, gen);
  // RK2 (midpoint) through the projected grid velocity
  let x1 = clamp_tank(x + 0.5 * dt * pic);
  var p = x + dt * sample_vel(x1, 0u);
  // anti-clustering: move down the gradient of the excess volume fraction (no velocity change)
  p -= U.ph3.x * U.h.xyz * U.h.xyz * frac_at(clamp_tank(p)).yzw;
  p = clamp_tank(p);
  push_solids(&p, &v, false);
  p = clamp_tank(p);
  var state = 0.0;
  if (p.y > col_h(p, U.go2.w) + U.h.y && fr.x < U.bd.y) { state = 1.0; }
  PS[ps(S_V, i)] = vec4f(v, state);
  PS[ps(S_X, i)] = vec4f(p, foam);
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

fn nonfinite(v: vec4f) -> bool {   // an inf or NaN component (by its exponent bits: NaN compares may be folded away)
  return any((bitcast<vec4u>(v) & vec4u(0x7f800000u)) == vec4u(0x7f800000u));
}

// the water level around a body at c: a least-squares plane h0 + sx dx + sz dz through the uncovered columns within
// R + 2.5 cells (dx, dz from c); returns (h0, sx, sz)
fn level_plane(c: vec3f, R: f32) -> vec3f {
  let nx = i32(U.gd.x);
  let nz = i32(U.gd.z);
  let rr = R + 2.5 * U.h.x;
  let i0 = max(i32(floor((c.x - rr) * U.ih.x)), 0);
  let i1 = min(i32(floor((c.x + rr) * U.ih.x)), nx - 1);
  let k0 = max(i32(floor((c.z - rr) * U.ih.z)), 0);
  let k1 = min(i32(floor((c.z + rr) * U.ih.z)), nz - 1);
  var n = 0.0; var sx = 0.0; var sz = 0.0; var sxx = 0.0; var sxz = 0.0; var szz = 0.0;
  var sh = 0.0; var sxh = 0.0; var szh = 0.0;
  for (var iz = k0; iz <= k1; iz++) {
    for (var ix = i0; ix <= i1; ix++) {
      let h = G[U.go3.x + u32(iz * nx + ix)];
      if (h < 0.0) { continue; }
      let dx = (f32(ix) + 0.5) * U.h.x - c.x;
      let dz = (f32(iz) + 0.5) * U.h.z - c.z;
      if (dx * dx + dz * dz > rr * rr) { continue; }
      n += 1.0; sx += dx; sz += dz; sxx += dx * dx; sxz += dx * dz; szz += dz * dz;
      sh += h; sxh += dx * h; szh += dz * h;
    }
  }
  if (n < 1.0) { return vec3f(F[U.fo.x + EX_HCOL], 0.0, 0.0); }
  let M = mat3x3f(vec3f(n, sx, sz), vec3f(sx, sxx, sxz), vec3f(sz, sxz, szz));
  let det = determinant(M);
  if (n < 6.0 || abs(det) < 1e-12 * n * n * n) { return vec3f(sh / n, 0.0, 0.0); }
  let r = vec3f(sh, sxh, szh);
  let s0 = determinant(mat3x3f(r, M[1], M[2])) / det;
  let s1 = determinant(mat3x3f(M[0], r, M[2])) / det;
  let s2 = determinant(mat3x3f(M[0], M[1], r)) / det;
  return vec3f(s0, clamp(s1, -0.5, 0.5), clamp(s2, -0.5, 0.5));
}

// the body's volume below the level plane L (about the body centre) and its centroid: a sphere's cap exactly, a box by
// 6 x 6 x 6 sub-boxes, each submerged by the share of its vertical extent below the plane (exact for a level box)
fn submerged(B: Body, L: vec3f) -> vec4f {
  if (B.kind < 1.5) {
    let d = clamp(L.x - (B.x.y - B.r), 0.0, 2.0 * B.r);
    let V = 3.14159265 * d * d * (3.0 * B.r - d) / 3.0;
    let below = 3.0 * (2.0 * B.r - d) * (2.0 * B.r - d) / (4.0 * max(3.0 * B.r - d, 1e-6));
    return vec4f(B.x - vec3f(0.0, below, 0.0), V);
  }
  let ax = qrot(B.q, vec3f(1.0, 0.0, 0.0));
  let ay = qrot(B.q, vec3f(0.0, 1.0, 0.0));
  let az = qrot(B.q, vec3f(0.0, 0.0, 1.0));
  let sub = B.he / 3.0;   // sub-box size
  let ext = 0.5 * (abs(ax.y) * sub.x + abs(ay.y) * sub.y + abs(az.y) * sub.z);   // half its vertical extent
  let dV = sub.x * sub.y * sub.z;
  var V = 0.0;
  var cen = vec3f(0.0);
  for (var k = 0; k < 216; k++) {
    let l = (vec3f(f32(k % 6), f32((k / 6) % 6), f32(k / 36)) + 0.5) * sub - B.he;
    let p = B.x + l.x * ax + l.y * ay + l.z * az;
    let lev = L.x + L.y * (p.x - B.x.x) + L.z * (p.z - B.x.z);
    let fr = clamp((lev - p.y) / (2.0 * ext) + 0.5, 0.0, 1.0);
    V += fr * dV;
    cen += fr * dV * p;
  }
  return vec4f(cen / max(V, 1e-12), V);
}

// ripple kicks along a floating body's waterline (radius rw): the ring rises as the body sinks in (displaced volume)
// and on the leading side of its horizontal motion, falls on the trailing side
fn waterline_kick(B: Body, rw: f32, dVsub: f32, gain: f32) {
  if (rw <= 0.0) { return; }
  let ring = dVsub / (6.2831853 * rw * 2.0 * U.hf2.x);
  for (var k = 0u; k < 24u; k++) {
    let a = 6.2831853 * f32(k) / 24.0;
    let n = vec3f(cos(a), 0.0, sin(a));
    let p = B.x + (rw + U.hf2.x) * n;
    if (p.x < 0.0 || p.x > U.ph2.x || p.z < 0.0 || p.z > U.ph2.y) { continue; }
    ripple_dent(p, -gain * (ring + dot(B.v, n) * U.h.w * 0.5));
  }
}

// one thread, per body: buoyancy rho g V_sub (V_sub analytic against the level plane of the surrounding columns, so a
// body floats at its true draft on a coarse grid), the plane's slope pushing it downhill (the hydrostatic part of the
// wave force), drag toward the water around it, gravity, with an added mass c rho V_sub steadying the explicit update;
// the fluid feels the body as a moving solid. Then the glass and floor (resting on the floor: static friction and
// rolling resistance) and body-body contacts
@compute @workgroup_size(64)
fn k_body_resolve(@builtin(local_invocation_index) t: u32) {
  if (t != 0u) { return; }
  let dt = U.h.w;
  let rho = U.ph6.w;
  let g = U.ph.x;
  for (var b = 0u; b < NBODY; b++) {
    if (btype(b) < 0.5) { continue; }
    var B = load_body(b);
    let o = bbase(b);
    let m = 1.0 / B.im;
    var vol = 8.0 * B.he.x * B.he.y * B.he.z;
    if (B.kind < 1.5) { vol = 4.18879 * B.r * B.r * B.r; }
    let L = level_plane(B.x, B.r);
    let sub = submerged(B, L);
    let vsub = sub.w;
    let Fb = rho * g * vsub * vec3f(-L.y, 1.0, -L.z);
    if (b == 0u) { F[U.fo.x + EX_FORCE] = Fb.y; }
    let phi = vsub / vol;
    // the water velocity around the body, at mid-draft, a cell out from its bound
    let ys = clamp(min(B.x.y, L.x - 0.5 * U.h.y), 0.5 * U.h.y, U.ph3.w - U.h.y);
    var uw = vec3f(0.0);
    for (var k = 0u; k < 4u; k++) {
      let a = 1.5707963 * f32(k);
      uw += sample_vel(clamp_tank(vec3f(B.x.x + (B.r + U.h.x) * cos(a), ys, B.x.z + (B.r + U.h.z) * sin(a))), 0u);
    }
    uw *= 0.25;
    let ka = m / (m + U.ph6.z * rho * vsub);
    let x0 = vec3f(F[o], F[o + 1u], F[o + 2u]);
    let q0 = vec4f(F[o + 8u], F[o + 9u], F[o + 10u], F[o + 11u]);
    B.v += dt * ka * (Fb * B.im - vec3f(0.0, g, 0.0));
    let kd = U.ph6.x * phi * dt;
    B.v = (B.v + kd * uw) / (1.0 + kd);
    B.w += dt * ka * inv_inertia_world(o, B.q, cross(sub.xyz - B.x, Fb));
    B.w *= 1.0 / (1.0 + U.ph6.y * (0.25 + phi) * dt);
    B.x = x0 + B.v * dt;
    B.q = normalize(q0 + 0.5 * dt * qmul(vec4f(B.w, 0.0), q0));
    body_glass(b, &B);
    // resting on the floor (gravel): rolling resistance, and static friction below a slip speed when it sinks
    var bottom = B.x.y - B.r;
    if (B.kind > 1.5) {
      bottom = 1e9;
      for (var k = 0u; k < 8u; k++) {
        let sv = vec3f(select(-1.0, 1.0, (k & 1u) != 0u), select(-1.0, 1.0, (k & 2u) != 0u), select(-1.0, 1.0, (k & 4u) != 0u));
        bottom = min(bottom, B.x.y + qrot(B.q, sv * B.he).y);
      }
    }
    if (bottom < 1.0e-3 && m > rho * vsub) {
      B.w *= 1.0 / (1.0 + 30.0 * dt);
      if (length(vec2f(B.v.x, B.v.z)) < U.bd.x) {
        B.v.x = 0.0;
        B.v.z = 0.0;
        B.w = vec3f(0.0);
      }
    }
    // waterline ripples (render only)
    var rw = 0.0;
    if (vsub > 0.0 && vsub < vol) {
      if (B.kind < 1.5) { let dy = L.x - B.x.y; rw = sqrt(max(B.r * B.r - dy * dy, 0.0)); }
      else { rw = 0.8 * min(B.he.x, B.he.z) + 0.2 * max(B.he.x, B.he.z); }
    }
    // robustness: a body is kept inside the tank, below a speed limit, and a non-finite state (should not happen) is
    // reset to rest above the middle of the water
    let lim = vec3f(U.ph2.x, U.ph3.w + 0.5, U.ph2.y);
    if (nonfinite(vec4f(B.x, 0.0)) || nonfinite(vec4f(B.v, 0.0)) || nonfinite(vec4f(B.w, 0.0)) || nonfinite(B.q)) {
      B.x = vec3f(0.5 * U.ph2.x, U.ph4.y + B.r, 0.5 * U.ph2.y);
      B.v = vec3f(0.0);
      B.w = vec3f(0.0);
      B.q = vec4f(0.0, 0.0, 0.0, 1.0);
    }
    let rin = min(B.r, 0.45 * min(U.ph2.x, U.ph2.y));
    B.x = clamp(B.x, vec3f(rin, 0.0, rin), lim - vec3f(rin, 0.0, rin));
    let sp = length(B.v);
    if (sp > 2.0 * U.ph2.z) { B.v *= 2.0 * U.ph2.z / sp; }
    B.w = clamp(B.w, vec3f(-60.0), vec3f(60.0));
    waterline_kick(B, rw, vsub - F[o + 23u], U.wd.z);
    F[o + 23u] = vsub;
    F[o + 27u] = L.x;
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
    let v4 = PS[ps(S_V, i)];
    let v = v4.xyz;
    let x = PS[ps(S_X, i)].xyz;
    ke = 0.5 * dot(v, v);
    vm = length(v);
    y = x.y;
    if (x.y < 0.5 * U.ph4.y) { dsum = F[U.fo.w + i]; dcnt = 1.0; }
    spray = select(0.0, 1.0, v4.w > 0.5 && v4.w < 1.5);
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
// occupied volume (the grid's plus the ballistic spray's);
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
    F[e + EX_VOCC] = (st[5][0] + F[e + EX_SPRAY] * U.ph.w) / (f32(N()) * U.ph.w);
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
// The drawn surface is the solver's: the column heights (filled under floating bodies) upsampled by Catmull-Rom, plus
// the particles' fine detail (their Shepard surface, as pbf3d.wgsl, minus its own wide blur, so only scales below a
// column remain), plus the zero-mean ripple layer. Spray is not in it (it is drawn as droplets).
// HFA: [0, nxz) max splat height (f32 bits), [nxz, 2 nxz) max foam, [2 nxz] sum w y, [3 nxz] sum w, [4 nxz] ripple
// dents from droplets and body waterlines (i32 bits, micrometres). HF (vec4) regions of nxz: 0 blur-x, 1 blur-z
// (h, foam, column surface), 2 final (h, dh/dx, dh/dz, foam), 3 caustic offsets, 4 caustic, 5 ripple.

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

fn gauss(k: i32, sig: f32) -> f32 { return exp(-0.5 * f32(k * k) / (sig * sig)); }

// x pass of two blurs of the particle surface: fine (sigma hf2.w) and wide (sigma bd.w, about a column); foam fine
@compute @workgroup_size(256)
fn k_hf_blur_x(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  if (c >= nxz()) { return; }
  let gx = i32(c % U.hf.x);
  let row = c - u32(gx);
  let R = i32(U.hf.z);
  let Rw = i32(ceil(2.5 * U.bd.w));
  var h = 0.0; var f = 0.0; var w = 0.0; var hw = 0.0; var ww = 0.0;
  for (var k = -Rw; k <= Rw; k++) {
    let x = gx + k;
    if (x < 0 || x >= i32(U.hf.x)) { continue; }
    let hc = hf_column(row + u32(x));
    let gw = gauss(k, U.bd.w);
    hw += gw * hc;
    ww += gw;
    if (abs(k) > R) { continue; }
    let g = gauss(k, U.hf2.w);
    h += g * hc;
    f += g * bitcast<f32>(atomicLoad(&HFA[nxz() + row + u32(x)]));
    w += g;
  }
  HF[c] = vec4f(h / w, f / w, hw / ww, 0.0);
}

fn crw(t: f32) -> vec4f {   // Catmull-Rom weights of nodes -1, 0, 1, 2 at t in [0, 1)
  let t2 = t * t;
  let t3 = t2 * t;
  return vec4f(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2);
}

fn col_surface(x: f32, z: f32) -> f32 {   // drawn column heights (cell centres) at (x, z), Catmull-Rom, clamped ends
  let u = x * U.ih.x - 0.5;
  let v = z * U.ih.z - 0.5;
  let i = i32(floor(u));
  let k = i32(floor(v));
  let wu = crw(u - f32(i));
  let wv = crw(v - f32(k));
  let nx = i32(U.gd.x);
  let nz = i32(U.gd.z);
  var h = 0.0;
  for (var b = 0; b < 4; b++) {
    let zz = clamp(k - 1 + b, 0, nz - 1);
    var r = 0.0;
    for (var a = 0; a < 4; a++) {
      let xx = clamp(i - 1 + a, 0, nx - 1);
      r += wu[a] * G[U.go3.y + u32(zz * nx + xx)];
    }
    h += wv[b] * r;
  }
  return h;
}

// z pass, then the drawn height: column surface + gain x (fine - wide) particle detail (within +-1 cm)
@compute @workgroup_size(256)
fn k_hf_blur_z(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  let m = nxz();
  if (c >= m) { return; }
  let gx = c % U.hf.x;
  let gz = i32(c / U.hf.x);
  let R = i32(U.hf.z);
  let Rw = i32(ceil(2.5 * U.bd.w));
  var a = vec2f(0.0); var w = 0.0; var hw = 0.0; var ww = 0.0;
  for (var k = -Rw; k <= Rw; k++) {
    let z = gz + k;
    if (z < 0 || z >= i32(U.hf.y)) { continue; }
    let v = HF[u32(z) * U.hf.x + gx];
    let gw = gauss(k, U.bd.w);
    hw += gw * v.z;
    ww += gw;
    if (abs(k) > R) { continue; }
    let g = gauss(k, U.hf2.w);
    a += g * v.xy;
    w += g;
  }
  let fine = a / w;
  let cs = col_surface((f32(gx) + 0.5) * U.hf2.x, (f32(gz) + 0.5) * U.hf2.y);
  let detail = clamp(fine.x - hw / ww, -0.01, 0.01);
  HF[m + c] = vec4f(cs + U.bd.z * detail, fine.y, cs, 0.0);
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

// every frame: the dents left by droplets and body waterlines (consumed), and the layer's mean removed
@compute @workgroup_size(256)
fn k_ripple_drops(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  let m = nxz();
  if (c >= m) { return; }
  let k = 4u * m + c;
  let dent = f32(bitcast<i32>(atomicLoad(&HFA[k]))) * 1.0e-6;
  atomicStore(&HFA[k], 0u);
  let mean = F[U.fo.x + EX_RIPM];
  let v = HF[5u * m + c];
  HF[5u * m + c] = vec4f(v.x + dent - mean, v.y + dent - mean, v.z, 0.0);
}

// u_tt = c^2 lap u with the isotropic 9-point Laplacian (the 5-point one is anisotropic: scalloped highlights)
@compute @workgroup_size(256)
fn k_ripple_step(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  let m = nxz();
  if (c >= m) { return; }
  let gx = i32(c % U.hf.x);
  let gz = i32(c / U.hf.x);
  let v = HF[5u * m + c];
  let k = RIPPLE_C / 120.0;
  let edge = rip(gx + 1, gz) + rip(gx - 1, gz) + rip(gx, gz + 1) + rip(gx, gz - 1);
  let corner = rip(gx + 1, gz + 1) + rip(gx - 1, gz + 1) + rip(gx + 1, gz - 1) + rip(gx - 1, gz - 1);
  let lap = k * k / (U.hf2.x * U.hf2.y) * (4.0 * edge + corner - 20.0 * v.x) / 6.0;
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
  var sc = 0.0;
  var sr = 0.0;
  for (var c = t; c < m; c += 256u) {
    let gx = i32(c % U.hf.x);
    let gz = i32(c / U.hf.x);
    let v = HF[2u * m + c];
    sr += HF[5u * m + c].x;
    lo = min(lo, v.x);
    hi = max(hi, v.x);
    fm = max(fm, v.w);
    if (gx < mx || gz < mz || gx >= i32(U.hf.x) - mx || gz >= i32(U.hf.y) - mz) { continue; }
    let d = v.x - ref_h;
    sc += HF[m + c].z - ref_h;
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
  let cnt_all = st[2][0];
  let mean = st[0][0] / max(cnt_all, 1.0);
  let hrms = sqrt(max(st[1][0] / max(cnt_all, 1.0) - mean * mean, 0.0));
  workgroupBarrier();
  st[5][t] = fm;
  st[0][t] = sc;
  st[1][t] = sr;
  workgroupBarrier();
  for (var o = 128u; o > 0u; o >>= 1u) {
    if (t < o) {
      st[5][t] = max(st[5][t], st[5][t + o]);
      st[0][t] += st[0][t + o];
      st[1][t] += st[1][t + o];
    }
    workgroupBarrier();
  }
  if (t == 0u) {
    let e = U.fo.x;
    F[e + EX_HMEAN] = ref_h + mean;
    F[e + EX_HRMS] = hrms;
    F[e + EX_HCOLI] = ref_h + st[0][0] / max(cnt_all, 1.0);
    F[e + EX_RIPM] = st[1][0] / f32(m);
    F[e + EX_HMIN] = st[3][0];
    F[e + EX_HMAX] = st[4][0];
    F[e + EX_HSLOPE] = slope_max;
    F[e + EX_FOAM] = st[5][0];
  }
}
