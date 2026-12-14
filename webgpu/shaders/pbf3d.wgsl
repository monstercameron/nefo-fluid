// Genuine 3D Position Based Fluids (Macklin & Mueller 2013) for the glass fish tank (tank3d.html), plus the
// heightfield/caustic/foam maps its renderer reads. Everything stays on the GPU; the host only writes uniforms, pokes
// and dropped bodies, and reads a small stats block a few times a second.
//
// Per 60 Hz frame: optional poke, then S substeps of
//   body predict (gravity, x* = x + v dt; clears the fluid->body impulse sums)
//   -> fluid predict (v += g dt, x* = x + v dt, projected out of glass and bodies, cell counts)
//   -> scan + scatter (counting sort into cell order: x, v, x*; the foam value rides in x.w)
//   -> neighbours (27-cell scan, search radius h + skin, list capacity CAP, overflow counted, never silent)
//   -> I x [lambda (one-sided density constraint incl. glass and body fill), delta (lambda_i + lambda_j + s_corr,
//      fill gradient, projection; body-caused displacement summed as an equal and opposite impulse on the body)]
//   -> velocity (v = (x* - x) / dt; skin check) -> XSPH + foam -> body resolve (impulses, glass contact, body-body)
// then stats and the heightfield maps.
//
// Kernel: 3D Wendland C2, W(q) = 21 / (2 pi h^3) (1 - q)^4 (1 + 4 q), h = 2.1 spacings. Rest density is the sum of W
// over the cubic rest lattice; the glass/body "fill" is a lattice-calibrated table (host) of the kernel mass missing
// beyond a plane at distance d, combined over planes as 1 - prod(1 - f).

const S_X: u32 = 0u;    // positions (w = foam)
const S_V: u32 = 1u;    // velocities
const S_P0: u32 = 2u;   // predicted positions, ping
const S_P1: u32 = 3u;   // pong
const S_TX: u32 = 4u;   // sort scratch: x, v, x* (TP keeps the list-build positions for the skin check)
const S_TV: u32 = 5u;
const S_TP: u32 = 6u;
const S_VS: u32 = 7u;   // smoothed velocities (w = new foam)

const NBODY: u32 = 8u;
const BSTRIDE: u32 = 32u;
const IMP_SCALE: f32 = 1.0e7;   // fixed point for the fluid -> body impulse sums (N s)

// counters in A at U.sz2.w
const C_OVER: u32 = 0u;     // particles whose candidate count exceeded the list capacity (this frame)
const C_MAXNB: u32 = 1u;    // largest candidate count (this frame)
const C_SKIN: u32 = 2u;     // particles that moved more than half the skin inside one substep (this frame)
const C_PINCH: u32 = 3u;    // projections where glass and a body both claimed a particle (this frame)
// diagnostics, cumulative until the host clears them (tank.sim.counters): how often the solver's limits act
const C_ATTRACT: u32 = 4u;  // PBF lambdas that pull (C < 0 on the two-sided bulk constraint)
const C_MOVECAP: u32 = 5u;  // PBF per-iteration move caps that clipped a correction
const C_SPEEDCAP: u32 = 6u; // speed caps that clipped a velocity
const C_CLAMP: u32 = 7u;    // hard glass clamps that moved a particle (after the fill pressure)

// scalars in F at U.fo.w
const EX_KE: u32 = 0u;       // mean |v|^2 / 2
const EX_MY: u32 = 1u;       // mean height
const EX_VMAX: u32 = 2u;     // max speed
const EX_DENS: u32 = 3u;     // mean density ratio (incl. fill) of particles below half the rest depth
const EX_SPRAY: u32 = 4u;    // spray particles (fewer neighbours than the bulk threshold)
const EX_OVER: u32 = 5u;     // counters of the last frame (copied from A)
const EX_MAXNB: u32 = 6u;
const EX_SKIN: u32 = 7u;
const EX_PINCH: u32 = 8u;
const EX_OVER_T: u32 = 9u;   // cumulative since reset
const EX_SKIN_T: u32 = 10u;
const EX_HRMS: u32 = 11u;    // surface height rms about its mean (interior of the heightfield), m
const EX_HMIN: u32 = 12u;
const EX_HMAX: u32 = 13u;
const EX_HMEAN: u32 = 14u;
const EX_FOAM: u32 = 15u;    // max foam on the surface map
const EX_POKE: u32 = 16u;    // host: centre xyz, radius, direction xyz, speed (m/s), outward burst (m/s)
const EX_HSLOPE: u32 = 25u;  // max surface slope (interior of the heightfield)
const EX_RIPPLE: u32 = 26u;  // host: ripple kick centre x, z, radius, depth (m)

struct Params {
  sz: vec4<u32>,      // n, list capacity, gnx, gny
  sz2: vec4<u32>,     // gnz, cells, workgroups over n, counters base in A
  io: vec4<u32>,      // I: cellof, rank, nbcnt, nb
  io2: vec4<u32>,     // I: gstart, gbsum, step counter, body impulse base in A
  fo: vec4<u32>,      // F: lambda, dens, partials, scalars
  fo2: vec4<u32>,     // F: fill table, bodies, fill table entries, bulk (neighbours + glass-fill equivalent)
  ph0: vec4f,         // gcell, dt (substep), inv_dt, gravity
  ph1: vec4f,         // h, inv_h, search radius^2, sigma = 21 / (2 pi h^3)
  ph2: vec4f,         // gradC = -210 / (pi h^5), inv_rho0, relaxation eps, omega
  ph3: vec4f,         // tank W (x), tank D (z), wall radius r (s / 2), particle mass
  ph4: vec4f,         // xsph c, max move per iteration, max speed, s_corr k (lambda units)
  ph5: vec4f,         // 1 / shape(dq), spacing, inv_n, (skin / 2)^2
  ph6: vec4f,         // foam speed v0, 1 / (v1 - v0), foam decay per substep, bulk threshold (density ratio)
  ph7: vec4f,         // h^2, rest depth / 2, body linear drag (1/s), body angular drag (1/s)
  hf: vec4<u32>,      // heightfield nx, nz, blur radius (cells), F: DFSPH multipliers (kappa)
  hf2: vec4f,         // cell x, cell z, splat radius, blur sigma (cells)
  hf3: vec4f,         // grid top (y), refraction 1/1.33, caustic max, bilateral density threshold
  df: vec4f,          // DFSPH: warm-start factor gamma, divergence-solve density threshold; 1 / interior
                      // neighbours within h; wall multiplier factor (the fill stands in for mirrored
                      // particles with lambda_i: 2; 1 = the original one-sided form)
  df2: vec4f,         // glass by mirror images (1) or fill table (0); DFSPH projected accumulation (1) or clamped
                      // increments (0); DFSPH warm-start density gate; unused
}

@group(0) @binding(0) var<uniform> U: Params;
@group(0) @binding(1) var<storage, read_write> PS: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> I: array<u32>;
@group(0) @binding(3) var<storage, read_write> A: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> F: array<f32>;
@group(0) @binding(5) var<storage, read_write> HFA: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> HF: array<vec4f>;

override CUR: u32 = 2u;   // lambda / delta / velocity: the segment holding the current x* (S_P0 or S_P1)
override MODE: u32 = 0u;  // DFSPH solve: 0 = density (C + dt dC/dt <= 0), 1 = divergence (dC/dt <= 0)

fn N() -> u32 { return U.sz.x; }
fn ps(seg: u32, i: u32) -> u32 { return seg * U.sz.x + i; }

// ------------------------------------------------------------------------------------------- kernel

override KERNEL: u32 = 0u;   // 0 = Wendland C2, 1 = cubic (M4) spline

fn shape(q: f32) -> f32 {   // the kernel without its constant sigma: Wendland (1 - q)^4 (1 + 4q); cubic spline
  let t = max(1.0 - q, 0.0);
  if (KERNEL == 1u) {
    if (q <= 0.5) { return 1.0 - 6.0 * q * q + 6.0 * q * q * q; }
    return 2.0 * t * t * t;
  }
  let t2 = t * t;
  return t2 * t2 * (1.0 + 4.0 * q);
}

// grad_i W(x_i - x_j) = U.ph2.x f(q) d: Wendland -210 / (pi h^5) (1 - q)^3 d; cubic (8 / (pi h^5)) (shape'(q) / q) d
fn grad_w(d: vec3f, r: f32) -> vec3f {
  let q = r * U.ph1.y;
  let t = max(1.0 - q, 0.0);
  if (KERNEL == 1u) {
    if (q <= 0.5) { return (U.ph2.x * (-12.0 + 18.0 * q)) * d; }
    return (U.ph2.x * (-6.0 * t * t / max(q, 1e-6))) * d;
  }
  return (U.ph2.x * t * t * t) * d;
}

// ------------------------------------------------------------------------------------------- glass + bodies

fn fill_tab(d: f32) -> vec2f {   // (fill, d fill / d distance) of one plane at distance d (lattice-calibrated table)
  let n = U.fo2.z;
  let x = clamp(d * U.ph1.y, 0.0, 1.0) * f32(n - 1u);
  let k = min(u32(x), n - 2u);
  let f = x - f32(k);
  let b = U.fo2.x + 2u * k;
  return mix(vec2f(F[b], F[b + 1u]), vec2f(F[b + 2u], F[b + 3u]), f);
}

// f = 1 - (1 - f) (1 - fk), with its gradient
fn fill_combine(acc: vec4f, fk: f32, gk: vec3f) -> vec4f {
  return vec4f(acc.x + fk - acc.x * fk, acc.yzw * (1.0 - fk) + gk * (1.0 - acc.x));
}

fn bbase(b: u32) -> u32 { return U.fo2.y + b * BSTRIDE; }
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

// glass fill only: (fill, gradient); nothing when the glass acts by mirror images
fn fill_glass(p: vec3f) -> vec4f {
  if (U.df2.x > 0.0) { return vec4f(0.0); }
  return fill_planes(p);
}

fn fill_planes(p: vec3f) -> vec4f {
  let a = fill_tab(p.x);
  let b = fill_tab(U.ph3.x - p.x);
  let c = fill_tab(p.z);
  let d = fill_tab(U.ph3.y - p.z);
  let e = fill_tab(p.y);
  var acc = vec4f(a.x + b.x, (a.y - b.y), 0.0, 0.0);
  acc = fill_combine(acc, c.x + d.x, vec3f(0.0, 0.0, c.y - d.y));
  acc = fill_combine(acc, e.x, vec3f(0.0, e.y, 0.0));
  return acc;
}

// glass + body fill: (fill, gradient)
fn fill_all(p: vec3f) -> vec4f {
  var acc = fill_glass(p);
  for (var b = 0u; b < NBODY; b++) {
    if (!body_near(b, p, U.ph1.x)) { continue; }
    let s = body_sdf(b, p);
    let t = fill_tab(max(s.x, 0.0));
    if (t.x > 0.0) { acc = fill_combine(acc, t.x, t.y * s.yzw); }
  }
  return acc;
}

// Glass by mirror images (U.df2.x = 1): each flat pane within h of particle i reflects the fluid, x_j' = R x_j,
// v_j' = R v_j, lambda_j' = lambda_j, with edge and corner images (up to 7 reflections S, a bit per axis) and i's own
// images. In an axis-aligned box every image within h comes from a neighbour already in i's list. Exact J^T: the
// self-image gradient is 2 grad W (d/dx_i of (I - R) x_i), and a neighbour's direct and image gradients are summed
// before squaring.
struct Mirror { mask: u32, P: vec3f }   // planes within h (bit 0 x, 1 y, 2 z) and their coordinates

fn mirror_of(p: vec3f) -> Mirror {
  var m: Mirror;
  m.mask = 0u;
  m.P = vec3f(select(U.ph3.x, 0.0, p.x < 0.5 * U.ph3.x), 0.0, select(U.ph3.y, 0.0, p.z < 0.5 * U.ph3.y));
  if (U.df2.x == 0.0) { return m; }
  let h = U.ph1.x;
  if (min(p.x, U.ph3.x - p.x) < h) { m.mask |= 1u; }
  if (p.y < h) { m.mask |= 2u; }
  if (min(p.z, U.ph3.y - p.z) < h) { m.mask |= 4u; }
  return m;
}

fn rsign(S: u32) -> vec3f {
  return vec3f(select(1.0, -1.0, (S & 1u) != 0u), select(1.0, -1.0, (S & 2u) != 0u), select(1.0, -1.0, (S & 4u) != 0u));
}

fn reflected(q: vec3f, S: u32, P: vec3f) -> vec3f { let r = rsign(S); return r * q + (1.0 - r) * P; }

fn uses(S: u32, m: Mirror) -> bool { return (S & ~m.mask) == 0u; }

fn clamp_tank(p: vec3f) -> vec3f {
  let r = U.ph3.z;
  return vec3f(clamp(p.x, r, U.ph3.x - r), max(p.y, r), clamp(p.z, r, U.ph3.y - r));
}

fn add_impulse(b: u32, p: vec3f, j: vec3f) {   // impulse j (N s) on body b applied at p
  let base = U.io2.w + 6u * b;
  let tq = cross(p - bpred(b), j);
  atomicAdd(&A[base + 0u], i32(round(j.x * IMP_SCALE)));
  atomicAdd(&A[base + 1u], i32(round(j.y * IMP_SCALE)));
  atomicAdd(&A[base + 2u], i32(round(j.z * IMP_SCALE)));
  atomicAdd(&A[base + 3u], i32(round(tq.x * IMP_SCALE)));
  atomicAdd(&A[base + 4u], i32(round(tq.y * IMP_SCALE)));
  atomicAdd(&A[base + 5u], i32(round(tq.z * IMP_SCALE)));
}

// Hard boundary in a fixed order: glass, then every body (pushed to distance >= r), then glass again. Glass always
// wins: a particle pinched between a body and the glass stays in the tank, and its push is not booked on the body.
// disp[b] (in) = displacement already caused by body b this iteration (fill gradient); every nonzero total is booked
// as the equal and opposite impulse on the body.
fn project_book(p0: vec3f, disp_in: array<vec3f, 8>) -> vec3f {
  var disp = disp_in;
  let r = U.ph3.z;
  var p = clamp_tank(p0);
  if (any(p != p0)) { atomicAdd(&A[U.sz2.w + C_CLAMP], 1); }
  var touched = 0u;
  for (var b = 0u; b < NBODY; b++) {
    if (!body_near(b, p, r)) { continue; }
    let s = body_sdf(b, p);
    if (s.x < r) {
      let push = (r - s.x) * s.yzw;
      p += push;
      disp[b] += push;
      touched |= 1u << b;
    }
  }
  let q = clamp_tank(p);
  if (touched != 0u && any(q != p)) {
    for (var b = 0u; b < NBODY; b++) {
      if ((touched & (1u << b)) == 0u) { continue; }
      if (body_sdf(b, q).x < 0.5 * r) {
        disp[b] = vec3f(0.0);
        atomicAdd(&A[U.sz2.w + C_PINCH], 1);
      }
    }
  }
  let k = -U.ph3.w * U.ph0.z;   // -m / dt
  for (var b = 0u; b < NBODY; b++) {
    let d = disp[b];
    if (dot(d, d) > 0.0) { add_impulse(b, q, k * d); }
  }
  return q;
}

fn cell_coord(p: vec3f) -> vec3<i32> {
  let g = U.ph0.x;
  let cx = clamp(i32(floor(p.x / g)), 0, i32(U.sz.z) - 3) + 1;
  let cy = clamp(i32(floor(p.y / g)), 0, i32(U.sz.w) - 3) + 1;
  let cz = clamp(i32(floor(p.z / g)), 0, i32(U.sz2.x) - 3) + 1;
  return vec3<i32>(cx, cy, cz);
}

fn cell_index(c: vec3<i32>) -> u32 {
  return u32((c.z * i32(U.sz.w) + c.y) * i32(U.sz.z) + c.x);
}

fn cell_begin(c: u32) -> u32 { return I[U.io2.x + c] + I[U.io2.y + (c >> 12u)]; }

// ------------------------------------------------------------------------------------------- frame + substep

// poke before the frame (held for a few frames by the host, like a finger or a hand pressing in): v is pulled toward
// speed * dir + burst * outward with weight w = (1 - r / R)^2
@compute @workgroup_size(256)
fn k_poke(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let e = U.fo.w + EX_POKE;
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

// one thread: bodies v += g dt (drag when wet), x* = x + v dt, q* = q + dt/2 (w, 0) q; clear the impulse sums;
// advance the u32 substep counter
@compute @workgroup_size(64)
fn k_body_predict(@builtin(local_invocation_index) t: u32) {
  if (t == 0u) { I[U.io2.z] = I[U.io2.z] + 1u; }
  if (t >= NBODY) { return; }
  let b = t;
  let o = bbase(b);
  for (var k = 0u; k < 6u; k++) { atomicStore(&A[U.io2.w + 6u * b + k], 0); }
  if (F[o + 3u] < 0.5) { return; }
  let dt = U.ph0.y;
  var x = vec3f(F[o], F[o + 1u], F[o + 2u]);
  var v = vec3f(F[o + 4u], F[o + 5u], F[o + 6u]);
  var w = vec3f(F[o + 12u], F[o + 13u], F[o + 14u]);
  var q = vec4f(F[o + 8u], F[o + 9u], F[o + 10u], F[o + 11u]);
  v.y -= U.ph0.w * dt;
  // a light drag while the body is near or under the water line (form drag the coarse particles under-resolve)
  let wet = clamp((U.ph7.y * 2.0 + bbound(b) - x.y) / (2.0 * bbound(b)), 0.0, 1.0);
  v *= 1.0 / (1.0 + U.ph7.z * wet * dt);
  w *= 1.0 / (1.0 + U.ph7.w * (0.25 + wet) * dt);
  x += v * dt;
  q = normalize(q + 0.5 * dt * qmul(vec4f(w, 0.0), q));
  F[o + 4u] = v.x; F[o + 5u] = v.y; F[o + 6u] = v.z;
  F[o + 12u] = w.x; F[o + 13u] = w.y; F[o + 14u] = w.z;
  F[o + 24u] = x.x; F[o + 25u] = x.y; F[o + 26u] = x.z;
  F[o + 28u] = q.x; F[o + 29u] = q.y; F[o + 30u] = q.z; F[o + 31u] = q.w;
}

@compute @workgroup_size(256)
fn k_clear_cells(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < U.sz2.y) { atomicStore(&A[gid.x], 0); }
}

// v += g dt (speed capped), x* = x + v dt projected (bodies booked); cell counts of x*
@compute @workgroup_size(256)
fn k_predict(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let dt = U.ph0.y;
  let v4 = PS[ps(S_V, i)];
  var v = v4.xyz;
  v.y -= U.ph0.w * dt;
  let sp = length(v);
  if (sp > U.ph4.z) { v *= U.ph4.z / sp; atomicAdd(&A[U.sz2.w + C_SPEEDCAP], 1); }
  PS[ps(S_V, i)] = vec4f(v, v4.w);
  var none: array<vec3f, 8>;
  let p = project_book(PS[ps(S_X, i)].xyz + dt * v, none);
  PS[ps(S_P0, i)] = vec4f(p, 0.0);
  let c = cell_index(cell_coord(p));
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

// exclusive scan of the cell counts, 4096 per workgroup; block totals to gbsum
@compute @workgroup_size(256)
fn k_scan_blocks(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u) {
  let len = U.sz2.y;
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
  let nb = (U.sz2.y + 4095u) / 4096u;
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

// neighbours of x* within h + skin over the 27 cells (each z/y row of 3 cells is one contiguous slot range).
// Every candidate is counted; the list keeps the first CAP and overflow is reported (C_OVER, C_MAXNB).
@compute @workgroup_size(256)
fn k_neighbours(@builtin(global_invocation_id) gid: vec3u) {
  let n = N();
  let i = gid.x;
  if (i >= n) { return; }
  let xi = PS[ps(S_P0, i)].xyz;
  let c = cell_coord(xi);
  let cap = U.sz.y;
  let rs2 = U.ph1.z;
  var cnt = 0u;
  for (var dz = -1; dz <= 1; dz++) {
    for (var dy = -1; dy <= 1; dy++) {
      let row = cell_index(vec3<i32>(c.x - 1, c.y + dy, c.z + dz));
      let b = cell_begin(row);
      let e = cell_begin(row + 2u) + u32(atomicLoad(&A[row + 2u]));
      for (var j = b; j < e; j++) {
        if (j == i) { continue; }
        let d = xi - PS[ps(S_P0, j)].xyz;
        if (dot(d, d) < rs2) {
          if (cnt < cap) { I[U.io.w + cnt * n + i] = j; }
          cnt++;
        }
      }
    }
  }
  I[U.io.z + i] = min(cnt, cap);
  if (cnt > cap) { atomicAdd(&A[U.sz2.w + C_OVER], 1); }
  atomicMax(&A[U.sz2.w + C_MAXNB], i32(cnt));
}

// ------------------------------------------------------------------------------------------- density constraint

// lambda_i = -C_i / (sum_k |grad_k C_i|^2 + eps), C_i = rho_i / rho0 + fill_i - 1: one-sided (C >= 0) near a free
// surface, two-sided for particles inside the bulk (density ratio above U.hf3.w), so the interior also resists expansion
@compute @workgroup_size(256)
fn k_lambda(@builtin(global_invocation_id) gid: vec3u) {
  let n = N();
  let i = gid.x;
  if (i >= n) { return; }
  let xi = PS[ps(CUR, i)].xyz;
  let cnt = I[U.io.z + i];
  let inv_h = U.ph1.y;
  let ir = U.ph2.y;
  let hsq = U.ph7.x;
  let mi = mirror_of(xi);
  var sum = 1.0;   // self
  var own = vec3f(0.0);
  var sq = 0.0;
  for (var k = 0u; k < cnt; k++) {
    let xj = PS[ps(CUR, I[U.io.w + k * n + i])].xyz;
    let d = xi - xj;
    let r2 = dot(d, d);
    var gj = vec3f(0.0);
    if (r2 < hsq) {
      let r = sqrt(r2 + 1e-30);
      sum += shape(r * inv_h);
      gj = grad_w(d, r) * ir;
      own += gj;
    }
    for (var S = 1u; S < 8u && mi.mask != 0u; S++) {
      if (!uses(S, mi)) { continue; }
      let e = xi - reflected(xj, S, mi.P);
      let q2 = dot(e, e);
      if (q2 < hsq) {
        let r = sqrt(q2 + 1e-30);
        sum += shape(r * inv_h);
        let g = grad_w(e, r) * ir;
        own += g;
        gj += rsign(S) * g;
      }
    }
    sq += dot(gj, gj);
  }
  for (var S = 1u; S < 8u && mi.mask != 0u; S++) {
    if (!uses(S, mi)) { continue; }
    let e = xi - reflected(xi, S, mi.P);
    let q2 = dot(e, e);
    if (q2 < hsq) {
      let r = sqrt(q2 + 1e-30);
      sum += shape(r * inv_h);
      own += 2.0 * grad_w(e, r) * ir;
    }
  }
  let fl = fill_all(xi);
  let dens = U.ph1.w * sum * ir + fl.x;
  let C = dens - 1.0;
  // the move is lambda (own + m grad fill) (m = U.df.w), so C_i changes by lambda (own + grad fill) . (own + m grad fill)
  let pushed = own + U.df.w * fl.yzw;
  own += fl.yzw;
  var lam = 0.0;
  if (C > 0.0 || dens > U.hf3.w) { lam = -C / (max(dot(own, pushed), 0.0) + sq + U.ph2.z); }
  if (lam > 0.0) { atomicAdd(&A[U.sz2.w + C_ATTRACT], 1); }
  F[U.fo.x + i] = lam;
  F[U.fo.y + i] = dens;
}

// x*_i += omega [sum_j (lambda_i + lambda_j + s_corr) grad W_ij / rho0 + lambda_i grad fill_i], projected; the part of
// the move caused by a body's fill and projection is booked on that body
@compute @workgroup_size(256)
fn k_delta(@builtin(global_invocation_id) gid: vec3u) {
  let n = N();
  let i = gid.x;
  if (i >= n) { return; }
  let xi = PS[ps(CUR, i)].xyz;
  let cnt = I[U.io.z + i];
  let li = F[U.fo.x + i];
  let inv_h = U.ph1.y;
  let hsq = U.ph7.x;
  let mi = mirror_of(xi);
  var dp = vec3f(0.0);
  for (var k = 0u; k < cnt; k++) {
    let j = I[U.io.w + k * n + i];
    let xj = PS[ps(CUR, j)].xyz;
    let lij = li + F[U.fo.x + j];
    for (var S = 0u; S < 8u; S++) {   // S = 0: the neighbour itself, then its mirror images
      if (S > 0u && (mi.mask == 0u || !uses(S, mi))) { continue; }
      let d = xi - reflected(xj, S, mi.P);
      let r2 = dot(d, d);
      if (r2 < hsq) {
        let r = sqrt(r2 + 1e-30);
        let ratio = shape(r * inv_h) * U.ph5.x;
        let q2 = ratio * ratio;
        dp += (lij - U.ph4.w * q2 * q2) * grad_w(d, r);
      }
    }
  }
  for (var S = 1u; S < 8u && mi.mask != 0u; S++) {   // own images: lambda_i + lambda_i'
    if (!uses(S, mi)) { continue; }
    let d = xi - reflected(xi, S, mi.P);
    let r2 = dot(d, d);
    if (r2 < hsq) {
      let r = sqrt(r2 + 1e-30);
      let ratio = shape(r * inv_h) * U.ph5.x;
      let q2 = ratio * ratio;
      dp += (2.0 * li - U.ph4.w * q2 * q2) * grad_w(d, r);
    }
  }
  dp *= U.ph2.y;
  // fill gradient, split per body (product rule: body k's share is g_k prod_{m != k} (1 - f_m))
  var disp: array<vec3f, 8>;
  var acc = fill_glass(xi);
  var fb: array<f32, 8>;
  var gb: array<vec3f, 8>;
  var any_body = false;
  for (var b = 0u; b < NBODY; b++) {
    fb[b] = 0.0;
    if (!body_near(b, xi, U.ph1.x)) { continue; }
    let s = body_sdf(b, xi);
    let t = fill_tab(max(s.x, 0.0));
    if (t.x > 0.0) {
      fb[b] = t.x;
      gb[b] = t.y * s.yzw;
      acc = fill_combine(acc, t.x, gb[b]);
      any_body = true;
    }
  }
  dp += U.df.w * li * acc.yzw;   // the glass/body stand-in carries the mirrored multiplier (df.w = 2)
  let om = U.ph2.w;
  dp *= om;
  var scale = 1.0;
  let len = length(dp);
  if (len > U.ph4.y) { scale = U.ph4.y / len; dp *= scale; atomicAdd(&A[U.sz2.w + C_MOVECAP], 1); }
  if (any_body && li != 0.0) {
    let P = 1.0 - acc.x;
    for (var b = 0u; b < NBODY; b++) {
      if (fb[b] > 0.0) { disp[b] = (U.df.w * scale * om * li * P / (1.0 - fb[b])) * gb[b]; }
    }
  }
  let other = select(S_P0, S_P1, CUR == S_P0);
  PS[ps(other, i)] = vec4f(project_book(xi + dp, disp), 0.0);
}

// v = (x* - x) / dt, x = x* (foam kept in x.w); skin check against the list-build positions
@compute @workgroup_size(256)
fn k_velocity(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let p = PS[ps(CUR, i)].xyz;
  let x = PS[ps(S_X, i)];
  let v = (p - x.xyz) * U.ph0.z;
  PS[ps(S_V, i)] = vec4f(v, 0.0);
  PS[ps(S_X, i)] = vec4f(p, x.w);
  let m = p - PS[ps(S_TP, i)].xyz;
  if (dot(m, m) > U.ph5.w) { atomicAdd(&A[U.sz2.w + C_SKIN], 1); }
}

// XSPH: v_i += c sum_j (v_j - v_i) W_ij / rho0. Foam: generated where the water moves fast near a free surface
// (energetic impacts), decaying every substep; written to VS.w and committed into x.w.
@compute @workgroup_size(256)
fn k_viscous(@builtin(global_invocation_id) gid: vec3u) {
  let n = N();
  let i = gid.x;
  if (i >= n) { return; }
  let xi = PS[ps(S_X, i)];
  let vi = PS[ps(S_V, i)].xyz;
  let cnt = I[U.io.z + i];
  let inv_h = U.ph1.y;
  let hsq = U.ph7.x;
  var acc = vec3f(0.0);
  var near = 0.0;
  for (var k = 0u; k < cnt; k++) {
    let j = I[U.io.w + k * n + i];
    let d = xi.xyz - PS[ps(S_X, j)].xyz;
    let r2 = dot(d, d);
    if (r2 < hsq) {
      acc += shape(sqrt(r2) * inv_h) * (PS[ps(S_V, j)].xyz - vi);
      near += 1.0;
    }
  }
  let v = vi + U.ph4.x * U.ph1.w * U.ph2.y * acc;
  // bulk-ness = neighbours within h (self excluded) over an interior particle's count, with the glass fill counted
  // as the neighbours it replaces: ~1 inside, ~0.5 on a free surface, 0 for an isolated droplet
  let bulk = near * U.df.z + fill_planes(xi.xyz).x;
  F[U.fo2.w + i] = bulk;
  let surface = clamp((0.95 - bulk) / 0.35, 0.0, 1.0);   // 1 near a free surface, 0 deep inside
  let gen = clamp((length(v) - U.ph6.x) * U.ph6.y, 0.0, 1.0) * surface;
  let foam = max(xi.w * U.ph6.z, gen);
  PS[ps(S_VS, i)] = vec4f(v, foam);
}

@compute @workgroup_size(256)
fn k_commit_v(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let vs = PS[ps(S_VS, i)];
  PS[ps(S_V, i)] = vec4f(vs.xyz, PS[ps(S_V, i)].w);
  let x = PS[ps(S_X, i)];
  PS[ps(S_X, i)] = vec4f(x.xyz, vs.w);
}

// ------------------------------------------------------------------------------------------- DFSPH substep
// Divergence-free SPH (Bender & Koschier) on the same constraint C_i = rho_i / rho0 + fill_i - 1, its gradients and
// neighbour list, solved on velocities with positions fixed for the whole substep:
//   begin (cells of x) -> sort -> neighbours -> prepare (alpha_i = 1 / (sum_k |grad_k C_i|^2 + eps), rho_i)
//   -> divergence solve (dC/dt <= 0, bulk only) -> v += g dt -> density solve (C + dt dC/dt <= 0) -> x += v dt.
// Each solve: kappa_i = -omega max(err_i, 0) alpha_i, then v_i += [sum_j (kappa_i + kappa_j) grad W_ij / rho0
// + kappa_i grad fill_i] / dt (momentum conserving; the body's share of the fill gradient is booked on the body).
// Both solves are warm-started from gamma times the previous substep's summed kappa (V.w density, P0.w divergence),
// which carries the hydrostatic and wave pressure across substeps instead of rebuilding it from zero.

struct FillParts {
  acc: vec4f,                  // combined fill and its gradient
  share: array<vec3f, 8>,      // body b's share of the gradient (product rule), zero when b is not touching
  any_body: bool,
}

fn fill_parts(xi: vec3f) -> FillParts {
  var f: FillParts;
  f.acc = fill_glass(xi);
  f.any_body = false;
  var fb: array<f32, 8>;
  var gb: array<vec3f, 8>;
  for (var b = 0u; b < NBODY; b++) {
    fb[b] = 0.0;
    f.share[b] = vec3f(0.0);
    if (!body_near(b, xi, U.ph1.x)) { continue; }
    let sd = body_sdf(b, xi);
    let t = fill_tab(max(sd.x, 0.0));
    if (t.x > 0.0) {
      fb[b] = t.x;
      gb[b] = t.y * sd.yzw;
      f.acc = fill_combine(f.acc, t.x, gb[b]);
      f.any_body = true;
    }
  }
  if (f.any_body) {
    let P = 1.0 - f.acc.x;
    for (var b = 0u; b < NBODY; b++) {
      if (fb[b] > 0.0) { f.share[b] = (P / max(1.0 - fb[b], 1e-3)) * gb[b]; }
    }
  }
  return f;
}

fn body_vel_at(b: u32, p: vec3f) -> vec3f {
  let o = bbase(b);
  let v = vec3f(F[o + 4u], F[o + 5u], F[o + 6u]);
  let w = vec3f(F[o + 12u], F[o + 13u], F[o + 14u]);
  return v + cross(w, p - bpred(b));
}

fn kap_sum(i: u32) -> f32 {
  if (MODE == 1u) { return PS[ps(S_P0, i)].w; }
  return PS[ps(S_V, i)].w;
}

fn set_kap_sum(i: u32, k: f32) {
  if (MODE == 1u) { let p = PS[ps(S_P0, i)]; PS[ps(S_P0, i)] = vec4f(p.xyz, k); }
  else { let v = PS[ps(S_V, i)]; PS[ps(S_V, i)] = vec4f(v.xyz, k); }
}

// cells of x (positions stay fixed until k_df_move); P0 = x for the neighbour search and the skin check (P0.w keeps
// the divergence warm start)
@compute @workgroup_size(256)
fn k_df_begin(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let x = PS[ps(S_X, i)].xyz;
  PS[ps(S_P0, i)] = vec4f(x, PS[ps(S_P0, i)].w);
  let c = cell_index(cell_coord(x));
  I[U.io.x + i] = c;
  I[U.io.y + i] = u32(atomicAdd(&A[c], 1));
}

@compute @workgroup_size(256)
fn k_df_prepare(@builtin(global_invocation_id) gid: vec3u) {
  let n = N();
  let i = gid.x;
  if (i >= n) { return; }
  let xi = PS[ps(S_X, i)].xyz;
  let cnt = I[U.io.z + i];
  let inv_h = U.ph1.y;
  let ir = U.ph2.y;
  let hsq = U.ph7.x;
  let mi = mirror_of(xi);
  var sum = 1.0;
  var own = vec3f(0.0);
  var sq = 0.0;
  for (var k = 0u; k < cnt; k++) {
    let xj = PS[ps(S_X, I[U.io.w + k * n + i])].xyz;
    var gj = vec3f(0.0);
    for (var S = 0u; S < 8u; S++) {   // the neighbour and its mirror images, summed before squaring
      if (S > 0u && (mi.mask == 0u || !uses(S, mi))) { continue; }
      let d = xi - reflected(xj, S, mi.P);
      let r2 = dot(d, d);
      if (r2 < hsq) {
        let r = sqrt(r2 + 1e-30);
        sum += shape(r * inv_h);
        let g = grad_w(d, r) * ir;
        own += g;
        gj += rsign(S) * g;
      }
    }
    sq += dot(gj, gj);
  }
  for (var S = 1u; S < 8u && mi.mask != 0u; S++) {
    if (!uses(S, mi)) { continue; }
    let d = xi - reflected(xi, S, mi.P);
    let r2 = dot(d, d);
    if (r2 < hsq) {
      let r = sqrt(r2 + 1e-30);
      sum += shape(r * inv_h);
      own += 2.0 * grad_w(d, r) * ir;
    }
  }
  let fl = fill_glass(xi);   // bodies change alpha little; their fill enters the error and the push
  let pushed = own + U.df.w * fl.yzw;
  own += fl.yzw;
  F[U.fo.x + i] = 1.0 / (max(dot(own, pushed), 0.0) + sq + U.ph2.z);
  F[U.fo.y + i] = U.ph1.w * sum * ir + fill_all(xi).x;
}

// kappa_i = gamma * (previous substep's summed kappa), and the running sum restarts
@compute @workgroup_size(256)
fn k_df_warm(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  var k = U.df.x * kap_sum(i);
  if (U.df2.y > 0.0) {
    let dens = F[U.fo.y + i];
    if (dens < U.df2.z || (MODE == 1u && dens < U.df.y)) { k = 0.0; }
    if (dens <= U.hf3.w) { k = min(k, 0.0); }
  }
  F[U.hf.w + i] = k;
  set_kap_sum(i, 0.0);
}

// error of the current velocities and the Jacobi multiplier
@compute @workgroup_size(256)
fn k_df_rate(@builtin(global_invocation_id) gid: vec3u) {
  let n = N();
  let i = gid.x;
  if (i >= n) { return; }
  let xi = PS[ps(S_X, i)].xyz;
  let vi = PS[ps(S_V, i)].xyz;
  let cnt = I[U.io.z + i];
  let inv_h = U.ph1.y;
  let hsq = U.ph7.x;
  let mi = mirror_of(xi);
  var rate = 0.0;
  for (var k = 0u; k < cnt; k++) {
    let j = I[U.io.w + k * n + i];
    let xj = PS[ps(S_X, j)].xyz;
    let vj = PS[ps(S_V, j)].xyz;
    for (var S = 0u; S < 8u; S++) {   // the neighbour and its images (v' = R v)
      if (S > 0u && (mi.mask == 0u || !uses(S, mi))) { continue; }
      let d = xi - reflected(xj, S, mi.P);
      let r2 = dot(d, d);
      if (r2 < hsq) { rate += dot(grad_w(d, sqrt(r2 + 1e-30)), vi - rsign(S) * vj); }
    }
  }
  for (var S = 1u; S < 8u && mi.mask != 0u; S++) {
    if (!uses(S, mi)) { continue; }
    let d = xi - reflected(xi, S, mi.P);
    let r2 = dot(d, d);
    if (r2 < hsq) { rate += dot(grad_w(d, sqrt(r2 + 1e-30)), vi - rsign(S) * vi); }
  }
  rate *= U.ph2.y;
  let fp = fill_parts(xi);
  rate += dot(fp.acc.yzw, vi);
  if (fp.any_body) {
    for (var b = 0u; b < NBODY; b++) { rate -= dot(fp.share[b], body_vel_at(b, xi)); }
  }
  let dens = F[U.fo.y + i];
  var err = U.ph0.y * rate;
  if (MODE == 0u) { err += dens - 1.0; }
  else if (dens < U.df.y) { err = 0.0; }
  if (U.df2.y > 0.0) {
    // projected Jacobi on the running total (warm start included): the multiplier is one-sided (kappa <= 0) except
    // inside the bulk, so excess warm-start pressure is released when the error turns negative
    let total = kap_sum(i);
    var k = total - U.ph2.w * err * F[U.fo.x + i];
    if (MODE == 1u && dens < U.df.y) { k = 0.0; }
    if (dens <= U.hf3.w) { k = min(k, 0.0); }
    F[U.hf.w + i] = k - total;
    return;
  }
  // clamped increments: one-sided (only compression is corrected) except inside the bulk (density above U.hf3.w)
  if (dens <= U.hf3.w) { err = max(err, 0.0); }
  F[U.hf.w + i] = -U.ph2.w * err * F[U.fo.x + i];
}

// v_i += [sum_j (kappa_i + kappa_j) grad W_ij / rho0 + kappa_i grad fill_i] / dt; the body share is booked
@compute @workgroup_size(256)
fn k_df_apply(@builtin(global_invocation_id) gid: vec3u) {
  let n = N();
  let i = gid.x;
  if (i >= n) { return; }
  let xi = PS[ps(S_X, i)].xyz;
  let ki = F[U.hf.w + i];
  let cnt = I[U.io.z + i];
  let inv_h = U.ph1.y;
  let hsq = U.ph7.x;
  let mi = mirror_of(xi);
  var dp = vec3f(0.0);
  for (var k = 0u; k < cnt; k++) {
    let j = I[U.io.w + k * n + i];
    let kj = F[U.hf.w + j];
    if (ki == 0.0 && kj == 0.0) { continue; }
    let xj = PS[ps(S_X, j)].xyz;
    for (var S = 0u; S < 8u; S++) {
      if (S > 0u && (mi.mask == 0u || !uses(S, mi))) { continue; }
      let d = xi - reflected(xj, S, mi.P);
      let r2 = dot(d, d);
      if (r2 < hsq) { dp += (ki + kj) * grad_w(d, sqrt(r2 + 1e-30)); }
    }
  }
  for (var S = 1u; S < 8u && mi.mask != 0u && ki != 0.0; S++) {
    if (!uses(S, mi)) { continue; }
    let d = xi - reflected(xi, S, mi.P);
    let r2 = dot(d, d);
    if (r2 < hsq) { dp += 2.0 * ki * grad_w(d, sqrt(r2 + 1e-30)); }
  }
  dp *= U.ph2.y;
  if (ki != 0.0) {
    let fp = fill_parts(xi);
    dp += U.df.w * ki * fp.acc.yzw;
    if (fp.any_body) {
      let k = -U.ph3.w * U.ph0.z;   // -m / dt
      for (var b = 0u; b < NBODY; b++) {
        let sh = fp.share[b];
        if (dot(sh, sh) > 0.0) { add_impulse(b, xi, (k * U.df.w * ki) * sh); }
      }
    }
  }
  let v = PS[ps(S_V, i)];
  PS[ps(S_V, i)] = vec4f(v.xyz + dp * U.ph0.z, v.w);
  set_kap_sum(i, kap_sum(i) + ki);
}

@compute @workgroup_size(256)
fn k_df_gravity(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let v = PS[ps(S_V, i)];
  PS[ps(S_V, i)] = vec4f(v.x, v.y - U.ph0.w * U.ph0.y, v.z, v.w);
}

// x += v dt (speed capped), projected out of the glass and bodies (bookings as in PBF); v = (x_new - x) / dt
@compute @workgroup_size(256)
fn k_df_move(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let x = PS[ps(S_X, i)];
  let v4 = PS[ps(S_V, i)];
  var v = v4.xyz;
  let sp = length(v);
  if (sp > U.ph4.z) { v *= U.ph4.z / sp; atomicAdd(&A[U.sz2.w + C_SPEEDCAP], 1); }
  var none: array<vec3f, 8>;
  let q = project_book(x.xyz + U.ph0.y * v, none);
  PS[ps(S_V, i)] = vec4f((q - x.xyz) * U.ph0.z, v4.w);
  PS[ps(S_X, i)] = vec4f(q, x.w);
  let m = q - PS[ps(S_TP, i)].xyz;
  if (dot(m, m) > U.ph5.w) { atomicAdd(&A[U.sz2.w + C_SKIN], 1); }
}

// diagnostics: density ratio (incl. fill) of the committed positions x, into F[fo.y] (host probes only)
@compute @workgroup_size(256)
fn k_measure_dens(@builtin(global_invocation_id) gid: vec3u) {
  let n = N();
  let i = gid.x;
  if (i >= n) { return; }
  let xi = PS[ps(S_X, i)].xyz;
  let cnt = I[U.io.z + i];
  let mi = mirror_of(xi);
  var sum = 1.0;
  for (var k = 0u; k < cnt; k++) {
    let xj = PS[ps(S_X, I[U.io.w + k * n + i])].xyz;
    for (var S = 0u; S < 8u; S++) {
      if (S > 0u && (mi.mask == 0u || !uses(S, mi))) { continue; }
      let d = xi - reflected(xj, S, mi.P);
      let r2 = dot(d, d);
      if (r2 < U.ph7.x) { sum += shape(sqrt(r2) * U.ph1.y); }
    }
  }
  for (var S = 1u; S < 8u && mi.mask != 0u; S++) {
    if (!uses(S, mi)) { continue; }
    let d = xi - reflected(xi, S, mi.P);
    let r2 = dot(d, d);
    if (r2 < U.ph7.x) { sum += shape(sqrt(r2) * U.ph1.y); }
  }
  F[U.fo.y + i] = U.ph1.w * sum * U.ph2.y + fill_all(xi).x;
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
  let W = U.ph3.x;
  let D = U.ph3.y;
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
  // box: the deepest corner per plane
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

// one thread: v += J / M, w += I^-1 tau from the fluid's booked impulses, x = x* + dt J / M; glass contacts; pairwise
// body contacts (sphere-sphere exact, boxes by their corners against the other body and spheres against the box)
@compute @workgroup_size(64)
fn k_body_resolve(@builtin(local_invocation_index) t: u32) {
  if (t != 0u) { return; }
  let dt = U.ph0.y;
  for (var b = 0u; b < NBODY; b++) {
    if (btype(b) < 0.5) { continue; }
    var B = load_body(b);
    let base = U.io2.w + 6u * b;
    let J = vec3f(f32(atomicLoad(&A[base])), f32(atomicLoad(&A[base + 1u])), f32(atomicLoad(&A[base + 2u]))) / IMP_SCALE;
    let T = vec3f(f32(atomicLoad(&A[base + 3u])), f32(atomicLoad(&A[base + 4u])), f32(atomicLoad(&A[base + 5u]))) / IMP_SCALE;
    let dv = B.im * J;
    let dw = inv_inertia_world(bbase(b), B.q, T);
    B.v += dv;
    B.w += dw;
    B.x += dv * dt;
    B.q = normalize(B.q + 0.5 * dt * qmul(vec4f(dw, 0.0), B.q));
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
      // contact point / normal (from a to b) / depth
      var n = vec3f(0.0, 1.0, 0.0);
      var pen = 0.0;
      var p = vec3f(0.0);
      if (A0.kind < 1.5 && B0.kind < 1.5) {
        let l = length(dc);
        n = dc / max(l, 1e-6);
        pen = rr - l;
        p = A0.x + n * A0.r;
      } else {
        // sample: sphere centre (minus radius) or box corners of one body against the other's distance field
        for (var side = 0u; side < 2u; side++) {
          var S = B0;   // the sampled body
          var O = a;    // the obstacle body index
          if (side == 0u) { S = A0; O = b; }
          let sgn = select(-1.0, 1.0, side == 0u);   // normal from a to b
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
      // b pushed along +n, a along -n; relative velocity impulse split by inverse mass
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

// ------------------------------------------------------------------------------------------- stats

var<workgroup> st: array<array<f32, 256>, 6>;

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
    if (x.y < U.ph7.y) { dsum = F[U.fo.y + i]; dcnt = 1.0; }
    spray = select(0.0, 1.0, F[U.fo2.w + i] < U.ph6.w);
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
    let p = U.fo.z + 6u * wid.x;
    for (var k = 0u; k < 6u; k++) { F[p + k] = st[k][0]; }
  }
}

@compute @workgroup_size(256)
fn k_stats_total(@builtin(local_invocation_index) t: u32) {
  var a: array<f32, 6>;
  for (var k = 0u; k < 6u; k++) { a[k] = 0.0; }
  for (var b = t; b < U.sz2.z; b += 256u) {
    let p = U.fo.z + 6u * b;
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
    let e = U.fo.w;
    let inv_n = U.ph5.z;
    F[e + EX_KE] = st[0][0] * inv_n;
    F[e + EX_MY] = st[1][0] * inv_n;
    F[e + EX_DENS] = st[2][0] / max(st[3][0], 1.0);
    F[e + EX_SPRAY] = st[4][0];
    F[e + EX_VMAX] = st[5][0];
    let cb = U.sz2.w;
    let over = f32(atomicExchange(&A[cb + C_OVER], 0));
    let skin = f32(atomicExchange(&A[cb + C_SKIN], 0));
    F[e + EX_OVER] = over;
    F[e + EX_MAXNB] = f32(atomicExchange(&A[cb + C_MAXNB], 0));
    F[e + EX_SKIN] = skin;
    F[e + EX_PINCH] = f32(atomicExchange(&A[cb + C_PINCH], 0));
    F[e + EX_OVER_T] += over;
    F[e + EX_SKIN_T] += skin;
  }
}

// ------------------------------------------------------------------------------------------- heightfield maps
// HFA: [0, nxz) max splat height (f32 bits, heights >= 0), [nxz, 2 nxz) max foam. HF (vec4) regions of nxz:
// 0 blur-x (h, foam), 1 blur-z (h, foam), 2 final (h, dh/dx, dh/dz, foam), 3 caustic offsets (ox, oz), 4 caustic.

fn nxz() -> u32 { return U.hf.x * U.hf.y; }

@compute @workgroup_size(256)
fn k_hf_clear(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < 4u * nxz()) { atomicStore(&HFA[gid.x], 0u); }
}

const HF_FIX: f32 = 1.0e6;   // fixed point of the surface average sums

// Column height = Shepard average of y + s/2 over the surface particles (bulk-ness below 0.85) within R, weight
// (1 - (r/R)^2)^2 (HFA: [2 nxz] sum w y, [3 nxz] sum w), kept within one spacing below the cap envelope of all bulk
// particles (HFA [0]: max of y + s/2 sqrt(1 - (r/R)^2)), which also stands in where no surface particle reaches. The
// average keeps troughs and has no cap noise; the band stops deep low-bulk particles (under a body) pulling it down.
fn hf_column(c: u32) -> f32 {
  let top = bitcast<f32>(atomicLoad(&HFA[c]));
  let sw = f32(atomicLoad(&HFA[3u * nxz() + c]));
  if (sw < 0.05 * HF_FIX) { return top; }
  let avg = f32(atomicLoad(&HFA[2u * nxz() + c])) / sw;
  return clamp(avg, top - U.ph5.y, top);
}

// bulk particles (not spray) splat a cap of height y + s/2 sqrt(1 - (r/R)^2) into the columns within R; surface
// particles also add to the weighted average
@compute @workgroup_size(256)
fn k_hf_splat(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  if (F[U.fo2.w + i] < U.ph6.w) { return; }
  let x = PS[ps(S_X, i)];
  let R = U.hf2.z;
  let hs = 0.5 * U.ph5.y;
  let cx = U.hf2.x;
  let cz = U.hf2.y;
  let x0 = max(i32(floor((x.x - R) / cx)), 0);
  let x1 = min(i32(floor((x.x + R) / cx)), i32(U.hf.x) - 1);
  let z0 = max(i32(floor((x.z - R) / cz)), 0);
  let z1 = min(i32(floor((x.z + R) / cz)), i32(U.hf.y) - 1);
  let foam = x.w;
  let surf = F[U.fo2.w + i] < 0.85;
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

fn hf1(x: i32, z: i32) -> f32 {   // particle surface + ripple layer
  let cx = clamp(x, 0, i32(U.hf.x) - 1);
  let cz = clamp(z, 0, i32(U.hf.y) - 1);
  let c = u32(cz) * U.hf.x + u32(cx);
  return HF[nxz() + c].x + HF[5u * nxz() + c].x;
}

// gradient, and where a vertical light ray refracted at the surface lands on the floor (offset from the column)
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

// Ripple layer (render only): a 2D wave equation on the heightfield grid, u_tt = c^2 lap u, with c = 0.25 m/s (a
// capillary-gravity ripple of a few cm), reflecting off the panes (mirrored edges), damped to e^-1 in ~2 s. The particle
// surface carries the slosh and waves; at ~1.5 cm spacing its noise at rest is as large as a fingertip's ripples, so
// pokes and splashes also kick this layer, which is added to the surface height before the gradient (HF[5 nxz]: x = u,
// y = previous u, z = next u).
const RIPPLE_C: f32 = 0.25;
const RIPPLE_DAMP: f32 = 0.996;

fn rip(x: i32, z: i32) -> f32 {
  let cx = clamp(x, 0, i32(U.hf.x) - 1);
  let cz = clamp(z, 0, i32(U.hf.y) - 1);
  return HF[5u * nxz() + u32(cz) * U.hf.x + u32(cx)].x;
}

// a smooth dent of depth d and radius R at (x, z), applied to u and its previous value (it starts at rest)
@compute @workgroup_size(256)
fn k_ripple_kick(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  let m = nxz();
  if (c >= m) { return; }
  let e = U.fo.w + EX_RIPPLE;
  let p = vec2f((f32(c % U.hf.x) + 0.5) * U.hf2.x, (f32(c / U.hf.x) + 0.5) * U.hf2.y);
  let r = length(p - vec2f(F[e], F[e + 1u]));
  if (r >= F[e + 2u]) { return; }
  let dent = -F[e + 3u] * 0.5 * (1.0 + cos(3.14159265 * r / F[e + 2u]));
  let v = HF[5u * m + c];
  HF[5u * m + c] = vec4f(v.x + dent, v.y + dent, v.z, 0.0);
}

// one leapfrog step of dt = 1/120 s into z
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
  HF[5u * m + c] = vec4f(v.x, v.y, v.x + RIPPLE_DAMP * (v.x - v.y) + lap, 0.0);   // velocity damping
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

// caustic intensity = area before / area after refraction = 1 / det(I + d offset / d x): exactly 1 on a flat surface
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

// surface statistics over the interior of the map (2 spacings away from the glass): mean, rms (about the rest level,
// so fp32 does not cancel), min, max, max slope, max foam
@compute @workgroup_size(256)
fn k_hf_stats(@builtin(local_invocation_index) t: u32) {
  let m = nxz();
  let mx = i32(ceil(2.0 * U.ph5.y / U.hf2.x));
  let mz = i32(ceil(2.0 * U.ph5.y / U.hf2.y));
  let ref_h = 2.0 * U.ph7.y;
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
    let e = U.fo.w;
    let mean = st[0][0] / max(st[2][0], 1.0);
    F[e + EX_HMEAN] = ref_h + mean;
    F[e + EX_HRMS] = sqrt(max(st[1][0] / max(st[2][0], 1.0) - mean * mean, 0.0));
    F[e + EX_HMIN] = st[3][0];
    F[e + EX_HMAX] = st[4][0];
    F[e + EX_HSLOPE] = slope_max;
    F[e + EX_FOAM] = st[5][0];
  }
}
