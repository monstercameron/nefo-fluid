// Optional kernels appended to fluid.wgsl / fluid_f16.wgsl by the browser host (fluid.js buildSource):
//   - the classical Jacobi finish (sim/solver.py jacobi_iteration, engine/kernels.cu k_jacobi), run after the K
//     learned iterations of a step;
//   - the demo's runtime stabilisers (viewer3d/server.py mechanical_energy / dissipate): energy limiter and damping,
//     plus the spray fraction for the stats, all on the GPU with no per-frame readback;
//   - a pointer poke (velocity impulse near the cursor).
// Uses the main file's bindings, Params and helpers. F regions: U.fo2.z = per-workgroup partials (3 per workgroup),
// U.fo2.w = demo scalars (EX_* below; the host writes the controls and the poke, the kernels the rest).

const JACOBI_ALPHA: f32 = 0.1;   // sim/sweep.py JACOBI_ALPHA (= engine/kernels.cu)

const EX_E0: u32 = 0u;       // mechanical energy per particle at the step start (after the poke)
const EX_FACTOR: u32 = 1u;   // velocity factor applied after the step (limiter x damping)
const EX_KIN: u32 = 2u;      // mean |v|^2 / 2 after the step
const EX_MY: u32 = 3u;       // mean height after the step
const EX_SPRAY: u32 = 4u;    // isolated fraction (< 2 neighbours within 1.5 spacings, sim/bench.py isolated_fraction)
const EX_LIMIT: u32 = 5u;    // host: limiter on (1) / off (0)
const EX_DAMP: u32 = 6u;     // host: damping factor per step (1 = off)
const EX_POKE: u32 = 8u;     // host: centre x, y, radius, cursor velocity x, y (m/s), outward burst (m/s), pull

override EMODE: u32 = 0u;    // energy kernels: 0 step start, 1 after the step

// One Jacobi iteration, after sort (candidate) + k_neighbours (VIS = 2) + k_gradient: move = -alpha g / diag with the
// Gauss-Newton diagonal (sim/fluid.py gauss_newton_diagonal), smooth truncation, box clamp. Leaves the learned
// history (lg, lu) alone. New positions go to dir; k_jacobi_commit moves them to the candidate.
@compute @workgroup_size(256)
fn k_jacobi(@builtin(global_invocation_id) gid: vec3u) {
  let n = N();
  let i = gid.x;
  if (i >= n) { return; }
  let xi = PS[ps(S_CAND, i)];
  let g = PS[ps(S_G, i)];
  let cnt = I[U.io1.y + i];
  let inv_h = U.ph1.y;
  let gc = U.ph2.x * U.ph2.y;   // gradC / rho0
  var own = vec2f(0.0);
  var crs = vec2f(0.0);
  for (var k = 0u; k < cnt; k++) {
    let j = I[U.io1.z + k * n + i];
    let d = xi - PS[ps(S_CAND, j)];
    let q = sqrt(d.x * d.x + d.y * d.y + 1e-30) * inv_h;
    let tq = max(1.0 - q, 0.0);
    let w = (gc * tq * tq * tq) * d;
    own += w;
    if (F[U.fo.x + j] > 0.0) { crs += w * w; }
  }
  let tw = U.ph3.y;
  let S = wall_fill(xi.x) + wall_fill(tw - xi.x);
  let Fl = wall_fill(xi.y);
  own.x += (wall_fill_grad(xi.x) - wall_fill_grad(tw - xi.x)) * (1.0 - Fl);
  own.y += wall_fill_grad(xi.y) * (1.0 - S);
  let r = U.ph3.z;
  let walls = vec2f(select(0.0, U.ph2.w, xi.x < r || xi.x > tw - r), select(0.0, U.ph2.w, xi.y < r));
  let act = select(0.0, 1.0, F[U.fo.x + i] > 0.0);
  var visc = 0.0;
  if (U.sz2.z != 0u) {
    let vc = I[U.io1.w + i];
    for (var k = 0u; k < vc; k++) { visc += F[U.fo.z + k * n + i]; }
    visc *= U.ph3.x;
  }
  let diag = vec2f(U.ph0.w + visc) + U.ph2.z * (act * own * own + crs) + walls;
  let u = -JACOBI_ALPHA * g / diag;
  let len = max(sqrt(u.x * u.x + u.y * u.y), 1e-30);
  let lim = U.ph3.w;
  let m = xi + u * (lim * tanh_s(len / lim) / len);
  PS[ps(S_DIR, i)] = vec2f(clamp(m.x, 0.0, tw), max(m.y, 0.0));
}

@compute @workgroup_size(256)
fn k_jacobi_commit(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i < N()) { PS[ps(S_CAND, i)] = PS[ps(S_DIR, i)]; }
}

// ------------------------------------------------------------------------------------------- energy + damping

var<workgroup> ex_a: array<f32, 256>;
var<workgroup> ex_b: array<f32, 256>;
var<workgroup> ex_c: array<f32, 256>;

// per-workgroup sums of |v|^2 / 2, y and (EMODE 1, after finish_step) isolated particles
@compute @workgroup_size(256)
fn k_energy_part(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) t: u32,
                 @builtin(workgroup_id) wid: vec3u) {
  let n = N();
  let i = gid.x;
  var ke = 0.0;
  var y = 0.0;
  var iso = 0.0;
  if (i < n) {
    let v = PS[ps(S_V, i)];
    let x = PS[ps(S_X, i)];
    ke = 0.5 * (v.x * v.x + v.y * v.y);
    y = x.y;
    if (EMODE == 1u) {   // the last iteration's neighbour lists (slots unchanged until the next begin_step)
      let s = 2.0 * U.ph3.z;
      let r2 = 2.25 * s * s;
      let cnt = I[U.io1.y + i];
      var close = 0u;
      for (var k = 0u; k < cnt; k++) {
        let d = x - PS[ps(S_X, I[U.io1.z + k * n + i])];
        if (d.x * d.x + d.y * d.y < r2) { close++; }
      }
      iso = select(0.0, 1.0, close < 2u);
    }
  }
  ex_a[t] = ke;
  ex_b[t] = y;
  ex_c[t] = iso;
  workgroupBarrier();
  for (var o = 128u; o > 0u; o >>= 1u) {
    if (t < o) {
      ex_a[t] += ex_a[t + o];
      ex_b[t] += ex_b[t + o];
      ex_c[t] += ex_c[t + o];
    }
    workgroupBarrier();
  }
  if (t == 0u) {
    let p = U.fo2.z + 3u * wid.x;
    F[p] = ex_a[0];
    F[p + 1u] = ex_b[0];
    F[p + 2u] = ex_c[0];
  }
}

// one workgroup. EMODE 0: E0 = mean(|v|^2/2) + g mean(y). EMODE 1: the velocity factor of the limiter (scale v so the
// mechanical energy does not exceed E0; viewer3d/server.py dissipate) times the damping factor, and the stats.
@compute @workgroup_size(256)
fn k_energy_total(@builtin(local_invocation_index) t: u32) {
  var ke = 0.0;
  var y = 0.0;
  var iso = 0.0;
  for (var b = t; b < U.tl.z; b += 256u) {
    let p = U.fo2.z + 3u * b;
    ke += F[p];
    y += F[p + 1u];
    iso += F[p + 2u];
  }
  ex_a[t] = ke;
  ex_b[t] = y;
  ex_c[t] = iso;
  workgroupBarrier();
  for (var o = 128u; o > 0u; o >>= 1u) {
    if (t < o) {
      ex_a[t] += ex_a[t + o];
      ex_b[t] += ex_b[t + o];
      ex_c[t] += ex_c[t + o];
    }
    workgroupBarrier();
  }
  if (t == 0u) {
    let e = U.fo2.w;
    let inv_n = U.ph4.z;
    let grav = U.ph4.y * U.ph0.w;   // (g dt^2) / dt^2
    let kin = ex_a[0] * inv_n;
    let my = ex_b[0] * inv_n;
    if (EMODE == 0u) {
      F[e + EX_E0] = kin + grav * my;
    } else {
      let allowed = max(F[e + EX_E0] - grav * my, 0.0);
      var f = 1.0;
      if (F[e + EX_LIMIT] > 0.5 && kin > allowed) { f = sqrt(allowed / max(kin, 1e-30)); }
      F[e + EX_FACTOR] = f * F[e + EX_DAMP];
      F[e + EX_KIN] = kin;
      F[e + EX_MY] = my;
      F[e + EX_SPRAY] = ex_c[0] * inv_n;
    }
  }
}

@compute @workgroup_size(256)
fn k_scale_v(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i < N()) { PS[ps(S_V, i)] *= F[U.fo2.w + EX_FACTOR]; }
}

// pointer poke before the step, inside radius R with weight w = (1 - r / R)^2:
//   v += w (pull (u - v) + burst * outward)   (u: cursor velocity, pull in [0, 1]; burst: outward kick, m/s)
@compute @workgroup_size(256)
fn k_poke(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N()) { return; }
  let e = U.fo2.w + EX_POKE;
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
