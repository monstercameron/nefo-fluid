// Renderer of the FLIP 3D fish tank (tank3d_flip.js): a copy of tank3d_render.wgsl (the PBF tank renderer), kept
// separate so the two tanks can evolve independently. Three passes:
//   1. spray sprites: particles with too few neighbours to belong to the bulk (droplets, sheets) as sphere-depth
//      sprites (linear depth + foam), the screen-space part of the water;
//   2. narrow-range bilateral depth filter (Truong & Yuksel 2018 style: samples far behind are dropped, samples in
//      front clamped to a narrow band), separable, run on the spray depth;
//   3. composite: an analytic ray tracer of the room, table, glass tank (pane thickness, green edges, Fresnel), gravel
//      bed, light bar and dropped bodies, with the water body = tank interior below the simulated heightfield
//      (ray-marched, so the glass contact and waterline are exact). Air-water refraction and reflection (Fresnel),
//      total internal reflection under the surface and at the side panes, Beer-Lambert absorption, caustics from the
//      heightfield's refraction Jacobian (exactly 1 on a flat surface), foam from the particles' foam values.

struct RU {
  invVP: mat4x4f,
  proj: mat4x4f,
  view: mat4x4f,
  cam: vec4f,     // camera position, 0
  fwd: vec4f,     // camera forward, 0
  res: vec4f,     // width, height, 1/width, 1/height
  tank: vec4f,    // W (x), glass top y, D (z), glass thickness
  tank2: vec4f,   // gravel depth, trim height, table top y, wall z
  hfd: vec4f,     // heightfield nx, nz, cell x, cell z
  hfs: vec4f,     // unused, light-bar gloss intensity, rest level, particle spacing
  bar: vec4f,     // light bar x0, x1, underside y, centre z
  par: vec4f,     // sprite radius, bulk threshold, absorption scale, exposure
  flt: vec4f,     // filter world sigma, depth band, max radius px, bar intensity
  idx: vec4u,     // n particles, F bodies offset, nxz, F bulk offset
  idx2: vec4u,    // debug view, n, F scalars offset (live heightfield min/max), 0
}

@group(0) @binding(0) var<uniform> R: RU;
@group(0) @binding(1) var<storage, read> PS: array<vec4f>;
@group(0) @binding(2) var<storage, read> FB: array<f32>;
@group(0) @binding(3) var<storage, read> HF: array<vec4f>;

const PI: f32 = 3.14159265;

// ------------------------------------------------------------------------------------------- 1. spray sprites

struct SprOut {
  @builtin(position) pos: vec4f,
  @location(0) @interpolate(flat) vc: vec3f,
  @location(1) uv: vec2f,
  @location(2) @interpolate(flat) foam: f32,
  @location(3) @interpolate(flat) rad: f32,
}

@vertex
fn vs_spray(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SprOut {
  var o: SprOut;
  o.vc = vec3f(0.0);
  o.uv = vec2f(0.0);
  o.foam = 0.0;
  o.rad = 0.0;
  let bulk = FB[R.idx.w + ii];
  if (bulk >= R.par.y) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  var corners = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0),
                                vec2f(1.0, -1.0), vec2f(1.0, 1.0));
  let uv = corners[vi];
  let p = PS[ii];
  let vc = (R.view * vec4f(p.xyz, 1.0)).xyz;
  // ballistic droplets (bulk < 0) are drawn smaller, about 0.35 s, varied per particle
  var rad = R.par.x;
  if (bulk < 0.0) { rad *= 0.4 + 0.3 * fract(f32(ii) * 0.6180339); }
  o.pos = R.proj * vec4f(vc + vec3f(uv * rad, 0.0), 1.0);
  o.vc = vc;
  o.uv = uv;
  o.foam = p.w;
  o.rad = rad;
  return o;
}

struct SprFrag {
  @location(0) depth: f32,
  @location(1) foam: f32,
  @builtin(frag_depth) fd: f32,
}

@fragment
fn fs_spray(in: SprOut) -> SprFrag {
  let d2 = dot(in.uv, in.uv);
  if (d2 > 1.0) { discard; }
  let pv = in.vc + vec3f(in.uv * in.rad, sqrt(1.0 - d2) * in.rad);
  let clip = R.proj * vec4f(pv, 1.0);
  var o: SprFrag;
  o.fd = clip.z / clip.w;
  o.depth = -pv.z;
  o.foam = in.foam;
  return o;
}

// ------------------------------------------------------------------------------------------- full-screen triangle

@vertex
fn vs_full(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(p[vi], 0.0, 1.0);
}

// ------------------------------------------------------------------------------------------- 2. depth filter

@group(1) @binding(0) var T_in: texture_2d<f32>;
override FDIR: u32 = 0u;

@fragment
fn fs_filter(@builtin(position) fc: vec4f) -> @location(0) f32 {
  let p = vec2i(fc.xy);
  let z = textureLoad(T_in, p, 0).x;
  if (z > 1e4) { return z; }
  let spx = R.flt.x * R.proj[1][1] * 0.5 * R.res.y / z;   // world sigma in pixels at this depth
  let rad = i32(min(ceil(2.0 * spx), R.flt.z));
  if (rad < 1) { return z; }
  let dir = select(vec2i(0, 1), vec2i(1, 0), FDIR == 0u);
  let band = R.flt.y;
  var s = 0.0;
  var w = 0.0;
  let dims = vec2i(textureDimensions(T_in));
  for (var k = -rad; k <= rad; k++) {
    let q = clamp(p + k * dir, vec2i(0), dims - 1);
    var zj = textureLoad(T_in, q, 0).x;
    if (zj > z + band) { continue; }
    zj = max(zj, z - band);
    let g = exp(-0.5 * f32(k * k) / (spx * spx));
    s += g * zj;
    w += g;
  }
  return s / max(w, 1e-6);
}

// ------------------------------------------------------------------------------------------- 3. composite

@group(1) @binding(1) var T_spray: texture_2d<f32>;
@group(1) @binding(2) var T_foam: texture_2d<f32>;

fn hash3(p: vec3f) -> f32 {
  var q = fract(p * 0.1031);
  q += dot(q, q.zyx + 31.32);
  return fract((q.x + q.y) * q.z);
}
fn hash2(p: vec2f) -> vec2f {
  let q = vec2f(dot(p, vec2f(127.1, 311.7)), dot(p, vec2f(269.5, 183.3)));
  return fract(sin(q) * 43758.5453);
}
fn vnoise(p: vec3f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash3(i), hash3(i + vec3f(1, 0, 0)), u.x), mix(hash3(i + vec3f(0, 1, 0)), hash3(i + vec3f(1, 1, 0)), u.x), u.y),
             mix(mix(hash3(i + vec3f(0, 0, 1)), hash3(i + vec3f(1, 0, 1)), u.x), mix(hash3(i + vec3f(0, 1, 1)), hash3(i + vec3f(1, 1, 1)), u.x), u.y), u.z);
}
fn fbm(p: vec3f) -> f32 { return 0.5 * vnoise(p) + 0.25 * vnoise(2.03 * p) + 0.125 * vnoise(4.01 * p); }

// Voronoi: (F1, F2 - F1, cell id hash)
fn voronoi(p: vec2f) -> vec3f {
  let i = floor(p);
  let f = fract(p);
  var d1 = 8.0;
  var d2 = 8.0;
  var id = 0.0;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let g = vec2f(f32(x), f32(y));
      let h = hash2(i + g);
      let o = g + 0.15 + 0.7 * h - f;
      let d = dot(o, o);
      if (d < d1) { d2 = d1; d1 = d; id = h.x + 7.0 * h.y; } else if (d < d2) { d2 = d; }
    }
  }
  return vec3f(sqrt(d1), sqrt(d2) - sqrt(d1), fract(id));
}

fn qrot(q: vec4f, v: vec3f) -> vec3f {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}
fn qinv(q: vec4f) -> vec4f { return vec4f(-q.xyz, q.w); }

// ---------------------------------------------------------------- scene geometry

const M_NONE: u32 = 0u;
const M_WALL: u32 = 1u;
const M_TABLE: u32 = 2u;
const M_FLOOR: u32 = 3u;
const M_TRIM: u32 = 4u;
const M_BAR: u32 = 5u;
const M_GRAVEL: u32 = 7u;
const M_BALL: u32 = 8u;
const M_CRATE: u32 = 9u;
const M_STONE: u32 = 10u;

struct Hit { t: f32, n: vec3f, m: u32, b: u32 }

// slab test: (t near, t far), near face normal via out param
fn box_t(ro: vec3f, rd: vec3f, bmin: vec3f, bmax: vec3f) -> vec2f {
  let inv = 1.0 / rd;
  let t0 = (bmin - ro) * inv;
  let t1 = (bmax - ro) * inv;
  let tn = min(t0, t1);
  let tf = max(t0, t1);
  return vec2f(max(max(tn.x, tn.y), tn.z), min(min(tf.x, tf.y), tf.z));
}

fn box_normal(ro: vec3f, rd: vec3f, bmin: vec3f, bmax: vec3f, t: f32) -> vec3f {
  let p = ro + rd * t;
  let c = 0.5 * (bmin + bmax);
  let e = 0.5 * (bmax - bmin);
  let d = (p - c) / e;
  let a = abs(d);
  if (a.x > a.y && a.x > a.z) { return vec3f(sign(d.x), 0.0, 0.0); }
  if (a.y > a.z) { return vec3f(0.0, sign(d.y), 0.0); }
  return vec3f(0.0, 0.0, sign(d.z));
}

fn W() -> f32 { return R.tank.x; }
fn HT() -> f32 { return R.tank.y; }
fn D() -> f32 { return R.tank.z; }
fn TG() -> f32 { return R.tank.w; }
fn GR() -> f32 { return R.tank2.x; }

const NBOX: u32 = 13u;

// static boxes: min, max, material
fn sbox(k: u32) -> array<vec4f, 2> {
  let w = W();
  let d = D();
  let tg = TG();
  let ht = HT();
  let yb = -GR() - tg;            // outside bottom of the glass
  let ty = R.tank2.z;             // table top
  let e = tg + 0.006;             // trim reach outside the inner faces
  let th = R.tank2.y;             // trim height
  let lip = 0.004;
  switch (k) {
    case 0u: { return array<vec4f, 2>(vec4f(-0.75, ty - 0.045, R.tank2.w, f32(M_TABLE)), vec4f(w + 0.75, ty, d + 0.42, 0.0)); }
    case 1u: { return array<vec4f, 2>(vec4f(-3.0, ty - 0.9, R.tank2.w - 0.05, f32(M_WALL)), vec4f(w + 3.0, ty + 2.2, R.tank2.w, 0.0)); }
    case 2u: { return array<vec4f, 2>(vec4f(-3.0, ty - 0.95, R.tank2.w - 0.05, f32(M_FLOOR)), vec4f(w + 3.0, ty - 0.9, d + 3.0, 0.0)); }
    case 3u: { return array<vec4f, 2>(vec4f(0.03, R.bar.z, R.bar.w - 0.045, f32(M_BAR)), vec4f(w - 0.03, R.bar.z + 0.022, R.bar.w + 0.045, 0.0)); }
    // top trim: front, back, left, right (covers the glass top edge, a small lip inside)
    case 4u: { return array<vec4f, 2>(vec4f(-e, ht - th, d - lip, f32(M_TRIM)), vec4f(w + e, ht + 0.004, d + e, 0.0)); }
    case 5u: { return array<vec4f, 2>(vec4f(-e, ht - th, -e, f32(M_TRIM)), vec4f(w + e, ht + 0.004, lip, 0.0)); }
    case 6u: { return array<vec4f, 2>(vec4f(-e, ht - th, -e, f32(M_TRIM)), vec4f(lip, ht + 0.004, d + e, 0.0)); }
    case 7u: { return array<vec4f, 2>(vec4f(w - lip, ht - th, -e, f32(M_TRIM)), vec4f(w + e, ht + 0.004, d + e, 0.0)); }
    // base frame
    case 8u: { return array<vec4f, 2>(vec4f(-e, ty, d + tg - 0.0005, f32(M_TRIM)), vec4f(w + e, yb + th, d + e, 0.0)); }
    case 9u: { return array<vec4f, 2>(vec4f(-e, ty, -e, f32(M_TRIM)), vec4f(w + e, yb + th, -tg + 0.0005, 0.0)); }
    case 10u: { return array<vec4f, 2>(vec4f(-e, ty, -e, f32(M_TRIM)), vec4f(-tg + 0.0005, yb + th, d + e, 0.0)); }
    case 11u: { return array<vec4f, 2>(vec4f(w + tg - 0.0005, ty, -e, f32(M_TRIM)), vec4f(w + e, yb + th, d + e, 0.0)); }
    // gravel bed
    default: { return array<vec4f, 2>(vec4f(0.0, -GR(), 0.0, f32(M_GRAVEL)), vec4f(w, 0.0, d, 0.0)); }
  }
}

fn bb(b: u32) -> u32 { return R.idx.y + 32u * b; }
fn btype(b: u32) -> f32 { return FB[bb(b) + 3u]; }
fn bpos(b: u32) -> vec3f { let o = bb(b); return vec3f(FB[o], FB[o + 1u], FB[o + 2u]); }
fn bq(b: u32) -> vec4f { let o = bb(b) + 8u; return vec4f(FB[o], FB[o + 1u], FB[o + 2u], FB[o + 3u]); }
fn bhe(b: u32) -> vec3f { let o = bb(b) + 16u; return vec3f(FB[o], FB[o + 1u], FB[o + 2u]); }
fn bkind(b: u32) -> u32 { return u32(FB[bb(b) + 19u] + 0.5); }

// nearest opaque hit up to tmax
fn trace_opaque(ro: vec3f, rd: vec3f, tmax: f32) -> Hit {
  var h: Hit;
  h.t = tmax;
  h.m = M_NONE;
  h.b = 99u;
  for (var k = 0u; k < NBOX; k++) {
    let bx = sbox(k);
    let t = box_t(ro, rd, bx[0].xyz, bx[1].xyz);
    if (t.x <= t.y && t.x > 1e-4 && t.x < h.t) {
      h.t = t.x;
      h.n = box_normal(ro, rd, bx[0].xyz, bx[1].xyz, t.x);
      h.m = u32(bx[0].w);
    }
  }
  for (var b = 0u; b < 8u; b++) {
    let ty = btype(b);
    if (ty < 0.5) { continue; }
    let c = bpos(b);
    if (ty < 1.5) {
      let r = FB[bb(b) + 15u];
      let oc = ro - c;
      let bq2 = dot(oc, rd);
      let cc = dot(oc, oc) - r * r;
      let disc = bq2 * bq2 - cc;
      if (disc > 0.0) {
        let t = -bq2 - sqrt(disc);
        if (t > 1e-4 && t < h.t) { h.t = t; h.n = normalize(oc + rd * t); h.m = M_BALL + bkind(b); h.b = b; }
      }
    } else {
      let q = bq(b);
      let he = bhe(b);
      let lo = qrot(qinv(q), ro - c);
      let ld = qrot(qinv(q), rd);
      let t = box_t(lo, ld, -he, he);
      if (t.x <= t.y && t.x > 1e-4 && t.x < h.t) {
        h.t = t.x;
        h.n = qrot(q, box_normal(lo, ld, -he, he, t.x));
        h.m = M_BALL + bkind(b);
        h.b = b;
      }
    }
  }
  return h;
}

// ---------------------------------------------------------------- heightfield

fn nxz() -> u32 { return R.idx.z; }

struct HS { h: f32, g: vec2f, foam: f32 }

fn hf_at(x: f32, z: f32) -> HS {
  let nx = i32(R.hfd.x);
  let nz = i32(R.hfd.y);
  let gx = clamp(x / R.hfd.z - 0.5, 0.0, f32(nx - 1));
  let gz = clamp(z / R.hfd.w - 0.5, 0.0, f32(nz - 1));
  let ix = min(i32(gx), nx - 2);
  let iz = min(i32(gz), nz - 2);
  let fx = gx - f32(ix);
  let fz = gz - f32(iz);
  let b = 2u * nxz() + u32(iz * nx + ix);
  let a00 = HF[b];
  let a10 = HF[b + 1u];
  let a01 = HF[b + u32(nx)];
  let a11 = HF[b + u32(nx) + 1u];
  let v = mix(mix(a00, a10, fx), mix(a01, a11, fx), fz);
  var s: HS;
  s.h = v.x;
  s.g = v.yz;
  s.foam = v.w;
  return s;
}

fn hf_h(p: vec3f) -> f32 { return hf_at(p.x, p.z).h; }

// shading normal from the gradient map filtered by a quadratic B-spline (C1, so highlights do not show the map's
// cells as scallops; the height itself stays bilinear)
fn hf_normal(p: vec3f) -> vec3f {
  let nx = i32(R.hfd.x);
  let nz = i32(R.hfd.y);
  let gx = clamp(p.x / R.hfd.z - 0.5, 0.0, f32(nx - 1));
  let gz = clamp(p.z / R.hfd.w - 0.5, 0.0, f32(nz - 1));
  let ix = i32(floor(gx + 0.5));
  let iz = i32(floor(gz + 0.5));
  let tx = gx - f32(ix) + 0.5;
  let tz = gz - f32(iz) + 0.5;
  let wx = vec3f(0.5 * (1.0 - tx) * (1.0 - tx), 0.75 - (tx - 0.5) * (tx - 0.5), 0.5 * tx * tx);
  let wz = vec3f(0.5 * (1.0 - tz) * (1.0 - tz), 0.75 - (tz - 0.5) * (tz - 0.5), 0.5 * tz * tz);
  var g = vec2f(0.0);
  for (var b = 0; b < 3; b++) {
    let zz = clamp(iz - 1 + b, 0, nz - 1);
    for (var a = 0; a < 3; a++) {
      let xx = clamp(ix - 1 + a, 0, nx - 1);
      g += wx[a] * wz[b] * HF[2u * nxz() + u32(zz * nx + xx)].yz;
    }
  }
  return normalize(vec3f(-g.x, 1.0, -g.y));
}

// glossy highlight of the lid's light bar on the water surface seen from above: the reflected ray meets the bar's
// plane at q; a lobe around the bar's emitting strip, widening with the distance travelled (a slightly rough surface)
fn bar_gloss(p: vec3f, n: vec3f, rd: vec3f) -> vec3f {
  let r = reflect(rd, n);
  if (r.y <= 0.02) { return vec3f(0.0); }
  let t = (R.bar.z - p.y) / r.y;
  let q = p + r * t;
  let sg = 0.006 + 0.05 * t;
  let dz = max(abs(q.z - R.bar.w) - 0.045, 0.0) / sg;
  let dx = max(max(R.bar.x - q.x, q.x - R.bar.y), 0.0) / sg;
  let key = pow(max(dot(r, normalize(KEY_DIR)), 0.0), 900.0) * vec3f(5.0, 4.8, 4.4);
  return R.hfs.y * (vec3f(9.0, 8.9, 8.5) * exp(-(dz * dz + dx * dx)) + key);
}

fn caustic_at(x: f32, z: f32) -> f32 {
  let nx = i32(R.hfd.x);
  let nz = i32(R.hfd.y);
  let gx = clamp(x / R.hfd.z - 0.5, 0.0, f32(nx - 1));
  let gz = clamp(z / R.hfd.w - 0.5, 0.0, f32(nz - 1));
  let ix = min(i32(gx), nx - 2);
  let iz = min(i32(gz), nz - 2);
  let fx = gx - f32(ix);
  let fz = gz - f32(iz);
  let b = 4u * nxz() + u32(iz * nx + ix);
  return mix(mix(HF[b].x, HF[b + 1u].x, fx), mix(HF[b + u32(nx)].x, HF[b + u32(nx) + 1u].x, fx), fz);
}

// first t in [t0, t1] where the ray enters the water (from above: y < H) or leaves it (from below: y > H); -1 if none
fn march_hf(ro: vec3f, rd: vec3f, t0in: f32, t1in: f32, below: bool) -> f32 {
  var t0 = t0in;
  var t1 = t1in;
  let lo = FB[R.idx2.z + 12u] - 0.002;   // this frame's heightfield range (pbf3d.wgsl k_hf_stats)
  let hi = FB[R.idx2.z + 13u] + 0.002;
  if (abs(rd.y) > 1e-6) {
    let ta = (lo - ro.y) / rd.y;
    let tb = (hi - ro.y) / rd.y;
    t0 = max(t0, min(ta, tb));
    t1 = min(t1, max(ta, tb));
  } else if (ro.y < lo || ro.y > hi) {
    return select(-1.0, t0, (ro.y < lo) != below);
  }
  if (t1 <= t0) {
    // the ray never crosses the surface band: inside or outside the water for the whole interval
    let p = ro + rd * t0in;
    let inside = p.y < hf_h(p);
    if (below) { return select(t0in, -1.0, inside); }
    return select(-1.0, t0in, inside);
  }
  var prev = t0;
  let p0 = ro + rd * t0;
  var f0 = p0.y - hf_h(p0);
  if (!below && f0 < 0.0) { return t0; }
  if (below && f0 > 0.0) { return t0; }
  let horiz = (t1 - t0) * length(rd.xz);
  let n = clamp(i32(ceil(horiz / (0.7 * R.hfd.z))) + 2, 3, 120);
  let dt = (t1 - t0) / f32(n);
  for (var k = 1; k <= n; k++) {
    let t = t0 + dt * f32(k);
    let p = ro + rd * t;
    let f = p.y - hf_h(p);
    if ((!below && f < 0.0) || (below && f > 0.0)) {
      var a = prev;
      var b = t;
      var fa = f0;
      for (var it = 0; it < 6; it++) {
        let m = 0.5 * (a + b);
        let pm = ro + rd * m;
        let fm = pm.y - hf_h(pm);
        if ((fm < 0.0) == (fa < 0.0)) { a = m; fa = fm; } else { b = m; }
      }
      return 0.5 * (a + b);
    }
    prev = t;
    f0 = f;
  }
  return -1.0;
}

// ---------------------------------------------------------------- lighting + materials

const SIGMA_W: vec3f = vec3f(0.55, 0.12, 0.09);     // clear water absorption (1/m), a slight aqua tint over 0.4 m
const SCATTER_W: vec3f = vec3f(0.02, 0.07, 0.075);  // in-scattered light-bar radiance (the lit water's faint glow)
const SIGMA_S: f32 = 0.7;                              // scattering coefficient (1/m)
const SIGMA_G: vec3f = vec3f(7.0, 1.4, 3.2);        // float glass (iron): green when seen edge-on
const KEY_DIR: vec3f = vec3f(-0.42, 0.74, 0.53);    // room key light (a window, front left, above)

fn sigma_w() -> vec3f { return SIGMA_W * R.par.z; }

fn env(d: vec3f) -> vec3f {   // the room around: ceiling, window glow, dim floor
  let up = clamp(d.y, -1.0, 1.0);
  var c = mix(vec3f(0.05, 0.045, 0.04), vec3f(0.26, 0.26, 0.27), smoothstep(-0.3, 0.7, up));
  let k = normalize(KEY_DIR);
  let w = max(dot(d, k), 0.0);
  c += vec3f(1.6, 1.5, 1.35) * pow(w, 60.0) + vec3f(0.14, 0.13, 0.12) * pow(w, 6.0);
  // ceiling light panel
  if (d.y > 0.0) {
    let p = d.xz / d.y;
    let panel = smoothstep(0.32, 0.28, abs(p.x - 0.1)) * smoothstep(0.22, 0.18, abs(p.y + 0.2));
    c += vec3f(1.4, 1.4, 1.35) * panel;
  }
  return c;
}

fn inside_tank_xz(p: vec3f) -> bool { return p.x > -0.001 && p.x < W() + 0.001 && p.z > -0.001 && p.z < D() + 0.001; }

// light bar irradiance at p (normal n): a line source along x at the bar's underside, emitting downward
fn bar_light(p: vec3f, n: vec3f) -> vec3f {
  let q = vec3f(clamp(p.x, R.bar.x, R.bar.y), R.bar.z, R.bar.w);
  let dv = q - p;
  let dist = length(dv);
  let l = dv / dist;
  let cos_src = max(l.y, 0.0);
  let cos_rcv = max(dot(n, l), 0.0);
  return R.flt.w * vec3f(1.0, 0.98, 0.95) * cos_src * cos_rcv / (dist * 1.6 + 0.08);
}

// soft shadow of the bodies between p and the light bar
fn body_shadow(p: vec3f) -> f32 {
  let q = vec3f(clamp(p.x, R.bar.x, R.bar.y), R.bar.z, R.bar.w);
  let dv = q - p;
  let len = length(dv);
  let l = dv / len;
  var s = 1.0;
  for (var b = 0u; b < 8u; b++) {
    if (btype(b) < 0.5) { continue; }
    let c = bpos(b);
    var r = FB[bb(b) + 15u];
    if (btype(b) > 1.5) { r = 0.8 * length(bhe(b)); }
    let oc = c - p;
    let t = dot(oc, l);
    if (t <= 0.0 || t > len) { continue; }
    let d = length(oc - l * t);
    let pen = 0.25 * r + 0.08 * t;
    s *= smoothstep(r - pen, r + pen, d);
  }
  return s;
}

struct Mat { alb: vec3f, spec: f32, rough: f32, emit: vec3f, n: vec3f }

fn gravel(p2: vec2f, n: vec3f, mpp: f32) -> Mat {
  var m: Mat;
  let size = 0.009;
  let sc = 1.0 / size;
  let detail = clamp((size / mpp - 1.5) / 3.0, 0.0, 1.0);   // pebbles under ~2 px fade to their mean (no aliasing)
  let v = voronoi(p2 * sc);
  let v2 = voronoi(p2 * sc * 1.9 + 17.0);
  let id = v.z;
  // natural river gravel: warm browns, slate greys, the odd pale quartz; each pebble a soft dome, dark gaps between
  var c = mix(vec3f(0.2, 0.15, 0.105), vec3f(0.3, 0.245, 0.185), fract(id * 3.7));
  c = mix(c, vec3f(0.15, 0.145, 0.14), step(0.68, fract(id * 9.1)));
  c = mix(c, vec3f(0.42, 0.39, 0.34), step(0.93, fract(id * 5.3)));
  c *= 0.9 + 0.2 * vnoise(vec3f(p2 * sc * 4.0, id * 10.0));
  let dome = sqrt(max(1.0 - (v.x / 0.62) * (v.x / 0.62), 0.0));
  let crev = smoothstep(0.0, 0.18, v.y) * mix(0.7, 1.0, smoothstep(0.0, 0.2, v2.y));
  m.alb = mix(vec3f(0.19, 0.16, 0.125), c * (0.25 + 0.75 * crev) * (0.6 + 0.4 * dome), detail);
  m.spec = 0.25;
  m.rough = 0.5;
  m.emit = vec3f(0.0);
  m.n = n;
  return m;
}

fn material(h: Hit, p: vec3f) -> Mat {
  var m: Mat;
  m.alb = vec3f(0.5);
  m.spec = 0.04;
  m.rough = 0.8;
  m.emit = vec3f(0.0);
  m.n = h.n;
  switch (h.m) {
    case 1u: {   // wall: oak slat panel behind the tank, plaster elsewhere
      let ty = R.tank2.z;
      if (p.y > ty && p.y < ty + 1.25 && p.x > -0.9 && p.x < W() + 0.9) {
        let u = (p.x + 3.0) / 0.034;
        let f = fract(u);
        let slat = floor(u);
        let gap = smoothstep(0.7, 0.74, f) * (1.0 - smoothstep(0.96, 1.0, f));
        let grain = fbm(vec3f(slat * 3.1, p.y * 9.0, 0.0)) * 0.5 + fbm(vec3f(f * 6.0, p.y * 70.0, slat)) * 0.25;
        let oak = mix(vec3f(0.3, 0.2, 0.12), vec3f(0.42, 0.29, 0.18), grain + 0.15 * hash3(vec3f(slat, 1.0, 2.0)));
        m.alb = mix(oak, vec3f(0.025, 0.022, 0.02), gap);
        m.n = normalize(h.n + vec3f(0.35 * (f - 0.35) * (1.0 - gap), 0.0, 0.0));
        // a thin horizontal shelf light across the panel: the sharp horizontal edge the water's grazing reflection
        // shows (and ripples bend)
        let strip = smoothstep(0.009, 0.006, abs(p.y - ty - 0.47));
        m.emit = vec3f(2.4, 2.25, 2.0) * strip;
        m.alb *= 1.0 - strip;
        m.spec = 0.03;
      } else {
        m.alb = vec3f(0.62, 0.6, 0.56) * (0.94 + 0.06 * fbm(p * 20.0));
      }
    }
    case 2u: {   // walnut table
      let g = fbm(vec3f(p.x * 2.5, p.z * 45.0 + 3.0 * fbm(vec3f(p.x * 3.0, 0.0, p.z * 3.0)), 0.0));
      m.alb = mix(vec3f(0.17, 0.095, 0.05), vec3f(0.33, 0.2, 0.11), g);
      m.spec = 0.06;
      m.rough = 0.35;
      // contact shadow under and around the tank
      let ex = max(max(-TG() - p.x, p.x - W() - TG()), 0.0);
      let ez = max(max(-TG() - p.z, p.z - D() - TG()), 0.0);
      m.alb *= 0.45 + 0.55 * smoothstep(0.0, 0.07, length(vec2f(ex, ez)));
    }
    case 3u: { m.alb = vec3f(0.08, 0.075, 0.07); }
    case 4u: { m.alb = vec3f(0.018); m.spec = 0.05; m.rough = 0.3; }
    case 5u: {
      m.alb = vec3f(0.06, 0.062, 0.066);
      m.spec = 0.06;
      m.rough = 0.25;
      if (h.n.y < -0.5) { m.emit = vec3f(9.0, 8.9, 8.5); m.alb = vec3f(0.0); }
    }
    case 7u: {
      let mpp = length(p - R.cam.xyz) * R.res.w * 2.0 / R.proj[1][1];
      if (h.n.y > 0.5) { m = gravel(p.xz, h.n, mpp); }
      else if (abs(h.n.z) > 0.5) { m = gravel(p.xy, h.n, mpp); }
      else { m = gravel(p.zy, h.n, mpp); }
    }
    case 8u: {   // floating ball: red / white segments, local frame shows its roll
      let q = bq(h.b);
      let nl = qrot(qinv(q), h.n);
      let seg = floor((atan2(nl.z, nl.x) + PI) / (PI / 3.0));
      let red = (u32(seg) % 2u) == 0u && abs(nl.y) < 0.82;
      m.alb = select(vec3f(0.85, 0.84, 0.8), vec3f(0.78, 0.07, 0.04), red);
      m.spec = 0.06;
      m.rough = 0.12;
    }
    case 9u: {   // pine crate: planks along the long axis, darker frame boards at the edges
      let q = bq(h.b);
      let he = bhe(h.b);
      let pl = qrot(qinv(q), p - bpos(h.b));
      let nl = qrot(qinv(q), h.n);
      let e = he - abs(pl);
      var edge = 1.0;
      var plank = 0.0;
      if (abs(nl.x) > 0.5) { edge = min(e.y, e.z); plank = pl.y / he.y; }
      else if (abs(nl.y) > 0.5) { edge = min(e.x, e.z); plank = pl.z / he.z; }
      else { edge = min(e.x, e.y); plank = pl.y / he.y; }
      let frame = 1.0 - smoothstep(0.011, 0.014, edge);
      let groove = smoothstep(0.035, 0.0, abs(fract(plank * 1.5 + 0.5) - 0.5)) * (1.0 - frame);
      let grain = fbm(vec3f(pl.x * 40.0, pl.y * 4.0 + pl.z * 4.0, 0.0));
      m.alb = mix(vec3f(0.62, 0.45, 0.25), vec3f(0.8, 0.62, 0.38), grain) * (1.0 - 0.6 * groove) * (1.0 - 0.25 * frame);
      m.spec = 0.03;
      m.rough = 0.7;
    }
    case 10u: {   // river stone: mottled grey
      let q = bq(h.b);
      let pl = qrot(qinv(q), p - bpos(h.b));
      let n1 = fbm(pl * 60.0);
      let n2 = vnoise(pl * 220.0);
      m.alb = mix(vec3f(0.17, 0.17, 0.165), vec3f(0.36, 0.35, 0.33), n1) * (0.85 + 0.3 * step(0.86, n2));
      m.n = normalize(h.n + 0.12 * (vec3f(vnoise(pl * 90.0), vnoise(pl * 90.0 + 5.0), vnoise(pl * 90.0 + 9.0)) - 0.5));
      m.spec = 0.04;
      m.rough = 0.45;
    }
    default: {}
  }
  return m;
}

// radiance leaving an opaque surface toward -rd; under = below the water (lit through the surface with caustics)
fn shade(h: Hit, p: vec3f, rd: vec3f, under: bool) -> vec3f {
  var m = material(h, p);
  if (h.m == M_NONE) { return env(rd); }
  let n = m.n;
  var col = m.emit;
  let amb = mix(vec3f(0.035, 0.032, 0.03), vec3f(0.15, 0.155, 0.165), 0.5 + 0.5 * n.y);
  let k = normalize(KEY_DIR);
  let key = vec3f(0.62, 0.57, 0.5) * max(dot(n, k), 0.0);
  let intank = inside_tank_xz(p) && p.y < HT() + 0.002;
  var light = amb;
  if (under) {
    let hs = hf_at(p.x, p.z);
    let depth = max(hs.h - p.y, 0.0);
    let trans = exp(-sigma_w() * depth);
    let caus = mix(1.0, caustic_at(p.x, p.z), smoothstep(0.0, 0.05, depth));
    light = amb * vec3f(0.55, 0.8, 0.82) + bar_light(p, n) * trans * caus * body_shadow(p) + key * 0.3 * trans;
    m.alb *= 0.85;   // wet
  } else if (intank) {
    light = amb * 0.7 + bar_light(p, n) * body_shadow(p) + key * 0.45;
  } else {
    light = amb + key;
  }
  col += m.alb * light;
  // glossy reflection of the key light and the bar
  let hv = normalize(k - rd);
  let sp = pow(max(dot(n, hv), 0.0), mix(400.0, 12.0, m.rough)) * m.spec * 8.0;
  col += sp * vec3f(1.0, 0.97, 0.92) * select(1.0, 0.3, under);
  // environment sheen for the smoother things
  let fr = m.spec + (1.0 - m.spec) * pow(1.0 - max(dot(n, -rd), 0.0), 5.0);
  col += (1.0 - m.rough) * fr * env(reflect(rd, n)) * 0.35 * select(1.0, 0.2, under);
  return col;
}

// ---------------------------------------------------------------- rays
// One iterative tracer (each of trace_opaque, march_hf and shade has a single call site, so the shader compiles
// quickly on every backend): a ray walks segment by segment through air, glass and water; at each interface it
// continues along the stronger branch and queues the other (reflections) for a later pass of the same loop.

fn fresnel(f0: f32, c: f32) -> f32 { return f0 + (1.0 - f0) * pow(1.0 - clamp(c, 0.0, 1.0), 5.0); }

// outward normal of the pane nearest to p (a point on the interior box's side faces)
fn pane_normal(p: vec3f) -> vec3f {
  let d = vec4f(p.x, W() - p.x, p.z, D() - p.z);
  let m = min(min(d.x, d.y), min(d.z, d.w));
  if (m == d.x) { return vec3f(-1.0, 0.0, 0.0); }
  if (m == d.y) { return vec3f(1.0, 0.0, 0.0); }
  if (m == d.z) { return vec3f(0.0, 0.0, -1.0); }
  return vec3f(0.0, 0.0, 1.0);
}

fn outer_min() -> vec3f { return vec3f(-TG(), -GR() - TG(), -TG()); }
fn outer_max() -> vec3f { return vec3f(W() + TG(), HT(), D() + TG()); }
fn inner_min() -> vec3f { return vec3f(0.0, -GR(), 0.0); }
fn inner_max() -> vec3f { return vec3f(W(), 50.0, D()); }   // open top

// length of glass along [0, tmax]: the outer box chord minus the interior chord
fn glass_len(ro: vec3f, rd: vec3f, tmax: f32) -> f32 {
  let ob = box_t(ro, rd, outer_min(), outer_max());
  if (ob.x > ob.y || ob.y <= 0.0) { return 0.0; }
  let a = max(ob.x, 0.0);
  let b = min(ob.y, tmax);
  if (b <= a) { return 0.0; }
  let ib = box_t(ro, rd, inner_min(), inner_max());
  var inner = 0.0;
  if (ib.x <= ib.y) { inner = max(min(ib.y, b) - max(ib.x, a), 0.0); }
  return max(b - a - inner, 0.0);
}

// interior box from inside: exit distance and outward face normal
fn interior_exit(ro: vec3f, rd: vec3f) -> vec4f {
  let inv = 1.0 / rd;
  let t0 = (vec3f(0.0, -GR(), 0.0) - ro) * inv;
  let t1 = (vec3f(W(), HT(), D()) - ro) * inv;
  let tf = max(t0, t1);
  var t = tf.x;
  var n = vec3f(sign(rd.x), 0.0, 0.0);
  if (tf.y < t) { t = tf.y; n = vec3f(0.0, sign(rd.y), 0.0); }
  if (tf.z < t) { t = tf.z; n = vec3f(0.0, 0.0, sign(rd.z)); }
  return vec4f(t, n);
}

const EV_OPAQUE: u32 = 0u;
const EV_ENV: u32 = 1u;
const EV_SURFACE: u32 = 2u;   // the heightfield surface (from above or below)
const EV_PANE: u32 = 3u;      // a pane below the waterline (air -> water entry, or water -> air exit)
const EV_GLASS: u32 = 4u;     // the outer glass face (air side)
const EV_TOP: u32 = 5u;       // water ray leaving through the open top (surface above the glass)

struct Ev { t: f32, kind: u32, n: vec3f, h: Hit }

fn next_event(ro: vec3f, rd: vec3f, water: bool) -> Ev {
  var e: Ev;
  var tmax = 50.0;
  var ex = vec4f(0.0);
  if (water) { ex = interior_exit(ro, rd); tmax = ex.x; }
  let h = trace_opaque(ro, rd, tmax);
  e.h = h;
  e.t = h.t;
  e.kind = select(EV_OPAQUE, EV_ENV, h.m == M_NONE);
  // the water surface: a single march, from below in water, from above in air (inside the interior only)
  var m0 = 0.0005;
  var m1 = -1.0;
  var pane_entry = false;
  if (water) {
    m1 = min(h.t, ex.x);
  } else {
    let ib = box_t(ro, rd, inner_min(), inner_max());
    if (ib.x <= ib.y && ib.y > 0.0 && ib.x < h.t) {
      m0 = max(ib.x, 0.0);
      m1 = min(ib.y, h.t);
      let p0 = ro + rd * ib.x;
      if (ib.x > 0.0 && p0.y > 0.0 && p0.y < HT() && p0.y < hf_h(p0)) {
        pane_entry = true;
        e.t = ib.x;
        e.kind = EV_PANE;
        e.n = pane_normal(p0);
        m1 = -1.0;
      }
    }
  }
  if (m1 > m0) {
    let ts = march_hf(ro, rd, m0, m1, water);
    if (ts > 0.0 && ts < e.t) {
      e.t = ts;
      e.kind = EV_SURFACE;
      e.n = hf_normal(ro + rd * ts);
    }
  }
  // a water ray that meets nothing before the interior box: it leaves through a pane (or the open top)
  if (water && e.kind != EV_SURFACE && (h.m == M_NONE || h.t >= ex.x)) {
    e.t = ex.x;
    e.n = ex.yzw;
    e.kind = select(EV_PANE, EV_TOP, ex.z > 0.5);
  }
  // the outer glass face, before anything else, seen from the air
  if (!water) {
    let ob = box_t(ro, rd, outer_min(), outer_max());
    if (ob.x <= ob.y && ob.x > 1e-4 && ob.x < e.t) {
      let n = box_normal(ro, rd, outer_min(), outer_max(), ob.x);
      if (n.y < 0.5) { e.t = ob.x; e.kind = EV_GLASS; e.n = n; }
    }
  }
  return e;
}

fn aces(x: vec3f) -> vec3f {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

fn pixel_ray(fc: vec2f) -> vec3f {
  let ndc = vec2f(fc.x * R.res.z * 2.0 - 1.0, 1.0 - fc.y * R.res.w * 2.0);
  let w = R.invVP * vec4f(ndc, 1.0, 1.0);
  return normalize(w.xyz / w.w - R.cam.xyz);
}

fn spray_pos(px: vec2i) -> vec4f {   // world position of the filtered spray depth at a pixel (w = 0 if none)
  let z = textureLoad(T_spray, px, 0).x;
  if (z > 1e4) { return vec4f(0.0); }
  let rd = pixel_ray(vec2f(px) + 0.5);
  return vec4f(R.cam.xyz + rd * (z / dot(rd, R.fwd.xyz)), 1.0);
}

fn spray_normal(px: vec2i, sp: vec3f, rd: vec3f) -> vec3f {
  let pr = spray_pos(px + vec2i(1, 0));
  let pl = spray_pos(px - vec2i(1, 0));
  let pu = spray_pos(px + vec2i(0, 1));
  let pd = spray_pos(px - vec2i(0, 1));
  var ddx = pr.xyz - sp;
  if (pr.w == 0.0 || (pl.w > 0.0 && length(sp - pl.xyz) < length(ddx))) { ddx = sp - pl.xyz; }
  var ddy = pu.xyz - sp;
  if (pu.w == 0.0 || (pd.w > 0.0 && length(sp - pd.xyz) < length(ddy))) { ddy = sp - pd.xyz; }
  if ((pr.w == 0.0 && pl.w == 0.0) || (pu.w == 0.0 && pd.w == 0.0)) { return -rd; }
  var n = normalize(cross(ddy, ddx));
  if (dot(n, rd) > 0.0) { n = -n; }
  return n;
}

@fragment
fn fs_composite(@builtin(position) fc: vec4f) -> @location(0) vec4f {
  let rd0 = pixel_ray(fc.xy);
  let ro0 = R.cam.xyz;
  let dbg = R.idx2.x;
  let px = vec2i(fc.xy);
  let sp = spray_pos(px);
  var tspray = 1e9;
  if (sp.w > 0.0) { tspray = length(sp.xyz - ro0); }

  if (dbg == 1u) {   // surface map: height (red), caustic (green), foam (blue) where the camera ray meets the water
    let e = next_event(ro0, rd0, false);
    let p = ro0 + rd0 * e.t;
    let hs = hf_at(p.x, p.z);
    let c = vec3f(0.5 + 150.0 * (hs.h - FB[R.idx2.z + 14u]), caustic_at(p.x, p.z) * 0.35, hs.foam);
    return vec4f(pow(clamp(c, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)), 1.0);
  }

  var qro: array<vec3f, 3>;
  var qrd: array<vec3f, 3>;
  var qw: array<vec3f, 3>;
  var qwet: array<u32, 3>;
  qro[0] = ro0; qrd[0] = rd0; qw[0] = vec3f(1.0); qwet[0] = 0u;
  var qn = 1u;
  var col = vec3f(0.0);
  for (var r = 0u; r < qn; r++) {
    var ro = qro[r];
    var rd = qrd[r];
    var w = qw[r];
    var water = qwet[r] == 1u;
    for (var seg = 0; seg < 7; seg++) {
      if (max(max(w.x, w.y), w.z) < 0.004) { break; }
      let e = next_event(ro, rd, water);
      // the spray in front of the first event of the camera ray: a droplet (reflect + refract through it)
      if (r == 0u && seg <= 1 && tspray < 1e8) {
        let ts = tspray - length(ro - ro0);
        if (ts > 0.0 && (ts < e.t || dbg == 4u)) {
          let p = ro + rd * ts;
          let n = spray_normal(px, sp.xyz, rd);
          tspray = 1e9;
          if (dbg == 4u) {
            col += w * vec3f(0.05, 0.25, 0.7) * (0.35 + 0.65 * max(dot(n, normalize(KEY_DIR)), 0.0));
            break;
          }
          let fr = fresnel(0.02, dot(-rd, n));
          if (qn < 3u) { qro[qn] = p + n * 0.001; qrd[qn] = reflect(rd, n); qw[qn] = w * fr; qwet[qn] = 0u; qn++; }
          w *= (1.0 - fr) * vec3f(0.93, 0.97, 0.97);
          let foam = textureLoad(T_foam, px, 0).x;
          let fa = clamp(foam * 1.5, 0.0, 0.9);
          col += w * fa * vec3f(0.85, 0.88, 0.9) * (0.5 + 0.5 * max(n.y, 0.0));
          w *= 1.0 - fa;
          ro = p + rd * (2.0 * R.par.x);
          rd = normalize(refract(rd, n, 1.0 / 1.33) * 0.6 + rd * 0.4);
          continue;
        }
      }
      // what the segment passes through
      if (water) {
        col += w * SCATTER_W * (1.0 - exp(-SIGMA_S * e.t));
        w *= exp(-sigma_w() * e.t);
      } else {
        w *= exp(-SIGMA_G * glass_len(ro, rd, e.t));
      }
      let p = ro + rd * e.t;
      if (e.kind == EV_OPAQUE) { col += w * shade(e.h, p, rd, water); break; }
      if (e.kind == EV_ENV) { col += w * env(rd); break; }
      if (e.kind == EV_GLASS) {
        let fr = fresnel(0.04, dot(-rd, e.n));
        if (qn < 3u) { qro[qn] = p + e.n * 0.0005; qrd[qn] = reflect(rd, e.n); qw[qn] = w * fr; qwet[qn] = 0u; qn++; }
        else { col += w * fr * env(reflect(rd, e.n)); }
        w *= 1.0 - fr;
        // dark silicone seams along the vertical corners (seen through the glass edge)
        let cx = min(abs(p.x + TG()), abs(p.x - W() - TG()));
        let cz = min(abs(p.z + TG()), abs(p.z - D() - TG()));
        let ce = select(cx, cz, abs(e.n.z) < 0.5);
        if (ce < TG() + 0.006 && p.y > -GR() && p.y < HT() - R.tank2.y) { w *= 0.2 + 0.8 * smoothstep(TG() + 0.003, TG() + 0.006, ce); }
        ro = p - e.n * 0.0005;
        continue;
      }
      if (!water && (e.kind == EV_SURFACE || e.kind == EV_PANE)) {
        var n = e.n;
        if (e.kind == EV_SURFACE) {
          // concave meniscus: the surface tilts up toward each pane within a few mm of the glass
          let dx = min(p.x, W() - p.x);
          let dz = min(p.z, D() - p.z);
          let men = exp(-min(dx, dz) / 0.0025);
          let away = select(vec3f(0.0, 0.0, select(-1.0, 1.0, p.z < D() * 0.5)), vec3f(select(-1.0, 1.0, p.x < W() * 0.5), 0.0, 0.0), dx < dz);
          n = normalize(n + men * 1.5 * away);
          // foam on the surface map
          let hs = hf_at(p.x, p.z);
          if (hs.foam > 0.01) {
            let v = voronoi(p.xz / 0.0035);
            let bubbles = smoothstep(0.05, 0.3, v.x) * (1.0 - smoothstep(0.3, 0.45, v.x));
            let a = clamp(hs.foam * 1.6, 0.0, 1.0) * mix(0.55, 1.0, bubbles) * 0.85;
            col += w * a * (vec3f(0.9, 0.92, 0.95) * (0.45 + 0.6 * max(n.y, 0.0)) + bar_light(p, n) * 0.25);
            w *= 1.0 - a;
          }
        } else {
          // the meniscus seen through a pane: a thin bright line just under the waterline
          let below = hf_h(p) - p.y;
          let mpp = length(p - ro0) * R.res.w * 2.0 / R.proj[1][1];   // metres per pixel here
          let men = smoothstep(max(0.0025, 1.2 * mpp), 0.0, below) * smoothstep(-0.0005, 0.0005, below) * 0.8;
          col += w * men * (env(reflect(rd, normalize(n + vec3f(0.0, 1.2, 0.0)))) * 1.1 + vec3f(0.08));
          w *= 1.0 - men;
        }
        let fr = fresnel(0.02, dot(-rd, n));
        if (e.kind == EV_SURFACE) { col += w * fr * bar_gloss(p, n, rd); }
        if (qn < 3u) { qro[qn] = p + n * 0.0005; qrd[qn] = reflect(rd, n); qw[qn] = w * fr; qwet[qn] = 0u; qn++; }
        else { col += w * fr * env(reflect(rd, n)); }
        w *= 1.0 - fr;
        ro = p - n * 0.0005;
        rd = refract(rd, n, 1.0 / 1.33);
        water = true;
        continue;
      }
      if (water && (e.kind == EV_SURFACE || e.kind == EV_PANE)) {
        // water -> air (through the glass for a pane): total internal reflection beyond the critical angle
        let n = e.n;
        let t = refract(rd, -n, 1.33);
        if (dot(t, t) < 1e-6) {
          ro = p - n * 0.0005;
          rd = reflect(rd, n);
          continue;
        }
        let fr = fresnel(select(0.02, 0.04, e.kind == EV_PANE), dot(t, n));
        if (qn < 3u && fr * max(max(w.x, w.y), w.z) > 0.05) {
          qro[qn] = p - n * 0.0005; qrd[qn] = reflect(rd, n); qw[qn] = w * fr; qwet[qn] = 1u; qn++;
        }
        w *= 1.0 - fr;
        if (e.kind == EV_PANE) {
          w *= exp(-SIGMA_G * TG() / max(abs(dot(t, n)), 0.2));
          ro = p + n * (TG() + 0.0005);
        } else {
          ro = p + n * 0.0005;
        }
        rd = t;
        water = false;
        continue;
      }
      if (e.kind == EV_TOP) { ro = p + rd * 0.0005; water = false; continue; }
      col += w * env(rd);
      break;
    }
  }
  col = aces(col * R.par.w);
  return vec4f(pow(col, vec3f(1.0 / 2.2)), 1.0);
}
