// pool3d per-frame kernels (NVRTC, compiled by pool3d/kernels.py). One thread per particle of one slice family;
// every engine buffer is reached through a table of per-slice pointers, so nothing is stacked or copied.
//   k_prepare: spray flag (< 2 neighbours within 1.5 spacings, from the engine's last neighbour list), compression,
//              XSPH velocity smoothing toward the neighbour mean (kept in pos_out as a temporary)
//   k_bodies:  apply XSPH, bodies as moving obstacles (SDF push-out, velocity, impulse back to the body), fluid
//              velocity in a shell around each body, coarse velocity grid and water-line column counts
//   k_couple:  lateral velocity diffusion between neighbouring slices; cross-hatch: where two walls cross they share
//              one water column, so each wall feels the other's head there: half the height difference acts as a
//              surface pressure over a tent around the crossing, whose gradient moves water along the wall toward
//              (or away from) the crossing; a wave in one family thus drives flow along the other. Vertical velocities
//              are blended on the crossing; output packing (positions, speed)

struct Fam {
  int S, n, maxn, in_idx, fixed_idx, gcols, grows, ncols, M, first, cross, ogrows, ogcols, oS, oncols, ipad;
  float s, origin, band, cell, colw, width, contact, shell, pmass, friction, xsph, alpha, beta, kappa, oorigin, oband,
      ocolw, oextent, reach, hbias;
  const unsigned long long *px, *pv, *ppv, *pnb, *pnbcnt, *ppres;
  const float* planes;
  float *pos_out, *comp_out, *speed_out;
  float *gsum, *gcnt, *ccnt;
  const float *ogsum, *ogcnt, *occnt;
  const int* ocol;
};

// water height of column c of one wall (bulk particle count x s^2 / colw), averaged over c-1..c+1
__device__ __forceinline__ float column_height(const float* counts, int c, int ncols, float area) {
  float sum = 0.f;
  int k = 0;
  for (int j = max(c - 1, 0); j <= min(c + 1, ncols - 1); j++, k++) sum += counts[j];
  return sum / k * area;
}

#define BODY 24

__device__ __forceinline__ int cell_of(const Fam& F, float a, float y) {
  int col = min(max((int)(a / F.cell), 0), F.gcols - 1);
  int row = min(max((int)(y / F.cell), 0), F.grows - 1);
  return col * F.grows + row;
}

extern "C" __global__ void k_prepare(const Fam* __restrict__ FP) {
  const Fam F = *FP;
  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= F.S * F.n) return;
  int s = gid / F.n, i = gid - s * F.n;
  const float2* x = (const float2*)F.px[s];
  const float2* v = (const float2*)F.pv[s];
  const int* nb = (const int*)F.pnb[s];
  int cnt = min(((const int*)F.pnbcnt[s])[i], F.maxn);
  float2 xi = x[i], vi = v[i];
  float r2 = (1.5f * F.s) * (1.5f * F.s);
  int close = 0;
  float2 vs = make_float2(0.f, 0.f);
  for (int k = 0; k < cnt; k++) {
    int j = nb[k * F.n + i];
    if (j < 0 || j >= F.n) continue;
    float2 xj = x[j];
    float dx = xj.x - xi.x, dy = xj.y - xi.y;
    close += dx * dx + dy * dy < r2;
    float2 vj = v[j];
    vs.x += vj.x; vs.y += vj.y;
  }
  bool spray = !F.first && close < 2;
  float pres = ((const float*)F.ppres[s])[i];
  F.comp_out[gid] = spray ? -1.f : fmaxf(pres, 0.f);
  float2 dv = make_float2(0.f, 0.f);
  if (cnt > 0) {
    dv.x = F.xsph * (vs.x / cnt - vi.x);
    dv.y = F.xsph * (vs.y / cnt - vi.y);
  }
  F.pos_out[2 * gid] = dv.x;
  F.pos_out[2 * gid + 1] = dv.y;
}

extern "C" __global__ void k_bodies(const Fam* __restrict__ FP, const float* __restrict__ table, float* stats) {
  const Fam F = *FP;
  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= F.S * F.n) return;
  int s = gid / F.n, i = gid - s * F.n;
  float2* x = (float2*)F.px[s];
  float2* v = (float2*)F.pv[s];
  float2* pv = (float2*)F.ppv[s];
  float2 xi = x[i], vi = v[i];
  float2 dv = make_float2(F.pos_out[2 * gid], F.pos_out[2 * gid + 1]);   // XSPH from k_prepare
  vi.x += dv.x; vi.y += dv.y;
  float plane = F.planes[s];
  float P[3];
  P[F.in_idx] = xi.x + F.origin;
  P[1] = xi.y;
  // nearest body (signed distance), evaluated at the depth in this slice's band nearest the body centre
  float best = 1e30f, bg[3] = {0.f, 1.f, 0.f}, bP[3] = {0.f, 0.f, 0.f};
  int bm = -1;
  for (int m = 0; m < F.M; m++) {
    const float* B = table + m * BODY;
    float fixed = fminf(fmaxf(B[F.fixed_idx], plane - 0.5f * F.band), plane + 0.5f * F.band);
    P[F.fixed_idx] = fixed;
    float D0 = P[0] - B[0], D1 = P[1] - B[1], D2 = P[2] - B[2];
    float bound = B[17] > 0.5f ? sqrtf(B[12] * B[12] + B[13] * B[13] + B[14] * B[14]) : B[15] + B[16];
    float reach = bound + F.shell * F.s;
    if (D0 * D0 + D1 * D1 + D2 * D2 > reach * reach) continue;
    const float* R = B + 3;
    float q0 = D0 * R[0] + D1 * R[3] + D2 * R[6];
    float q1 = D0 * R[1] + D1 * R[4] + D2 * R[7];
    float q2 = D0 * R[2] + D1 * R[5] + D2 * R[8];
    float d, g0, g1, g2;
    if (B[17] > 0.5f) {
      float w0 = fabsf(q0) - B[12], w1 = fabsf(q1) - B[13], w2 = fabsf(q2) - B[14];
      float o0 = fmaxf(w0, 0.f), o1 = fmaxf(w1, 0.f), o2 = fmaxf(w2, 0.f);
      float lo = sqrtf(o0 * o0 + o1 * o1 + o2 * o2);
      float wmax = fmaxf(w0, fmaxf(w1, w2));
      d = lo + fminf(wmax, 0.f);
      if (wmax > 0.f) {
        float inv = 1.f / fmaxf(lo, 1e-7f);
        g0 = copysignf(o0 * inv, q0); g1 = copysignf(o1 * inv, q1); g2 = copysignf(o2 * inv, q2);
      } else {
        g0 = g1 = g2 = 0.f;
        if (w0 >= w1 && w0 >= w2) g0 = copysignf(1.f, q0);
        else if (w1 >= w2) g1 = copysignf(1.f, q1);
        else g2 = copysignf(1.f, q2);
      }
    } else {
      float L = B[16];
      float c0 = q0 - fminf(fmaxf(q0, -L), L);
      float lc = sqrtf(c0 * c0 + q1 * q1 + q2 * q2);
      d = lc - B[15];
      float inv = 1.f / fmaxf(lc, 1e-7f);
      g0 = c0 * inv; g1 = q1 * inv; g2 = q2 * inv;
      if (lc < 1e-7f) { g0 = 0.f; g1 = 1.f; g2 = 0.f; }
    }
    if (d < best) {
      best = d; bm = m;
      bg[0] = R[0] * g0 + R[1] * g1 + R[2] * g2;
      bg[1] = R[3] * g0 + R[4] * g1 + R[5] * g2;
      bg[2] = R[6] * g0 + R[7] * g1 + R[8] * g2;
      bP[0] = P[0]; bP[1] = P[1]; bP[2] = P[2];
    }
  }
  if (bm >= 0) {
    const float* B = table + bm * BODY;
    float nx = bg[F.in_idx], ny = bg[1];
    float len = sqrtf(nx * nx + ny * ny);
    if (len > 1e-3f) { nx /= len; ny /= len; } else { nx = 0.f; ny = 1.f; }
    float r0 = bP[0] - B[0], r1 = bP[1] - B[1], r2 = bP[2] - B[2];
    float* st = stats + bm * 12;
    if (best < F.contact) {
      float push = fminf(fmaxf((F.contact - best) / fmaxf(len, 0.35f), 0.f), 0.12f);
      xi.x += push * nx; xi.y += push * ny;
      // body velocity at the point: V + W x r
      float vb[3] = {B[18] + B[22] * r2 - B[23] * r1, B[19] + B[23] * r0 - B[21] * r2, B[20] + B[21] * r1 - B[22] * r0};
      float rx = vi.x - vb[F.in_idx], ry = vi.y - vb[1];
      float vn = rx * nx + ry * ny;
      float tx = rx - vn * nx, ty = ry - vn * ny;
      float cx = -fminf(vn, 0.f) * nx - F.friction * tx, cy = -fminf(vn, 0.f) * ny - F.friction * ty;
      vi.x += cx; vi.y += cy;
      dv.x += cx; dv.y += cy;
      float J[3] = {0.f, 0.f, 0.f};
      J[F.in_idx] = -F.pmass * cx; J[1] = -F.pmass * cy;
      atomicAdd(st + 0, J[0]); atomicAdd(st + 1, J[1]); atomicAdd(st + 2, J[2]);
      atomicAdd(st + 3, r1 * J[2] - r2 * J[1]);
      atomicAdd(st + 4, r2 * J[0] - r0 * J[2]);
      atomicAdd(st + 5, r0 * J[1] - r1 * J[0]);
    }
    if (best < F.shell * F.s) {
      atomicAdd(st + 6 + F.in_idx, vi.x); atomicAdd(st + 7, vi.y);
      atomicAdd(st + 9 + F.in_idx, 1.f); atomicAdd(st + 10, 1.f);
    }
  }
  xi.x = fminf(fmaxf(xi.x, 0.5f * F.s), F.width - 0.5f * F.s);
  xi.y = fmaxf(xi.y, 0.5f * F.s);
  x[i] = xi;
  v[i] = vi;
  float2 p = pv[i];
  p.x += dv.x; p.y += dv.y;
  pv[i] = p;
  int G = F.gcols * F.grows;
  int c = s * G + cell_of(F, xi.x, xi.y);
  atomicAdd(F.gsum + 2 * c, vi.x);
  atomicAdd(F.gsum + 2 * c + 1, vi.y);
  atomicAdd(F.gcnt + c, 1.f);
  if (F.comp_out[gid] >= 0.f) {   // water-line counts, each particle split between its two nearest columns
    float u = fminf(fmaxf(xi.x / F.colw - 0.5f, 0.f), (float)(F.ncols - 1));
    int c0 = min((int)u, F.ncols - 2);
    float t = u - c0;
    atomicAdd(F.ccnt + s * F.ncols + c0, 1.f - t);
    atomicAdd(F.ccnt + s * F.ncols + c0 + 1, t);
  }
}

extern "C" __global__ void k_couple(const Fam* __restrict__ FP) {
  const Fam F = *FP;
  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= F.S * F.n) return;
  int s = gid / F.n, i = gid - s * F.n;
  float2* x = (float2*)F.px[s];
  float2* v = (float2*)F.pv[s];
  float2* pv = (float2*)F.ppv[s];
  float2 xi = x[i], vi = v[i];
  int G = F.gcols * F.grows;
  int cl = cell_of(F, xi.x, xi.y);
  int c = s * G + cl;
  float own = F.gcnt[c];
  float mx = F.gsum[2 * c] / fmaxf(own, 1.f), my = F.gsum[2 * c + 1] / fmaxf(own, 1.f);
  float dvx = 0.f, dvy = 0.f;
  if (F.alpha > 0.f && own > 0.f) {
    float tx = 0.f, ty = 0.f, w = 0.f;
    for (int t = s - 1; t <= s + 1; t += 2) {
      if (t < 0 || t >= F.S) continue;
      int o = t * G + cl;
      float k = F.gcnt[o];
      if (k > 0.f) { tx += F.gsum[2 * o] / k; ty += F.gsum[2 * o + 1] / k; w += 1.f; }
    }
    if (w > 0.f) { dvx += F.alpha * (tx / w - mx); dvy += F.alpha * (ty / w - my); }
  }
  if (F.cross && own > 0.f) {
    // the nearest crossing wall t of the other family, and a tent weight (1 on the crossing, 0 at `reach`)
    float aw = xi.x + F.origin;
    int t = min(max((int)floorf((aw + 0.5f * F.oextent) / F.oband), 0), F.oS - 1);
    float pt = -0.5f * F.oextent + (t + 0.5f) * F.oband;
    float w = fmaxf(0.f, 1.f - fabsf(aw - pt) / F.reach);
    if (w > 0.f) {
      int row = cl - (cl / F.grows) * F.grows;
      if (F.beta > 0.f && row < F.ogrows) {   // vertical velocity of the crossing wall at this plane and height
        int o = t * F.ogcols * F.ogrows + F.ocol[s] * F.ogrows + row;
        float k = F.ogcnt[o];
        if (k > 0.f) dvy += w * 0.5f * F.beta * (F.ogsum[2 * o + 1] / k - my);
      }
      if (F.kappa > 0.f) {   // head: kappa = xhead g dt; a higher crossing wall draws water toward the crossing
        int ca = min(max((int)((pt - F.origin) / F.colw), 0), F.ncols - 1);
        int cb = min(max((int)((F.planes[s] - F.oorigin) / F.ocolw), 0), F.oncols - 1);
        float ha = column_height(F.ccnt + s * F.ncols, ca, F.ncols, F.s * F.s / F.colw);
        float hb = column_height(F.occnt + t * F.oncols, cb, F.oncols, F.s * F.s / F.ocolw);
        float away = aw > pt ? 1.f : -1.f;
        dvx -= away * F.kappa * 0.5f * (hb - ha - F.hbias) / F.reach;   // hbias: the two families' mean heights
      }
    }
  }
  vi.x += dvx; vi.y += dvy;
  v[i] = vi;
  float2 p = pv[i];
  p.x += dvx; p.y += dvy;
  pv[i] = p;
  F.pos_out[2 * gid] = xi.x;
  F.pos_out[2 * gid + 1] = xi.y;
  F.speed_out[gid] = sqrtf(vi.x * vi.x + vi.y * vi.y);
}
