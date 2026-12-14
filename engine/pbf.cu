// Classical Position Based Fluids (Macklin & Mueller 2013) in CUDA: the viewer's real-time water solver.
//
// A port of webgpu/shaders/pbf.wgsl (the spec) to the engine's driver-API runtime (engine/runtime.py), extended for
// the viewer scenarios: per-particle materials (mass-weighted projection: lighter fluid floats; per-material viscosity
// rate), up to MAXOBS boxes and capsules with a pose per substep (moving paddle), and the original particle order kept
// in perm. Same spacing, Wendland C2 kernel (support 2.6 spacings), lattice rest density, wall fill and gravity as the
// learned scenes (sim/fluid.py). Host: engine/pbf.py (one CUDA graph per 60 Hz frame).
//
// Per substep (dt = 1 / (60 S)):
//   predict (v += g dt, x* = x + v dt projected out of walls and solids, cell counts) -> scan -> scatter (counting
//   sort of x, x*, perm, material into cell order) -> neighbours (ELL lists, radius h + skin, cells h + skin)
//   -> I x [lambda (one-sided density constraint, eps relaxation), delta (lambda_i + lambda_j + s_corr, wall fill
//      gradient, inverse-mass weights, projection)]   (Jacobi, ping-pong between two position buffers; optionally a
//      re-sort of the current iterate + list rebuild before some iterations: recount -> scan -> rescatter ->
//      unscratch -> neighbours)
//   -> velocity v = (x* - x) / dt -> XSPH -> material viscosity (implicit, Jacobi sweeps; viscous scenes only).
// After the last substep: spray flags (fewer than 2 neighbours within 1.5 spacings) for the frame read.
//
// Neighbour lists (webgpu/PBF_AUDIT.md section 1): the list holds every j within h + skin of i at the list positions,
// and every pair kernel tests r < h at the current positions, so the skin keeps pairs that moved inside h after the
// build. A particle with more than maxn list entries keeps its full count and scans its 3x3 list cells instead
// (for_neighbours): nothing is dropped and the pair set stays symmetric. nbstat counts the largest list and the
// overflowing particles of the frame.
//
// Constraint with masses m_i (sim/fluid.py MATERIALS; w = 1 / m): C_i = sum_j W_ij / rho0 + fill_i - 1 (a volume
// constraint: every particle stands for one lattice cell), lambda_i = -C_i / (sum_k w_k |grad_k C_i|^2 + eps),
// dx_i = omega w_i [sum_j (lambda_i + lambda_j + s_corr) grad W_ij / rho0 + lambda_i grad fill_i]. Pressure forces
// accelerate the light particles more: buoyancy.

#define NWALL 8
#define NMAT 4
#define MAXOBS 16

struct Params {
    int n, maxn, gnx, gny, nobs, use_mat, use_visc, pad0;
    float gcell, dt, inv_dt, grav;
    float h, inv_h, hsq, wC;
    float gradC, inv_rho0, eps, omega;
    float tank_w, wall_r, max_move, max_speed;
    float xsph, scorr_k, inv_shape_dq, spacing;
    float list_sq;           // (h + skin)^2: neighbour list radius
    float wf[NWALL];
    float mat_w[NMAT];       // inverse mass per material
    float mat_visc[NMAT];    // viscosity rate (1/s) per material
    float2 *x, *v, *vs, *tx, *p0, *p1, *pst;
    int *perm, *tperm, *mat, *tmat;
    int *cellof, *rank, *count, *gstart, *gbsum, *nbcnt, *nb;
    int *ncell;              // per slot: the cell of its list position (the overflow scan)
    int *nbstat;             // [0] largest list this frame, [1] particle builds over maxn this frame
    float *lambda, *comp, *spray, *fillv;
    float2* fgrad;
    float* obs;              // [substep][MAXOBS][8]: box (0, cx, cy, hx, hy, cos, sin, 0), capsule (1, ax, ay, bx - ax,
                             // by - ay, r, 1 / |b - a|^2, 0)
};

__constant__ Params P;

// ------------------------------------------------------------------------------------------- kernel + walls

__device__ __forceinline__ float shape(float q) {   // Wendland C2 without the constant: (1 - q)^4 (1 + 4q)
    const float t = fmaxf(1.f - q, 0.f), t2 = t * t;
    return t2 * t2 * (1.f + 4.f * q);
}

__device__ __forceinline__ float grad_scale(float r) {   // grad W(x_i - x_j) = gradC (1 - q)^3 d
    const float t = fmaxf(1.f - r * P.inv_h, 0.f);
    return P.gradC * t * t * t;
}

__device__ __forceinline__ float wall_fill(float d) {
    const float u = 1.f - fminf(fmaxf(d * P.inv_h, 0.f), 1.f);
    float r = 0.f, up = 1.f;
#pragma unroll
    for (int p = 0; p < NWALL; ++p) { up *= u; r += P.wf[p] * up; }
    return r;
}

__device__ __forceinline__ float wall_fill_grad(float d) {   // d wall_fill / d distance
    const float q = d * P.inv_h;
    if (q < 0.f || q > 1.f) return 0.f;
    const float u = 1.f - q;
    float r = 0.f, up = 1.f;
#pragma unroll
    for (int p = 0; p < NWALL; ++p) { r += (p + 1) * P.wf[p] * up; up *= u; }
    return -r * P.inv_h;
}

// signed distance of p to obstacle row r and its outward unit normal (sim/fluid.py obstacle_sdf_rows; on or inside a
// box face: that face's normal)
__device__ __forceinline__ float obstacle(const float* r, float2 p, float2& nrm) {
    if (r[0] == 0.f) {
        const float dx = p.x - r[1], dy = p.y - r[2], c = r[5], sn = r[6];
        const float lx = c * dx + sn * dy, ly = -sn * dx + c * dy;
        const float qx = fabsf(lx) - r[3], qy = fabsf(ly) - r[4];
        const float sx = lx >= 0.f ? 1.f : -1.f, sy = ly >= 0.f ? 1.f : -1.f;
        float d, gx, gy;
        if (qx > 0.f || qy > 0.f) {
            const float ox = fmaxf(qx, 0.f), oy = fmaxf(qy, 0.f);
            d = sqrtf(ox * ox + oy * oy);
            const float inv = 1.f / fmaxf(d, 1e-12f);
            gx = sx * ox * inv; gy = sy * oy * inv;
        } else if (qx > qy) {
            d = qx; gx = sx; gy = 0.f;
        } else {
            d = qy; gx = 0.f; gy = sy;
        }
        nrm = make_float2(c * gx - sn * gy, sn * gx + c * gy);
        return d;
    }
    const float px = p.x - r[1], py = p.y - r[2];
    const float t = fminf(fmaxf((px * r[3] + py * r[4]) * r[6], 0.f), 1.f);
    const float wx = px - r[3] * t, wy = py - r[4] * t;
    const float len = sqrtf(wx * wx + wy * wy);
    if (len < 1e-12f) {   // on the axis: push across the segment
        const float sl = rsqrtf(fmaxf(r[3] * r[3] + r[4] * r[4], 1e-30f));
        nrm = make_float2(-r[4] * sl, r[3] * sl);
    } else {
        nrm = make_float2(wx / len, wy / len);
    }
    return len - r[5];
}

__device__ __forceinline__ const float* obstacles(int sub) { return P.obs + sub * MAXOBS * 8; }

#define PROJECT_PASSES 4

__device__ __forceinline__ float2 clamp_box(float2 p) {   // tank box [r, tw - r] x [r, inf)
    return make_float2(fminf(fmaxf(p.x, P.wall_r), P.tank_w - P.wall_r), fmaxf(p.y, P.wall_r));
}

// exit point w clamped to the tank box, if that still clears the obstacle (an exit along a face next to a wall lands
// a hair outside the box; its clamped point is the real exit)
__device__ __forceinline__ bool clear_exit(const float* row, float2 w, float r, float2& out) {
    out = clamp_box(w);
    float2 nrm;
    return obstacle(row, out, nrm) >= 0.999f * r;
}

// p moved to distance >= r outside obstacle row `row`: along the normal, except that a point inside the obstacle
// whose nearest exit leaves the tank box (the wave-tank paddle sweeping over the floor corner) leaves through the
// nearest box face whose exit is clear after the box clamp, or for a capsule through the far side of its axis
__device__ float2 push_out(const float* row, float2 p, float r) {
    float2 nrm;
    const float d = obstacle(row, p, nrm);
    if (d >= r) return p;
    const float2 q = make_float2(p.x + (r - d) * nrm.x, p.y + (r - d) * nrm.y);
    float2 best;
    if (d > 0.f || clear_exit(row, q, r, best)) return q;
    best = q;
    if (row[0] == 0.f) {
        const float dx = p.x - row[1], dy = p.y - row[2], c = row[5], sn = row[6];
        const float l[2] = {c * dx + sn * dy, -sn * dx + c * dy}, hw[2] = {row[3], row[4]};
        float bd = 1e30f;
        for (int f = 0; f < 4; ++f) {
            const int ax = f >> 1;
            const float sg = (f & 1) ? -1.f : 1.f;
            const float dist = hw[ax] - sg * l[ax];
            float le[2] = {l[0], l[1]};
            le[ax] = sg * (hw[ax] + r);
            float2 w;
            if (dist < bd && clear_exit(row, make_float2(row[1] + c * le[0] - sn * le[1], row[2] + sn * le[0] + c * le[1]),
                                        r, w)) {
                bd = dist;
                best = w;
            }
        }
    } else {
        const float back = d + 2.f * row[5] + r;
        float2 w;
        if (clear_exit(row, make_float2(p.x - back * nrm.x, p.y - back * nrm.y), r, w)) best = w;
    }
    return best;
}

// hard boundary: tank box [r, tw - r] x [r, inf), every obstacle at distance >= r. Pushes out of all obstacles, then
// clamps to the box, and repeats while a push was needed (a particle pinched between an obstacle and a wall, or
// between two obstacles); the box always holds at the end.
__device__ float2 project(float2 p, int sub) {
    const float r = P.wall_r;
    const float* ob = obstacles(sub);
    p = clamp_box(p);
    for (int k = 0; k < PROJECT_PASSES; ++k) {
        bool pushed = false;
        for (int o = 0; o < P.nobs; ++o) {
            const float2 q = push_out(ob + 8 * o, p, r);
            if (q.x != p.x || q.y != p.y) { p = q; pushed = true; }
        }
        if (!pushed) break;
        p = clamp_box(p);
    }
    return p;
}

// wall + obstacle fill (inclusion-exclusion, sim/fluid.py walls_fill) and its gradient
__device__ __forceinline__ float fill(float2 p, int sub, float2& g) {
    const float tw = P.tank_w;
    const float S = wall_fill(p.x) + wall_fill(tw - p.x);
    const float Fl = wall_fill(p.y);
    float f = S + Fl - S * Fl;
    g = make_float2((wall_fill_grad(p.x) - wall_fill_grad(tw - p.x)) * (1.f - Fl), wall_fill_grad(p.y) * (1.f - S));
    const float* ob = obstacles(sub);
    for (int o = 0; o < P.nobs; ++o) {
        float2 nrm;
        const float d = obstacle(ob + 8 * o, p, nrm);
        const float G = wall_fill(d);
        if (G > 0.f) {
            const float gd = (1.f - f) * wall_fill_grad(d);
            g.x = g.x * (1.f - G) + gd * nrm.x;
            g.y = g.y * (1.f - G) + gd * nrm.y;
            f = f + G - f * G;
        }
    }
    return f;
}

__device__ __forceinline__ int cell_of(float2 p) {
    const int nxi = P.gnx - 2, nyi = P.gny - 2;
    int cx = (int)(p.x / P.gcell), cy = (int)(p.y / P.gcell);
    cx = min(max(cx, 0), nxi - 1) + 1;
    cy = min(max(cy, 0), nyi - 1) + 1;
    return cy * P.gnx + cx;
}

__device__ __forceinline__ int cell_begin(int c) { return P.gstart[c] + P.gbsum[c >> 12]; }

__device__ __forceinline__ float inv_mass(const int* mat, int i) { return P.use_mat ? P.mat_w[mat[i]] : 1.f; }

// f(j) for every list neighbour j of slot i; a particle over maxn scans the 3x3 cells of its list position instead
// (the 3 cells of a stencil row are one contiguous slot range). Callers test r < h.
template <class F>
__device__ __forceinline__ void for_neighbours(int i, F f) {
    const int n = P.n, cnt = P.nbcnt[i];
    if (cnt <= P.maxn) {
        for (int k = 0; k < cnt; ++k) f(P.nb[k * n + i]);
        return;
    }
    const int c = P.ncell[i];
    for (int oy = -1; oy <= 1; ++oy) {
        const int cc = c + oy * P.gnx;
        const int b = cell_begin(cc - 1), e = cell_begin(cc + 1) + P.count[cc + 1];
        for (int j = b; j < e; ++j)
            if (j != i) f(j);
    }
}

// ------------------------------------------------------------------------------------------- substep: predict + sort

// v += g dt (speed capped), x* = x + v dt projected (staged in pst); cell counts of x*
extern "C" __global__ void k_predict(int sub) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P.n) return;
    float2 v = P.v[i];
    v.y -= P.grav * P.dt;
    const float sp = sqrtf(v.x * v.x + v.y * v.y);
    if (sp > P.max_speed) { v.x *= P.max_speed / sp; v.y *= P.max_speed / sp; }
    const float2 x = P.x[i];
    const float2 p = project(make_float2(x.x + P.dt * v.x, x.y + P.dt * v.y), sub);
    P.pst[i] = p;
    const int c = cell_of(p);
    P.cellof[i] = c;
    P.rank[i] = atomicAdd(P.count + c, 1);
}

// exclusive scan, 4096 cells per block (1024 threads x 4) (kernels.cu k_scan_blocks)
extern "C" __global__ void k_scan_blocks(const int* count, int* start, int* bsum, int cells) {
    __shared__ int warp_sums[32];
    const int base = blockIdx.x * 4096 + threadIdx.x * 4;
    int v[4], s = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) { v[q] = base + q < cells ? count[base + q] : 0; s += v[q]; }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int incl = s;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffff, incl, o); if (lane >= o) incl += y; }
    if (lane == 31) warp_sums[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        int w = warp_sums[lane], wi = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffff, wi, o); if (lane >= o) wi += y; }
        warp_sums[lane] = wi - w;
        if (lane == 31) bsum[blockIdx.x] = wi;
    }
    __syncthreads();
    int run = incl - s + warp_sums[warp];
#pragma unroll
    for (int q = 0; q < 4; ++q) { if (base + q < cells) start[base + q] = run; run += v[q]; }
}

extern "C" __global__ void k_scan_top(int* bsum, int nblocks) {   // one block of 1024; nblocks <= 4096
    __shared__ int warp_sums[32];
    const int base = threadIdx.x * 4;
    int v[4], s = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) { v[q] = base + q < nblocks ? bsum[base + q] : 0; s += v[q]; }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int incl = s;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffff, incl, o); if (lane >= o) incl += y; }
    if (lane == 31) warp_sums[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        int w = warp_sums[lane], wi = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffff, wi, o); if (lane >= o) wi += y; }
        warp_sums[lane] = wi - w;
    }
    __syncthreads();
    int run = incl - s + warp_sums[warp];
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 4; ++q) { if (base + q < nblocks) bsum[base + q] = run; run += v[q]; }
}

// particle i -> its cell-order slot: x -> tx, x* -> p0, perm, material
extern "C" __global__ void k_scatter() {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P.n) return;
    const int s = cell_begin(P.cellof[i]) + P.rank[i];
    P.tx[s] = P.x[i];
    P.p0[s] = P.pst[i];
    P.tperm[s] = P.perm[i];
    if (P.use_mat) P.tmat[s] = P.mat[i];
}

// neighbours of pos (the sorted x*, or the current iterate after a re-sort) within h + skin; a list over maxn keeps
// its full count (for_neighbours scans its cells)
extern "C" __global__ void k_neighbours(const float2* __restrict__ pos) {
    const int n = P.n, i = blockIdx.x * blockDim.x + threadIdx.x;
    int cnt = 0;
    if (i < n) {
        const float2 xi = pos[i];
        const int c = cell_of(xi);
        for (int oy = -1; oy <= 1; ++oy) {
            const int cc = c + oy * P.gnx;
            const int b = cell_begin(cc - 1), e = cell_begin(cc + 1) + P.count[cc + 1];
            for (int j = b; j < e; ++j) {
                if (j == i) continue;
                const float2 xj = pos[j];
                const float dx = xi.x - xj.x, dy = xi.y - xj.y;
                if (dx * dx + dy * dy < P.list_sq) {
                    if (cnt < P.maxn) P.nb[cnt * n + i] = j;
                    ++cnt;
                }
            }
        }
        P.nbcnt[i] = cnt;
        P.ncell[i] = c;
    }
    const unsigned all = __activemask();   // one atomic per warp
    const int most = __reduce_max_sync(all, cnt);
    const int over = __reduce_add_sync(all, cnt > P.maxn ? 1 : 0);
    if ((threadIdx.x & 31) == __ffs(all) - 1) {
        atomicMax(P.nbstat, most);
        if (over) atomicAdd(P.nbstat + 1, over);
    }
}

// re-sort of the current iterate (a list rebuild between iterations): cell counts (count zeroed before)
extern "C" __global__ void k_recount(const float2* __restrict__ cur) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P.n) return;
    const int c = cell_of(cur[i]);
    P.cellof[i] = c;
    P.rank[i] = atomicAdd(P.count + c, 1);
}

// slot i -> its new slot, into scratch buffers that are free during the iterations: tx -> x, cur -> pst, perm, material
extern "C" __global__ void k_rescatter(const float2* __restrict__ cur) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P.n) return;
    const int s = cell_begin(P.cellof[i]) + P.rank[i];
    P.x[s] = P.tx[i];
    P.pst[s] = cur[i];
    P.perm[s] = P.tperm[i];
    if (P.use_mat) P.mat[s] = P.tmat[i];
}

extern "C" __global__ void k_unscratch(float2* __restrict__ cur) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P.n) return;
    P.tx[i] = P.x[i];
    cur[i] = P.pst[i];
    P.tperm[i] = P.perm[i];
    if (P.use_mat) P.tmat[i] = P.mat[i];
}

// ------------------------------------------------------------------------------------------- density constraint

// lambda_i = -C_i / (sum_k w_k |grad_k C_i|^2 + eps), C_i = max(rho_i / rho0 + fill_i - 1, 0); also the fill gradient
// (k_delta) and max(C, 0) (the viewer's compression)
extern "C" __global__ void k_lambda(const float2* __restrict__ cur, int sub) {
    const int n = P.n, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float2 xi = cur[i];
    const int* mat = P.tmat;
    float sum = 1.f, ox = 0.f, oy = 0.f, sq = 0.f;
    for_neighbours(i, [&](int j) {
        const float2 xj = cur[j];
        const float dx = xi.x - xj.x, dy = xi.y - xj.y;
        const float d2 = dx * dx + dy * dy;
        if (d2 < P.hsq) {
            const float r = sqrtf(d2 + 1e-30f);
            sum += shape(r * P.inv_h);
            const float g = grad_scale(r) * P.inv_rho0;
            const float gx = g * dx, gy = g * dy;
            ox += gx; oy += gy;
            sq += inv_mass(mat, j) * (gx * gx + gy * gy);
        }
    });
    float2 fg;
    const float fl = fill(xi, sub, fg);
    const float C = P.wC * sum * P.inv_rho0 + fl - 1.f;
    ox += fg.x; oy += fg.y;
    float lam = 0.f;
    if (C > 0.f) lam = -C / (inv_mass(mat, i) * (ox * ox + oy * oy) + sq + P.eps);
    P.lambda[i] = lam;
    P.fgrad[i] = fg;
    P.fillv[i] = fl;
    P.comp[i] = fmaxf(C, 0.f);
}

// x*_i += omega w_i [sum_j (lambda_i + lambda_j + s_corr) grad W_ij / rho0 + lambda_i grad fill_i], capped, projected
extern "C" __global__ void k_delta(const float2* __restrict__ cur, float2* __restrict__ out, int sub) {
    const int n = P.n, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float2 xi = cur[i];
    const float li = P.lambda[i];
    float dx_ = 0.f, dy_ = 0.f;
    for_neighbours(i, [&](int j) {
        const float2 xj = cur[j];
        const float dx = xi.x - xj.x, dy = xi.y - xj.y;
        const float d2 = dx * dx + dy * dy;
        if (d2 < P.hsq) {
            const float r = sqrtf(d2 + 1e-30f);
            const float ratio = shape(r * P.inv_h) * P.inv_shape_dq;
            const float r2 = ratio * ratio;
            const float s = (li + P.lambda[j] - P.scorr_k * r2 * r2) * grad_scale(r);
            dx_ += s * dx; dy_ += s * dy;
        }
    });
    const float2 fg = P.fgrad[i];
    const float wi = P.omega * inv_mass(P.tmat, i);
    dx_ = wi * (dx_ * P.inv_rho0 + li * fg.x);
    dy_ = wi * (dy_ * P.inv_rho0 + li * fg.y);
    const float len = sqrtf(dx_ * dx_ + dy_ * dy_);
    if (len > P.max_move) { dx_ *= P.max_move / len; dy_ *= P.max_move / len; }
    out[i] = project(make_float2(xi.x + dx_, xi.y + dy_), sub);
}

// v = (x* - x) / dt, x = x*; the sorted perm and materials become current
extern "C" __global__ void k_velocity(const float2* __restrict__ cur) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P.n) return;
    const float2 p = cur[i], x = P.tx[i];
    P.v[i] = make_float2((p.x - x.x) * P.inv_dt, (p.y - x.y) * P.inv_dt);
    P.x[i] = p;
    P.perm[i] = P.tperm[i];
    if (P.use_mat) P.mat[i] = P.tmat[i];
}

// ------------------------------------------------------------------------------------------- viscosity

// XSPH: vs_i = v_i + c sum_j (v_j - v_i) W_ij / rho0 (the base velocity of the viscosity solve)
extern "C" __global__ void k_xsph() {
    const int n = P.n, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float2 xi = P.x[i], vi = P.v[i];
    float ax = 0.f, ay = 0.f;
    for_neighbours(i, [&](int j) {
        const float2 xj = P.x[j];
        const float dx = xi.x - xj.x, dy = xi.y - xj.y;
        const float d2 = dx * dx + dy * dy;
        if (d2 < P.hsq) {
            const float r = sqrtf(d2 + 1e-30f);
            const float s = shape(r * P.inv_h);
            const float2 vj = P.v[j];
            ax += s * (vj.x - vi.x); ay += s * (vj.y - vi.y);
        }
    });
    const float c = P.xsph * P.wC * P.inv_rho0;
    P.vs[i] = make_float2(vi.x + c * ax, vi.y + c * ay);
}

// Material viscosity, implicit (backward Euler, so any rate is stable), one Jacobi sweep:
//   dst_i = (vs_i + dt w_i sum_j nu_ij s_ij src_j) / (1 + dt w_i (sum_j nu_ij s_ij + nu_i f_i rho0 / wC))
// (sim/fluid.py's viscosity dv_i = dt w_i sum_j nu_ij s_ij (v_j - v_i), nu_ij the mean of the two pair rates, s the
// kernel shape). Walls and solids take part as resting neighbours (no-slip): the kernel share beyond them (wall fill
// f_i, a fraction of an interior particle's shape sum rho0 / wC) pulls toward zero velocity. sim/fluid.py has no wall
// term, but without it a viscous fluid slides freely along the floor; inviscid water (nu = 0) is unaffected.
extern "C" __global__ void k_viscous(const float2* __restrict__ src, float2* __restrict__ dst) {
    const int n = P.n, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float2 xi = P.x[i];
    const float nui = P.use_mat ? P.mat_visc[P.mat[i]] : P.mat_visc[0];
    float A = nui * P.fillv[i] / (P.wC * P.inv_rho0), bx = 0.f, by = 0.f;
    for_neighbours(i, [&](int j) {
        const float2 xj = P.x[j];
        const float dx = xi.x - xj.x, dy = xi.y - xj.y;
        const float d2 = dx * dx + dy * dy;
        if (d2 < P.hsq) {
            const float r = sqrtf(d2 + 1e-30f);
            const float nu = 0.5f * (nui + (P.use_mat ? P.mat_visc[P.mat[j]] : P.mat_visc[0])) * shape(r * P.inv_h);
            const float2 vj = src[j];
            A += nu; bx += nu * vj.x; by += nu * vj.y;
        }
    });
    const float f = P.dt * (P.use_mat ? P.mat_w[P.mat[i]] : 1.f);
    const float2 base = P.vs[i];
    const float inv = 1.f / (1.f + f * A);
    dst[i] = make_float2((base.x + f * bx) * inv, (base.y + f * by) * inv);
}

extern "C" __global__ void k_commit_v() {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < P.n) P.v[i] = P.vs[i];
}

// ------------------------------------------------------------------------------------------- frame read

// spray: fewer than 2 neighbours within 1.5 spacings (bench.isolated_fraction), from the last neighbour list
extern "C" __global__ void k_spray() {
    const int n = P.n, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float2 xi = P.x[i];
    const float r2 = 2.25f * P.spacing * P.spacing;
    int close = 0;
    for_neighbours(i, [&](int j) {
        const float2 xj = P.x[j];
        const float dx = xi.x - xj.x, dy = xi.y - xj.y;
        if (dx * dx + dy * dy < r2) ++close;
    });
    P.spray[i] = close < 2 ? 1.f : 0.f;
}
