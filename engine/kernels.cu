// NeFO-fluid inference engine: one learned implicit-Euler time step on the GPU.
//
// Compiled with NVRTC to PTX (engine/runtime.py) and launched through the CUDA driver API.
// All buffers and scene constants live in one __constant__ block (P), so kernels take no arguments and
// a whole time step can be captured in a CUDA graph. Particle slots are re-sorted by grid cell once per
// time step; neighbours (r < h) are rebuilt exactly every learned iteration with a counting sort.
//
// GNN tiles: 16 rows owned by 1 or 4 warps (see "GNN tile machinery"); activations live in mma.sync
// m16n8k16 accumulator layout (fp32) and are re-packed into fp16 A fragments for the next layer, so the
// 384-wide MLP hidden layer never leaves registers. Weights are pre-packed on the host in fragment
// order (one 8-byte load per lane per 16x8 tile).

#include <cuda_fp16.h>

typedef unsigned int u32;

#ifndef WIDTH
#define WIDTH 96       // network width (compile-time; multiple of 16, <= 128)
#endif
#define HIDDEN (4 * WIDTH)
#define NT (WIDTH / 8)        // n-tiles of a WIDTH-wide layer
#define KS (WIDTH / 16)       // k-steps of a WIDTH-wide layer
#define HKS (HIDDEN / 16)     // k-steps of the MLP hidden layer
#define HNT (HIDDEN / 8)      // n-tiles of the MLP hidden layer
#define CW ((WIDTH + 31) / 32)   // 32-column chunks of a row (coarse_pre)
#define TSTRIDE (WIDTH + 8)   // smem row stride (halves) of a gathered 16 x WIDTH tile
#define NWALL 8
#define MAXL 4         // coarse levels
#define MAXR 2         // MeanGraphBlocks per coarse level (coarse_rounds)
#define MAXB (2 + MAXL * MAXR)
#define NMAT 4         // materials (sim/fluid.py MATERIALS)
#define JACOBI_ALPHA 0.1f   // sim/sweep.py JACOBI_ALPHA (k_jacobi relaxation)
#ifndef EKS
#define EKS 1          // k-steps (16 inputs each) of the encoder's first layer: 1 = the 6 base features only;
#endif                 // 2 / 4 with --force-features basic / full (6 + 21 + 2 * levels, 6 + 41 + 2 * levels inputs)
#define FK (16 * EKS)  // row stride of the force-feature input buffer (columns 0..5 unused: base features)
#define NCF 13         // pooled cell force inputs (optimizer.CELL_FORCE_FEATURES): u_t (5 x 2), u_total (2), C+
#define CFS 16         // cforce row stride: the NCF sums, the particle count at NCF
#define STEP_UNIT 1e-3f          // sim/optimizer.py STEP_UNIT
#define COMPRESSION_UNIT 0.01f   // sim/optimizer.py COMPRESSION_UNIT

struct BlockW {        // one MeanGraphBlock
    const float *n1g, *n1b, *n2g, *n2b, *pb, *b1, *b2;
    const uint2 *Wp, *W1, *W2;
};

// Coarse levels (sim/optimizer.py CoarseLevel, applied in order): level L pools h2 + delta_0 + ... + delta_{L-1}
// into cells of factor_L spacings. The cell grids are nested (factor_L = cratio[L] * factor_{L-1}, cells exact
// multiples in fp32, rows clamped at one common height), so level L >= 1 pools its child cells of level L - 1
// (member mean = sum of size-weighted child means + deltas) instead of all particles, and the per-particle sum of
// all levels' deltas is one row of a level-0 table (dtot).
struct Params {
    // sizes
    int n, maxn, gnx, gny, nlev, rounds;
    int cnx[MAXL], cny[MAXL], cmax[MAXL], coff[MAXL], cratio[MAXL];
    float gcell, ccell[MAXL];
    // physics
    float dt, inv_dt, inv_dt2, h, inv_h, hsq, wC, gradC, inv_rho0, k, kw, visc, tank_w, wall_r, limit, max_log,
        grav_dt2, inv_n;
    float wf[NWALL];
    int use_visc;
    // optional scenario terms (sim/fluid.py; all off for plain scenes): obstacles (8 floats each, FluidEngine.set_obstacles),
    // per-particle materials (mass weights inertia and gravity; viscosity rate / dt per material), cross-material repulsion
    int nobs, use_mat;
    float mat_mass[NMAT], mat_visc[NMAT], imm;
    // particle state (slots)
    float2 *x, *v, *pv, *cand, *xt, *lg, *lu, *g, *dir;
    float2 *tx, *tv, *tpv, *tlg, *tlu;   // reorder scratch
    int *perm, *tperm;
    float *pres;                          // max(C_i, 0)
    float* obs;                           // nobs x 8: box (0, cx, cy, hx, hy, cos, sin, 0) | capsule (1, ax, ay, bx-ax, by-ay, r, 1/|b-a|^2, 0)
    int *mat, *tmat;                      // material id per slot (use_mat), reorder scratch
    // fine grid / neighbours
    int *gcount, *gstart, *gbsum, *gcellof, *grank, *gsorted;
    float2* gpos;                         // positions in cell-sorted order
    int *nbcnt, *nb; float *nbw;
    int *vnbcnt, *vnb; float *vnbw;      // viscosity neighbours (at step start)
    // coarse levels. Items of level L: particles (L = 0) or cells of level L - 1 (L >= 1); cof[L] / crank[L]: an
    // item's cell at level L and its rank among the cell's items.
    int *cmap[MAXL], *ckey[MAXL], *ccount[MAXL], *cprev[MAXL], *cof[MAXL], *crank[MAXL];
    int *csize, *cstart, *cbsum, *cmem;   // concatenated over levels: level L cells at offset coff[L]
    float *cnum[MAXL];                    // particles per cell
    float *cmean[MAXL], *cx[MAXL], *cdelta[MAXL], *dtot;   // pooled input, round residual (rounds > 1), back
                                                            // projection; dtot: sum of all levels' deltas per level-0 cell
    __half *cy[MAXL];                     // LN1 input of each round's block, [rounds][cmax][WIDTH]
    // activations
    __half *y0, *h2, *y4;
    // scalars: [0] peak bits, [1] sumsq, [2..3] log_scale, [4..5] scale, [6] max neighbour count, [8..8+WIDTH) pooled
    float *red;
    // weights
    const float *e1b, *e2b, *onw, *onb, *d1b, *d2w, *d2b, *s1w, *s1b, *s2w, *s2b, *backb[MAXL];
    const uint2 *e1W, *e1Wlo, *e2W, *d1W, *backW[MAXL];
    BlockW blk[MAXB];  // 0 fine, 1 + L * rounds + r: level L round r, 1 + nlev * rounds: post
    // round-5 options (sim/optimizer.py LearnedOptimizer; all off for older checkpoints). force: --force-features
    // 0 off / 1 basic / 2 full (nfeat node inputs); gate: k_force computes |D^-1 g|^2 (gq2) for the residual gate
    // (gate_c > 0; gate_nb: neighbourhood mean), applied in k_apply
    int force, nfeat, gate, gate_nb;
    float gate_c, gate_eps, spacing, occupancy, lg_groups[3];   // log10 of G = g dt^2 / s, R = k dt^2 / s^2, R_w = k_w dt^2
    float *feat, *cforce[MAXL], *gq2;     // node inputs [n][FK] (columns 6..); per-cell sums [cmax][CFS]; |q|^2
    const float *fiW[MAXL], *fib[MAXL];   // levels.L.force_in (WIDTH x NCF, fp32)
};

__constant__ Params P;

// ----------------------------------------------------------------------------------------- helpers

__device__ __forceinline__ void mma16816(float c[4], const u32 a[4], uint2 b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ u32 pack2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<u32*>(&h);
}

__device__ __forceinline__ uint2 ldw(const uint2* w, int tile, int lane) { return __ldg(w + tile * 32 + lane); }

// ----------------------------------------------------------------------------------------- physics

__device__ __forceinline__ int cell_of(float2 p) {
    const int nxi = P.gnx - 2, nyi = P.gny - 2;
    int cx = (int)(p.x / P.gcell), cy = (int)(p.y / P.gcell);
    cx = min(max(cx, 0), nxi - 1) + 1;
    cy = min(max(cy, 0), nyi - 1) + 1;
    return cy * P.gnx + cx;
}

// torch.div(a, b, rounding_mode="floor") for float32 (c10 div_floor_floating)
__device__ __forceinline__ float torch_floor_div(float a, float b) {
    const float mod = fmodf(a, b);
    float div = (a - mod) / b;
    if (mod != 0.f && ((b < 0.f) != (mod < 0.f))) div -= 1.f;
    float fl;
    if (div != 0.f) {
        fl = floorf(div);
        if (div - fl > 0.5f) fl += 1.f;
    } else {
        fl = copysignf(0.f, a / b);
    }
    return fl;
}

__device__ __forceinline__ int coarse_key(int L, float2 p) {
    const float c = P.ccell[L];
    int cx = (int)torch_floor_div(p.x, c), cy = (int)torch_floor_div(p.y, c);
    cx = min(max(cx, 0), P.cnx[L] - 3) + 1;
    cy = min(max(cy, 0), P.cny[L] - 3) + 1;
    return cy * P.cnx[L] + cx;
}

// key of the level-L cell containing level-(L-1) cell `key` (nested grids: floor(floor(x / c) / r) = floor(x / rc))
__device__ __forceinline__ int parent_key(int L, int key) {
    const int nx = P.cnx[L - 1], r = P.cratio[L];
    const int cy = key / nx, cx = key - cy * nx;
    return ((cy - 1) / r + 1) * P.cnx[L] + (cx - 1) / r + 1;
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

// signed distance to the nearest obstacle and its gradient (sim/fluid.py obstacle_sdf_rows, union = min)
__device__ float obstacle_distance(float2 p, float2& grad) {
    float best = 1e30f;
    grad = make_float2(0.f, 0.f);
    for (int o = 0; o < P.nobs; ++o) {
        const float* r = P.obs + 8 * o;
        float d, gx, gy;
        if (r[0] == 0.f) {
            const float dx = p.x - r[1], dy = p.y - r[2], c = r[5], sn = r[6];
            const float lx = c * dx + sn * dy, ly = -sn * dx + c * dy;
            const float qx = fabsf(lx) - r[3], qy = fabsf(ly) - r[4];
            const float ox = fmaxf(qx, 0.f), oy = fmaxf(qy, 0.f);
            const float out = sqrtf(ox * ox + oy * oy + 1e-30f);
            const float m = fmaxf(qx, qy);
            d = m > 0.f ? out : m;   // sim/fluid.py obstacle_sdf_rows
            const float sx = lx > 0.f ? 1.f : (lx < 0.f ? -1.f : 0.f), sy = ly > 0.f ? 1.f : (ly < 0.f ? -1.f : 0.f);
            float lgx = ox / out, lgy = oy / out;
            if (m <= 0.f) { if (qx >= qy) lgx = 1.f; else lgy = 1.f; }   // on a face (d = 0, projected): its normal
            lgx *= sx; lgy *= sy;
            gx = c * lgx - sn * lgy;
            gy = sn * lgx + c * lgy;
        } else {
            const float px = p.x - r[1], py = p.y - r[2];
            const float h = fminf(fmaxf((px * r[3] + py * r[4]) * r[6], 0.f), 1.f);
            const float wx = px - r[3] * h, wy = py - r[4] * h;
            const float len = sqrtf(wx * wx + wy * wy + 1e-30f);
            d = len - r[5];
            gx = wx / len; gy = wy / len;
        }
        if (d < best) { best = d; grad = make_float2(gx, gy); }
    }
    return best;
}

// the box clamp's role for obstacles (sim/fluid.py packed_clamp_box): a point inside a solid moves onto its surface
__device__ __forceinline__ void project_out(float& x, float& y) {
    float2 g;
    const float d = obstacle_distance(make_float2(x, y), g);
    if (d < 0.f) {
        x = fminf(fmaxf(x - d * g.x, 0.f), P.tank_w);
        y = fmaxf(y - d * g.y, 0.f);
    }
}

extern "C" __global__ void k_cell_count(int use_x) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P.n) return;
    const int c = cell_of(use_x ? P.x[i] : P.cand[i]);
    P.gcellof[i] = c;
    P.grank[i] = atomicAdd(P.gcount + c, 1);
}

// exclusive scan, 4096 cells per block (1024 threads x 4)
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

__device__ __forceinline__ int cell_begin(int c) { return P.gstart[c] + P.gbsum[c >> 12]; }

extern "C" __global__ void k_scatter(int use_x) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P.n) return;
    const int c = P.gcellof[i];
    const int s = cell_begin(c) + P.grank[i];
    P.gsorted[s] = i;
    P.gpos[s] = use_x ? P.x[i] : P.cand[i];
}

// Per-step reorder: new slot s takes old slot gsorted[s] (cell order of the start positions)
extern "C" __global__ void k_reorder_gather() {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= P.n) return;
    const int o = P.gsorted[s];
    P.tx[s] = P.x[o]; P.tv[s] = P.v[o]; P.tpv[s] = P.pv[o]; P.tlg[s] = P.lg[o]; P.tlu[s] = P.lu[o];
    P.tperm[s] = P.perm[o];
    if (P.use_mat) P.tmat[s] = P.mat[o];
}

// prepare_step: copy the reordered state back, inertial target, adaptive initial guess, box clamp
extern "C" __global__ void k_prepare(int from_tmp) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P.n) return;
    float2 x, v, pv;
    if (from_tmp) {
        x = P.tx[i]; v = P.tv[i]; pv = P.tpv[i];
        P.x[i] = x; P.v[i] = v; P.pv[i] = pv; P.lg[i] = P.tlg[i]; P.lu[i] = P.tlu[i]; P.perm[i] = P.tperm[i];
        if (P.use_mat) P.mat[i] = P.tmat[i];
    } else {
        x = P.x[i]; v = P.v[i]; pv = P.pv[i];
    }
    const float dt = P.dt;
    P.xt[i] = make_float2(x.x + dt * v.x, x.y + dt * v.y - P.grav_dt2);
    const float dy = fminf(fmaxf((pv.y - v.y) * dt, 0.f), P.grav_dt2);
    float gx = x.x + dt * v.x, gy = x.y + dt * v.y - dy;
    gx = fminf(fmaxf(gx, 0.f), P.tank_w);
    gy = fmaxf(gy, 0.f);
    if (P.nobs) project_out(gx, gy);
    P.cand[i] = make_float2(gx, gy);
}

// Neighbours within h (ELL list + Wendland shape weights), density / compression, coarse-cell claims.
// viscosity mode (vis=1): neighbours of the step-start positions, weights only. Jacobi mode (vis=2): as vis=0 but no
// coarse-cell claims (no GNN follows).
extern "C" __global__ void k_neighbours(int mode) {
    const int vis = mode == 1;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P.n) return;
    const float2* pos = vis ? P.x : P.cand;
    const float2 xi = pos[i];
    const int c = P.gcellof[i];
    int* nbo = (vis ? P.vnb : P.nb) + i;          // column-major ELL: entry k at k * n + i
    float* nwo = (vis ? P.vnbw : P.nbw) + i;
    int cnt = 0;
    float sum = 0.f;
    // the 3 cells of a stencil row are consecutive in the row-major cell order: one contiguous range per row
    for (int oy = -1; oy <= 1; ++oy) {
        const int cc = c + oy * P.gnx;
        const int b = cell_begin(cc - 1), e = cell_begin(cc + 1) + P.gcount[cc + 1];
        for (int s = b; s < e; ++s) {
                const float2 xj = P.gpos[s];
                const float dx = xi.x - xj.x, dy = xi.y - xj.y;
                const float r2 = dx * dx + dy * dy;
                const int j = r2 < P.hsq ? P.gsorted[s] : i;
                if (j != i) {
                    const float q = sqrtf(r2 + 1e-30f) * P.inv_h;
                    const float tq = fmaxf(1.f - q, 0.f);
                    const float t2 = tq * tq;
                    const float shape = t2 * t2 * (1.f + 4.f * q);
                    if (cnt < P.maxn) { nbo[cnt * P.n] = j; nwo[cnt * P.n] = shape; }
                    sum += shape;
                    ++cnt;
                }
            }
        }
    {
        const unsigned am = __activemask();
        const int mc = __reduce_max_sync(am, cnt);
        if ((threadIdx.x & 31) == __ffs(am) - 1) atomicMax(reinterpret_cast<int*>(P.red) + 6, mc);
    }
    cnt = min(cnt, P.maxn);
    if (vis) { P.vnbcnt[i] = cnt; return; }
    P.nbcnt[i] = cnt;
    const float rho = P.wC * (1.f + sum);
    const float S = wall_fill(xi.x) + wall_fill(P.tank_w - xi.x);
    const float F = wall_fill(xi.y);
    float T = S + F - S * F;
    if (P.nobs) {
        float2 gd;
        const float O = wall_fill(obstacle_distance(xi, gd));
        T = T + O - T * O;
    }
    const float C = rho * P.inv_rho0 + T - 1.f;
    P.pres[i] = fmaxf(C, 0.f);
    if (mode == 2) return;
    // claim coarse cells (compact ids assigned on first touch)
    int key = coarse_key(0, xi);
#pragma unroll
    for (int L = 0; L < MAXL; ++L) {
        if (L >= P.nlev) break;
        if (L > 0) key = parent_key(L, key);
        int* slot = P.cmap[L] + key;
        if (*(volatile int*)slot == -1 && atomicCAS(slot, -1, -2) == -1) {
            const int id = atomicAdd(P.ccount[L], 1);
            P.ckey[L][id] = key;
            atomicExch(slot, id);
        }
    }
}

// Energy gradient (analytic) + global max|g| and sum g^2
extern "C" __global__ void k_gradient() {
    __shared__ float smax[32], ssum[32];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float peak = 0.f, sq = 0.f;
    if (i < P.n) {
        const float2 xi = P.cand[i], ti = P.xt[i];
        float gx = (xi.x - ti.x) * P.inv_dt2, gy = (xi.y - ti.y) * P.inv_dt2;
        const int mi = P.use_mat ? P.mat[i] : 0;
        if (P.use_mat) { gx *= P.mat_mass[mi]; gy *= P.mat_mass[mi]; }
        const float pi = P.pres[i];
        const int cnt = P.nbcnt[i];
        float ax = 0.f, ay = 0.f, rx = 0.f, ry = 0.f;
        for (int k = 0; k < cnt; ++k) {
            const int j = P.nb[k * P.n + i];
            const float2 xj = P.cand[j];
            const float dx = xi.x - xj.x, dy = xi.y - xj.y;
            const float q = sqrtf(dx * dx + dy * dy + 1e-30f) * P.inv_h;
            const float tq = fmaxf(1.f - q, 0.f);
            const float f = (pi + P.pres[j]) * (tq * tq * tq);
            ax += f * dx; ay += f * dy;
            if (P.imm > 0.f && P.mat[j] != mi) {   // cross-material repulsion: d/dx_i of shape^2 / 2
                const float t2 = tq * tq;
                const float g = t2 * t2 * (1.f + 4.f * q) * (tq * t2);
                rx += g * dx; ry += g * dy;
            }
        }
        const float kd = P.k * P.inv_rho0 * P.gradC;
        gx += kd * ax; gy += kd * ay;
        if (P.imm > 0.f) { const float ki = -20.f * P.imm * P.inv_h * P.inv_h; gx += ki * rx; gy += ki * ry; }
        // wall fill (own density term) and soft walls
        const float S = wall_fill(xi.x) + wall_fill(P.tank_w - xi.x);
        const float F = wall_fill(xi.y);
        const float dSx = wall_fill_grad(xi.x) - wall_fill_grad(P.tank_w - xi.x);
        const float kp = P.k * pi;
        if (P.nobs) {   // tank fill T and obstacle fill O combine as 1 - (1 - T)(1 - O); soft obstacle penalty
            float2 gd;
            const float d = obstacle_distance(xi, gd);
            const float O = wall_fill(d), dO = wall_fill_grad(d), T = S + F - S * F;
            gx += kp * (dSx * (1.f - F) * (1.f - O) + dO * gd.x * (1.f - T));
            gy += kp * (wall_fill_grad(xi.y) * (1.f - S) * (1.f - O) + dO * gd.y * (1.f - T));
            const float pen = fmaxf(P.wall_r - d, 0.f);
            gx -= P.kw * pen * gd.x; gy -= P.kw * pen * gd.y;
        } else {
            gx += kp * dSx * (1.f - F);
            gy += kp * wall_fill_grad(xi.y) * (1.f - S);
        }
        const float r = P.wall_r;
        gx += P.kw * (-fmaxf(r - xi.x, 0.f) + fmaxf(r - (P.tank_w - xi.x), 0.f));
        gy += P.kw * (-fmaxf(r - xi.y, 0.f));
        if (P.use_visc) {
            const float2 si = P.x[i];
            const float dix = xi.x - si.x, diy = xi.y - si.y;
            const int vc = P.vnbcnt[i];
            float vx = 0.f, vy = 0.f;
            const float vi = P.use_mat ? P.mat_visc[mi] : 0.f;
            for (int k = 0; k < vc; ++k) {
                const int j = P.vnb[k * P.n + i];
                float w = P.vnbw[k * P.n + i];
                if (P.use_mat) w *= 0.5f * (vi + P.mat_visc[P.mat[j]]);   // per-material rates (already / dt)
                const float2 cj = P.cand[j], sj = P.x[j];
                vx += w * (dix - (cj.x - sj.x)); vy += w * (diy - (cj.y - sj.y));
            }
            if (P.use_mat) { gx += vx; gy += vy; } else { gx += P.visc * vx; gy += P.visc * vy; }
        }
        P.g[i] = make_float2(gx, gy);
        peak = fmaxf(fabsf(gx), fabsf(gy));
        sq = gx * gx + gy * gy;
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, o));
        sq += __shfl_xor_sync(0xffffffff, sq, o);
    }
    if (lane == 0) { smax[warp] = peak; ssum[warp] = sq; }
    __syncthreads();
    if (warp == 0) {
        const int nw = blockDim.x >> 5;
        peak = lane < nw ? smax[lane] : 0.f;
        sq = lane < nw ? ssum[lane] : 0.f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, o));
            sq += __shfl_xor_sync(0xffffffff, sq, o);
        }
        if (lane == 0) {
            atomicMax(reinterpret_cast<int*>(P.red), __float_as_int(peak));
            atomicAdd(P.red + 1, sq);
        }
    }
}

// --force-features and the residual gate (sim/solver.py force_split + force_inputs, network_update): replaces
// k_gradient for such checkpoints. Per particle: the energy gradient split into its terms (inertia, density, walls,
// viscosity, interface), the Gauss-Newton diagonal per term, |D^-1 g|^2 -> gq2 (gate), and with force features the
// node inputs -> feat[i][6 ..] and the linear cell quantities (u_t, u_total, C+, count) summed into cforce of every
// level (k_force_nodes / k_coarse_pre divide by the count). Ends with k_gradient's max|g| and sum g^2.
// d wall_fill / d distance as torch autograd gives it: clamp(d / h, 0, 1) passes no gradient at d = 0 or h (a particle
// clamped onto a wall), unlike wall_fill_grad
__device__ __forceinline__ float wall_fill_grad_open(float d) {
    const float q = d * P.inv_h;
    return q > 0.f && q < 1.f ? wall_fill_grad(d) : 0.f;
}

extern "C" __global__ void k_force() {
    __shared__ float smax[32], ssum[32];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float peak = 0.f, sq = 0.f;
    if (i < P.n) {
        const float2 xi = P.cand[i], ti = P.xt[i], si = P.x[i];
        const int mi = P.use_mat ? P.mat[i] : 0;
        const float mass = P.use_mat ? P.mat_mass[mi] : 1.f;
        const float s = P.spacing, inv_s = 1.f / s;
        const float pi = P.pres[i];
        const float mvx = (xi.x - si.x) * inv_s, mvy = (xi.y - si.y) * inv_s;   // this step's move, spacings
        const int cnt = P.nbcnt[i];
        float sum = 0.f, ax = 0.f, ay = 0.f, rx = 0.f, ry = 0.f, ox = 0.f, oy = 0.f, cx = 0.f, cy = 0.f;
        float pgx = 0.f, pgy = 0.f, flow = 0.f;
        for (int k = 0; k < cnt; ++k) {
            const int j = P.nb[k * P.n + i];
            const float2 xj = P.cand[j], sj = P.x[j];
            const float dx = xi.x - xj.x, dy = xi.y - xj.y;
            const float q = sqrtf(dx * dx + dy * dy + 1e-30f) * P.inv_h;
            const float tq = fmaxf(1.f - q, 0.f);
            const float t3 = tq * tq * tq;
            const float pj = P.pres[j];
            sum += P.nbw[k * P.n + i];
            const float f = (pi + pj) * t3;
            ax += f * dx; ay += f * dy;
            const float gw = P.gradC * t3 * P.inv_rho0, wx = gw * dx, wy = gw * dy;   // grad_i W_ij / rho0
            ox += wx; oy += wy;
            if (pj > 0.f) { cx += wx * wx; cy += wy * wy; }
            pgx += (pj - pi) * wx; pgy += (pj - pi) * wy;
            flow += ((xj.x - sj.x) * inv_s - mvx) * wx + ((xj.y - sj.y) * inv_s - mvy) * wy;
            if (P.imm > 0.f && P.mat[j] != mi) {
                const float t2 = tq * tq;
                const float g = t2 * t2 * (1.f + 4.f * q) * (tq * t2);
                rx += g * dx; ry += g * dy;
            }
        }
        // wall fill (tank, obstacles), its gradient; soft-wall penalties; boundary distance and normal
        const float S = wall_fill(xi.x) + wall_fill(P.tank_w - xi.x), F = wall_fill(xi.y);
        const float dSx = wall_fill_grad_open(xi.x) - wall_fill_grad_open(P.tank_w - xi.x), dFy = wall_fill_grad_open(xi.y);
        const float r = P.wall_r;
        float fill = S + F - S * F, gfx = dSx * (1.f - F), gfy = dFy * (1.f - S);
        float wgx = P.kw * (-fmaxf(r - xi.x, 0.f) + fmaxf(r - (P.tank_w - xi.x), 0.f)), wgy = P.kw * (-fmaxf(r - xi.y, 0.f));
        float dwx = (xi.x < r || xi.x > P.tank_w - r) ? P.kw : 0.f, dwy = xi.y < r ? P.kw : 0.f;
        float dist = xi.x, nx = 1.f, ny = 0.f;
        if (P.tank_w - xi.x < dist) { dist = P.tank_w - xi.x; nx = -1.f; }
        if (xi.y < dist) { dist = xi.y; nx = 0.f; ny = 1.f; }
        if (P.nobs) {
            float2 gd;
            const float d = obstacle_distance(xi, gd);
            const float O = wall_fill(d), dO = wall_fill_grad_open(d), T = fill;
            gfx = dSx * (1.f - F) * (1.f - O) + dO * gd.x * (1.f - T);
            gfy = dFy * (1.f - S) * (1.f - O) + dO * gd.y * (1.f - T);
            fill = T + O - T * O;
            const float pen = fmaxf(r - d, 0.f);
            wgx -= P.kw * pen * gd.x; wgy -= P.kw * pen * gd.y;
            if (d < r) { dwx += P.kw; dwy += P.kw; }
            if (d < dist) { dist = d; nx = gd.x; ny = gd.y; }
            else if (d == dist) { nx = 0.5f * (nx + gd.x); ny = 0.5f * (ny + gd.y); }   // torch.minimum tie
        }
        const float C = P.wC * (1.f + sum) * P.inv_rho0 + fill - 1.f;
        // gradient terms
        const float gix = mass * P.inv_dt2 * (xi.x - ti.x), giy = mass * P.inv_dt2 * (xi.y - ti.y);
        const float kd = P.k * P.inv_rho0 * P.gradC, kp = P.k * pi;
        const float gdx = kd * ax + kp * gfx, gdy = kd * ay + kp * gfy;
        float gvx = 0.f, gvy = 0.f, links = 0.f;
        const float rate = P.use_mat ? P.mat_visc[mi] : P.visc;   // viscosity / dt of this particle
        if (P.use_visc) {
            const float dix = xi.x - si.x, diy = xi.y - si.y;
            const int vc = P.vnbcnt[i];
            const float vi = P.use_mat ? P.mat_visc[mi] : 0.f;
            for (int k = 0; k < vc; ++k) {
                const int j = P.vnb[k * P.n + i];
                const float w0 = P.vnbw[k * P.n + i];
                links += w0;
                const float w = P.use_mat ? w0 * 0.5f * (vi + P.mat_visc[P.mat[j]]) : w0;
                const float2 cj = P.cand[j], sj = P.x[j];
                gvx += w * (dix - (cj.x - sj.x)); gvy += w * (diy - (cj.y - sj.y));
            }
            if (!P.use_mat) { gvx *= P.visc; gvy *= P.visc; }
        }
        float gnx = 0.f, gny = 0.f;
        if (P.imm > 0.f) { const float ki = -20.f * P.imm * P.inv_h * P.inv_h; gnx = ki * rx; gny = ki * ry; }
        const float gx = gix + gdx + wgx + gvx + gnx, gy = giy + gdy + wgy + gvy + gny;
        P.g[i] = make_float2(gx, gy);
        peak = fmaxf(fabsf(gx), fabsf(gy));
        sq = gx * gx + gy * gy;
        // Gauss-Newton diagonal per term (fluid.gauss_newton_diagonal)
        const float active = C > 0.f ? 1.f : 0.f;
        const float ownx = ox + gfx, owny = oy + gfy;
        const float din = mass * P.inv_dt2;
        const float ddx = P.k * (active * ownx * ownx + cx), ddy = P.k * (active * owny * owny + cy);
        const float dv = rate * links;
        const float Dx = din + ddx + dwx + dv, Dy = din + ddy + dwy + dv;
        if (P.gate) {
            const float qx = gx / fmaxf(Dx, 1e-12f), qy = gy / fmaxf(Dy, 1e-12f);
            P.gq2[i] = qx * qx + qy * qy;
        }
        if (P.force) {
            float* out = P.feat + (size_t)i * FK + 6;
            const float dt2 = P.dt * P.dt, fu = -dt2 / (mass * s);
            const float tx[5] = {gix, gdx, wgx, gvx, gnx}, ty[5] = {giy, gdy, wgy, gvy, gny};
            float ux = 0.f, uy = 0.f;
#pragma unroll
            for (int t = 0; t < 5; ++t) {
                out[2 * t] = asinhf(tx[t] * fu / STEP_UNIT);
                out[2 * t + 1] = asinhf(ty[t] * fu / STEP_UNIT);
                ux += tx[t] * fu; uy += ty[t] * fu;
            }
            out[10] = asinhf(C / COMPRESSION_UNIT);
            out[11] = active;
            out[12] = (float)cnt / P.occupancy + fill;
            out[13] = fminf(fmaxf(dist * inv_s, -2.f), 8.f);
            out[14] = nx; out[15] = ny;
            out[16] = 10.f * tanhf(mvx * 0.1f); out[17] = 10.f * tanhf(mvy * 0.1f);   // soft_clip
            out[18] = asinhf(pgx * s / COMPRESSION_UNIT); out[19] = asinhf(pgy * s / COMPRESSION_UNIT);
            const float div = flow * s;
            out[20] = asinhf(div / COMPRESSION_UNIT);
            if (P.force == 2) {
#pragma unroll
                for (int t = 0; t < 5; ++t) {
                    out[21 + 2 * t] = asinhf(-tx[t] / (Dx * s) / STEP_UNIT);
                    out[22 + 2 * t] = asinhf(-ty[t] / (Dy * s) / STEP_UNIT);
                }
                const float md = 0.5f * (Dx + Dy);
                out[31] = log10f(md * dt2 / mass);
                out[32] = din / md;
                out[33] = 0.5f * (ddx + ddy) / md;
                out[34] = 0.5f * (dwx + dwy) / md;
                out[35] = dv / md;
                out[36] = P.lg_groups[0]; out[37] = P.lg_groups[1]; out[38] = P.lg_groups[2];
                out[39] = log10f(fmaxf(rate * dt2 * links / mass, 1e-6f));
                out[40] = asinhf((-div + (gfx * mvx + gfy * mvy) * s) / COMPRESSION_UNIT);
            }
            // linear cell quantities, summed into this particle's cell at every level
            const float lin[NCF] = {tx[0] * fu, ty[0] * fu, tx[1] * fu, ty[1] * fu, tx[2] * fu, ty[2] * fu,
                                    tx[3] * fu, ty[3] * fu, tx[4] * fu, ty[4] * fu, ux, uy, fmaxf(C, 0.f)};
            int key = coarse_key(0, xi);
            for (int L = 0; L < P.nlev; ++L) {
                if (L > 0) key = parent_key(L, key);
                float* cell = P.cforce[L] + (size_t)P.cmap[L][key] * CFS;
#pragma unroll
                for (int c = 0; c < NCF; ++c) atomicAdd(cell + c, lin[c]);
                atomicAdd(cell + NCF, 1.f);
            }
        }
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, o));
        sq += __shfl_xor_sync(0xffffffff, sq, o);
    }
    if (lane == 0) { smax[warp] = peak; ssum[warp] = sq; }
    __syncthreads();
    if (warp == 0) {
        const int nw = blockDim.x >> 5;
        peak = lane < nw ? smax[lane] : 0.f;
        sq = lane < nw ? ssum[lane] : 0.f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, o));
            sq += __shfl_xor_sync(0xffffffff, sq, o);
        }
        if (lane == 0) {
            atomicMax(reinterpret_cast<int*>(P.red), __float_as_int(peak));
            atomicAdd(P.red + 1, sq);
        }
    }
}

// --force-features, after k_force: each particle's cell u_total at every level (asinh of the cell mean / STEP_UNIT),
// the last 2 * nlev node inputs
extern "C" __global__ void k_force_nodes() {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P.n) return;
    float* out = P.feat + (size_t)i * FK + 6 + P.nfeat;
    int key = coarse_key(0, P.cand[i]);
    for (int L = 0; L < P.nlev; ++L) {
        if (L > 0) key = parent_key(L, key);
        const float* cell = P.cforce[L] + (size_t)P.cmap[L][key] * CFS;
        const float count = cell[NCF];
        out[2 * L] = asinhf(cell[10] / count / STEP_UNIT);
        out[2 * L + 1] = asinhf(cell[11] / count / STEP_UNIT);
    }
}

// ---------------------------------------------------------------------------------- GNN tile machinery
// A tile is 16 rows (particles or coarse cells) owned by a group of TWW warps (TWW = 1, 2 or 4 with NT % TWW == 0;
// CTAs have 4 warps, i.e. 4 / TWW tiles). Warp w of the group owns output n-tiles OWN*w .. OWN*w + OWN - 1
// (OWN = NT / TWW) of every WIDTH-wide layer and hidden n-tiles HNT/TWW * w .. of the 4*WIDTH-wide MLP layer, whose
// second matmul is split over K and reduced through shared memory when TWW > 1. TWW = 1 (one warp per tile, no CTA
// syncs) is best when there are many tiles; TWW = 4 (or 2) shortens each warp's dependent chain for small particle
// counts. Activations stay in the mma accumulator layout: lane (g = lane / 4, t = lane % 4) holds rows g and g + 8,
// columns nt * 8 + 2t (+1). Full-width A operands (16 x WIDTH, fp16) go through one smem tile per group.

#define PSTRIDE (WIDTH + 8)

template <int TWW> struct TileSmem {
    __half a[16 * TSTRIDE];               // A operand tile
    float part[TWW > 1 ? TWW : 1][TWW > 1 ? 16 * PSTRIDE : 1];   // split-K partial sums (TWW > 1)
    float stat[2][TWW][16];               // row-statistic partials (sum, squared deviations)
    float dir[TWW][16][2];                // direction-head partial dots
};

// barrier of one tile group: its warp (TWW = 1), the CTA (TWW = 4) or named barrier 1 + group (TWW = 2: two groups
// per CTA whose tile loops may run different trip counts)
template <int TWW> __device__ __forceinline__ void group_sync() {
    if (TWW == 1) __syncwarp();
    else if (TWW == 4) __syncthreads();
    else asm volatile("bar.sync %0, %1;" :: "r"(1 + (int)(threadIdx.x >> 5) / TWW), "r"(32 * TWW) : "memory");
}

__device__ __forceinline__ float gelu(float x) { return 0.5f * x * (1.f + erff(x * 0.70710678118654752f)); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float soft_clip(float v) { return 10.f * tanhf(v * 0.1f); }

__device__ __forceinline__ void load_a(const __half* tile, u32 a[KS][4], int lane) {
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
        a[ks][0] = *reinterpret_cast<const u32*>(tile + g * TSTRIDE + ks * 16 + 2 * t);
        a[ks][1] = *reinterpret_cast<const u32*>(tile + (g + 8) * TSTRIDE + ks * 16 + 2 * t);
        a[ks][2] = *reinterpret_cast<const u32*>(tile + g * TSTRIDE + ks * 16 + 2 * t + 8);
        a[ks][3] = *reinterpret_cast<const u32*>(tile + (g + 8) * TSTRIDE + ks * 16 + 2 * t + 8);
    }
}

// all NT n-tiles (C layout) -> fp16 A fragments
__device__ __forceinline__ void c_to_a(const float c[NT][4], u32 a[KS][4]) {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
        a[ks][0] = pack2(c[2 * ks][0], c[2 * ks][1]);
        a[ks][1] = pack2(c[2 * ks][2], c[2 * ks][3]);
        a[ks][2] = pack2(c[2 * ks + 1][0], c[2 * ks + 1][1]);
        a[ks][3] = pack2(c[2 * ks + 1][2], c[2 * ks + 1][3]);
    }
}

// out (own 3 n-tiles) = a @ W^T + b, W packed [NT][KS]
template <int TWW> __device__ __forceinline__ void lin_own(const u32 a[KS][4], const uint2* W, const float* b, float out[NT / TWW][4], int w, int lane) {
    const int t = lane & 3;
#pragma unroll
    for (int j = 0; j < (NT / TWW); ++j) {
        const int col = ((NT / TWW) * w + j) * 8 + 2 * t;
        const float b0 = __ldg(b + col), b1 = __ldg(b + col + 1);
        out[j][0] = b0; out[j][1] = b1; out[j][2] = b0; out[j][3] = b1;
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int j = 0; j < (NT / TWW); ++j) mma16816(out[j], a[ks], ldw(W, ((NT / TWW) * w + j) * KS + ks, lane));
}

// Row mean and 1/std over the full 96 columns (biased variance, eps 1e-5), from the own columns of every warp.
template <int TWW> __device__ __forceinline__ void row_norm(const float x[NT / TWW][4], TileSmem<TWW>& S, int w, int lane, float m[2], float r[2]) {
    const int g = lane >> 2, t = lane & 3;
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int j = 0; j < (NT / TWW); ++j) { s0 += x[j][0] + x[j][1]; s1 += x[j][2] + x[j][3]; }
    s0 += __shfl_xor_sync(0xffffffff, s0, 1); s0 += __shfl_xor_sync(0xffffffff, s0, 2);
    s1 += __shfl_xor_sync(0xffffffff, s1, 1); s1 += __shfl_xor_sync(0xffffffff, s1, 2);
    if (TWW > 1) {
        if (t == 0) { S.stat[0][w][g] = s0; S.stat[0][w][g + 8] = s1; }
        group_sync<TWW>();
        s0 = s1 = 0.f;
#pragma unroll
        for (int q = 0; q < TWW; ++q) { s0 += S.stat[0][q][g]; s1 += S.stat[0][q][g + 8]; }
    }
    m[0] = s0 * (1.f / WIDTH);
    m[1] = s1 * (1.f / WIDTH);
    float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int j = 0; j < (NT / TWW); ++j) {
        float d;
        d = x[j][0] - m[0]; v0 += d * d; d = x[j][1] - m[0]; v0 += d * d;
        d = x[j][2] - m[1]; v1 += d * d; d = x[j][3] - m[1]; v1 += d * d;
    }
    v0 += __shfl_xor_sync(0xffffffff, v0, 1); v0 += __shfl_xor_sync(0xffffffff, v0, 2);
    v1 += __shfl_xor_sync(0xffffffff, v1, 1); v1 += __shfl_xor_sync(0xffffffff, v1, 2);
    if (TWW > 1) {
        if (t == 0) { S.stat[1][w][g] = v0; S.stat[1][w][g + 8] = v1; }
        group_sync<TWW>();
        v0 = v1 = 0.f;
#pragma unroll
        for (int q = 0; q < TWW; ++q) { v0 += S.stat[1][q][g]; v1 += S.stat[1][q][g + 8]; }
    }
    r[0] = rsqrtf(v0 * (1.f / WIDTH) + 1e-5f);
    r[1] = rsqrtf(v1 * (1.f / WIDTH) + 1e-5f);
}

// y = LayerNorm(x) on the own columns
template <int TWW> __device__ __forceinline__ void apply_norm(const float x[NT / TWW][4], const float m[2], const float r[2], const float* gam,
                                           const float* bet, float y[NT / TWW][4], int w, int lane) {
    const int t = lane & 3;
#pragma unroll
    for (int j = 0; j < (NT / TWW); ++j) {
        const int col = ((NT / TWW) * w + j) * 8 + 2 * t;
        const float g0 = __ldg(gam + col), g1 = __ldg(gam + col + 1), b0 = __ldg(bet + col), b1 = __ldg(bet + col + 1);
        y[j][0] = (x[j][0] - m[0]) * r[0] * g0 + b0;
        y[j][1] = (x[j][1] - m[0]) * r[0] * g1 + b1;
        y[j][2] = (x[j][2] - m[1]) * r[1] * g0 + b0;
        y[j][3] = (x[j][3] - m[1]) * r[1] * g1 + b1;
    }
}

// own columns -> fp16 smem tile
template <int TWW> __device__ __forceinline__ void put_tile(const float y[NT / TWW][4], __half* tile, int w, int lane) {
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int j = 0; j < (NT / TWW); ++j) {
        const int col = ((NT / TWW) * w + j) * 8 + 2 * t;
        *reinterpret_cast<u32*>(tile + g * TSTRIDE + col) = pack2(y[j][0], y[j][1]);
        *reinterpret_cast<u32*>(tile + (g + 8) * TSTRIDE + col) = pack2(y[j][2], y[j][3]);
    }
}

// own columns of rows -> fp16 global [rows][96]
template <int TWW> __device__ __forceinline__ void store_own_half(__half* dst, const float y[NT / TWW][4], int row0, int count, int w, int lane) {
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int i = row0 + g + 8 * r;
        if (i < count) {
#pragma unroll
            for (int j = 0; j < (NT / TWW); ++j)
                *reinterpret_cast<u32*>(dst + (size_t)i * WIDTH + ((NT / TWW) * w + j) * 8 + 2 * t) = pack2(y[j][2 * r], y[j][2 * r + 1]);
        }
    }
}

template <int TWW> __device__ __forceinline__ void load_own_half(const __half* src, float x[NT / TWW][4], int row0, int count, int w, int lane) {
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int i = row0 + g + 8 * r;
#pragma unroll
        for (int j = 0; j < (NT / TWW); ++j) {
            float2 f = make_float2(0.f, 0.f);
            if (i < count) f = __half22float2(*reinterpret_cast<const __half2*>(src + (size_t)i * WIDTH + ((NT / TWW) * w + j) * 8 + 2 * t));
            x[j][2 * r] = f.x; x[j][2 * r + 1] = f.y;
        }
    }
}

template <int TWW> __device__ __forceinline__ void load_own_float(const float* src, float x[NT / TWW][4], int row0, int count, int w, int lane) {
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int i = row0 + g + 8 * r;
#pragma unroll
        for (int j = 0; j < (NT / TWW); ++j) {
            float2 f = make_float2(0.f, 0.f);
            if (i < count) f = *reinterpret_cast<const float2*>(src + (size_t)i * WIDTH + ((NT / TWW) * w + j) * 8 + 2 * t);
            x[j][2 * r] = f.x; x[j][2 * r + 1] = f.y;
        }
    }
}

template <int TWW> __device__ __forceinline__ void store_own_float(float* dst, const float y[NT / TWW][4], int row0, int count, int w, int lane) {
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int i = row0 + g + 8 * r;
        if (i < count) {
#pragma unroll
            for (int j = 0; j < (NT / TWW); ++j)
                *reinterpret_cast<float2*>(dst + (size_t)i * WIDTH + ((NT / TWW) * w + j) * 8 + 2 * t) = make_float2(y[j][2 * r], y[j][2 * r + 1]);
        }
    }
}

// x += row of a per-cell fp32 table (cluster id per particle), own columns
template <int TWW> __device__ __forceinline__ void add_own_cell(const float* tab, const int* cof, float x[NT / TWW][4], int row0, int w, int lane) {
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int i = row0 + g + 8 * r;
        if (i < P.n) {
            const float* row = tab + (size_t)cof[i] * WIDTH;
#pragma unroll
            for (int j = 0; j < (NT / TWW); ++j) {
                const float2 f = *reinterpret_cast<const float2*>(row + ((NT / TWW) * w + j) * 8 + 2 * t);
                x[j][2 * r] += f.x; x[j][2 * r + 1] += f.y;
            }
        }
    }
}

#ifndef HCH
#define HCH 4         // hidden n-tiles per MLP chunk (independent accumulator chains in the first matmul)
#endif
#ifndef BLOCK_EXP
#define BLOCK_EXP 0   // timing experiment: 1 = skip the MLP
#endif

// This warp's split-K share of W2 GELU(W1 a + b1): its 96 hidden columns, contributions to all 96 outputs.
template <int TWW> __device__ __forceinline__ void mlp_part(const u32 a[KS][4], const BlockW& B, float part[NT][4], int w, int lane) {
    const int t = lane & 3;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) part[nt][0] = part[nt][1] = part[nt][2] = part[nt][3] = 0.f;
#pragma unroll 1
    for (int ch = 0; ch < HNT / TWW / HCH; ++ch) {
        const int hn0 = HNT / TWW * w + HCH * ch;    // first hidden n-tile of the chunk
        float hcur[HCH][4];
#pragma unroll
        for (int q = 0; q < HCH; ++q) {
            const int col = (hn0 + q) * 8 + 2 * t;
            const float b0 = __ldg(B.b1 + col), b1 = __ldg(B.b1 + col + 1);
            hcur[q][0] = b0; hcur[q][1] = b1; hcur[q][2] = b0; hcur[q][3] = b1;
        }
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
#pragma unroll
            for (int q = 0; q < HCH; ++q) mma16816(hcur[q], a[ks], ldw(B.W1, (hn0 + q) * KS + ks, lane));
#pragma unroll
        for (int kk = 0; kk < HCH / 2; ++kk) {
            u32 ha[4];
            ha[0] = pack2(gelu(hcur[2 * kk][0]), gelu(hcur[2 * kk][1]));
            ha[1] = pack2(gelu(hcur[2 * kk][2]), gelu(hcur[2 * kk][3]));
            ha[2] = pack2(gelu(hcur[2 * kk + 1][0]), gelu(hcur[2 * kk + 1][1]));
            ha[3] = pack2(gelu(hcur[2 * kk + 1][2]), gelu(hcur[2 * kk + 1][3]));
            const int hk = hn0 / 2 + kk;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) mma16816(part[nt], ha, ldw(B.W2, nt * HKS + hk, lane));
        }
    }
}

// x (own columns) += sum over the 4 warps' partial MLP outputs
template <int TWW> __device__ __forceinline__ void reduce_parts(const float part[NT][4], TileSmem<TWW>& S, float x[NT / TWW][4], int w, int lane) {
    const int g = lane >> 2, t = lane & 3;
    if constexpr (TWW == 1) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) x[nt][e] += part[nt][e];
    } else {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        *reinterpret_cast<float2*>(&S.part[w][g * PSTRIDE + nt * 8 + 2 * t]) = make_float2(part[nt][0], part[nt][1]);
        *reinterpret_cast<float2*>(&S.part[w][(g + 8) * PSTRIDE + nt * 8 + 2 * t]) = make_float2(part[nt][2], part[nt][3]);
    }
    group_sync<TWW>();
#pragma unroll
    for (int q = 0; q < TWW; ++q)
#pragma unroll
        for (int j = 0; j < (NT / TWW); ++j) {
            const int col = ((NT / TWW) * w + j) * 8 + 2 * t;
            const float2 a = *reinterpret_cast<const float2*>(&S.part[q][g * PSTRIDE + col]);
            const float2 b = *reinterpret_cast<const float2*>(&S.part[q][(g + 8) * PSTRIDE + col]);
            x[j][0] += a.x; x[j][1] += a.y; x[j][2] += b.x; x[j][3] += b.y;
        }
    }
}

// MeanGraphBlock after the neighbour mean is in S.a: x += proj(mean); x += mlp(LN2(x)). Ends with S.a free.
template <int TWW> __device__ __forceinline__ void block_body(TileSmem<TWW>& S, const BlockW& B, float x[NT / TWW][4], int w, int lane) {
    u32 a[KS][4];
    load_a(S.a, a, lane);
    {
        float pr[NT / TWW][4];
        lin_own<TWW>(a, B.Wp, B.pb, pr, w, lane);
#pragma unroll
        for (int j = 0; j < (NT / TWW); ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) x[j][e] += pr[j][e];
    }
    if (BLOCK_EXP >= 1) { group_sync<TWW>(); return; }
    float m[2], r[2], y[(NT / TWW)][4];
    row_norm<TWW>(x, S, w, lane, m, r);                 // its syncs also retire every warp's reads of S.a
    apply_norm<TWW>(x, m, r, B.n2g, B.n2b, y, w, lane);
    if (TWW == 1) __syncwarp();                    // (TWW > 1: row_norm's syncs retired the reads of S.a)
    put_tile<TWW>(y, S.a, w, lane);
    group_sync<TWW>();
    load_a(S.a, a, lane);
    const int t = lane & 3;
#pragma unroll
    for (int j = 0; j < (NT / TWW); ++j) {
        const int col = ((NT / TWW) * w + j) * 8 + 2 * t;
        const float b0 = __ldg(B.b2 + col), b1 = __ldg(B.b2 + col + 1);
        x[j][0] += b0; x[j][1] += b1; x[j][2] += b0; x[j][3] += b1;
    }
    float part[NT][4];
    mlp_part<TWW>(a, B, part, w, lane);
    reduce_parts<TWW>(part, S, x, w, lane);             // its sync retires every warp's reads of S.a
    if (TWW == 1) __syncwarp();
}

// Input features + encoder -> h0 (own columns). The 6 -> 96 first layer runs on the tensor cores with
// features and weights split into fp16 hi + lo parts (hi*hi + lo*hi + hi*lo), i.e. ~fp32 accuracy.
template <int TWW> __device__ __forceinline__ void encoder_own(int row0, int w, int lane, float x[NT / TWW][4], __half* tile) {
    const int g = lane >> 2, t = lane & 3;
    const float peak = __int_as_float(*reinterpret_cast<const int*>(P.red));
    const float sumsq = P.red[1];
    const float tiny = 1.17549435e-38f;
    const float pk = peak > 0.f ? peak : 1.f;
    const float ms = fmaxf(sumsq / (pk * pk) * (0.5f * P.inv_n), tiny);
    const float rms = fmaxf(peak * sqrtf(ms), tiny);
    // lane t < 3 holds feature pair t: (g / rms, g_prev / rms, dx_prev / step scale) of rows g and g + 8
    float sx = rms, sy = rms;
    const float2* src = P.g;
    if (t == 1) src = P.lg;
    if (t == 2) { src = P.lu; sx = fmaxf(expf(P.red[2]), tiny); sy = fmaxf(expf(P.red[3]), tiny); }
    // A fragment register e of k-step ks: row g + 8 (e & 1), columns ks * 16 + 2t + 8 (e >> 1) (+1); columns 0..5 are
    // the base features, 6.. the --force-features inputs (feat, EKS > 1), the rest zero padding
    u32 ahi[EKS][4], alo[EKS][4];
#pragma unroll
    for (int ks = 0; ks < EKS; ++ks)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            ahi[ks][e] = alo[ks][e] = 0u;
            const int i = row0 + g + 8 * (e & 1), col = ks * 16 + 2 * t + 8 * (e >> 1);
            if (i >= P.n || (EKS == 1 && col >= 6)) continue;
            float fx, fy;
            if (col < 6) {
                const float2 v = src[i];
                fx = soft_clip(v.x / sx); fy = soft_clip(v.y / sy);
            } else {
                const float2 v = *reinterpret_cast<const float2*>(P.feat + (size_t)i * FK + col);
                fx = v.x; fy = v.y;
            }
            const __half2 hi = __floats2half2_rn(fx, fy);
            const __half2 lo = __floats2half2_rn(fx - __low2float(hi), fy - __high2float(hi));
            ahi[ks][e] = *reinterpret_cast<const u32*>(&hi);
            alo[ks][e] = *reinterpret_cast<const u32*>(&lo);
        }
    // each warp computes its own n-tiles of layer 1; with TWW > 1 they are exchanged through the smem tile
    constexpr int OWNT = NT / TWW;
    float l1[OWNT][4];
#pragma unroll
    for (int j = 0; j < OWNT; ++j) {
        const int nt = OWNT * w + j, col = nt * 8 + 2 * t;
        const float b0 = __ldg(P.e1b + col), b1 = __ldg(P.e1b + col + 1);
        l1[j][0] = b0; l1[j][1] = b1; l1[j][2] = b0; l1[j][3] = b1;
#pragma unroll
        for (int ks = 0; ks < EKS; ++ks) {
            const uint2 whi = ldw(P.e1W, nt * EKS + ks, lane), wlo = ldw(P.e1Wlo, nt * EKS + ks, lane);
            mma16816(l1[j], ahi[ks], whi);
            mma16816(l1[j], alo[ks], whi);
            mma16816(l1[j], ahi[ks], wlo);
        }
    }
#pragma unroll
    for (int j = 0; j < OWNT; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) l1[j][e] = silu(l1[j][e]);
    u32 a[KS][4];
    if constexpr (TWW == 1) {
        c_to_a(l1, a);
    } else {
        put_tile<TWW>(l1, tile, w, lane);
        group_sync<TWW>();
        load_a(tile, a, lane);
        group_sync<TWW>();
    }
    lin_own<TWW>(a, P.e2W, P.e2b, x, w, lane);
}

#ifndef GATHER_EXP
#define GATHER_EXP 0  // timing experiment: 1 = skip the neighbour gather (self row only)
#endif

// Neighbour mean of tile rows [rbegin, rend) into the fp16 smem tile (two rows per pass, NT lanes x 8 channels).
// MODE 0: fine graph (ELL list, Wendland-shape weights, self weight 1); 1: coarse level L (3x3 cells, unweighted)
template <int MODE>
__device__ __forceinline__ void gather(const __half* src, int row0, int count, __half* tile, int lane, int rbegin, int rend,
                                       int L = 0) {
    const int half = lane >> 4, sub = lane & 15;
#pragma unroll 1
    for (int rr = rbegin; rr < rend; rr += 2) {
        const int row = rr + half, i = row0 + row;
        float acc[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) acc[q] = 0.f;
        float wsum = 0.f;
        if (i < count && sub < NT) {
            if (MODE == 0) {
                const uint4 s = __ldg(reinterpret_cast<const uint4*>(src + (size_t)i * WIDTH) + sub);
                const __half2* sh = reinterpret_cast<const __half2*>(&s);
#pragma unroll
                for (int q = 0; q < 4; ++q) { float2 f = __half22float2(sh[q]); acc[2 * q] = f.x; acc[2 * q + 1] = f.y; }
                wsum = 1.f;
                const int cnt = GATHER_EXP ? 0 : P.nbcnt[i];
                const int n = P.n;
                const int* nbi = P.nb + i;          // ELL, column-major: entry k of particle i at k * n + i
                const float* nbw = P.nbw + i;
                int k = 0;
                for (; k + 4 <= cnt; k += 4) {
                    int j[4]; float wt[4]; uint4 v[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u) { j[u] = nbi[(k + u) * n]; wt[u] = nbw[(k + u) * n]; }
#pragma unroll
                    for (int u = 0; u < 4; ++u) v[u] = __ldg(reinterpret_cast<const uint4*>(src + (size_t)j[u] * WIDTH) + sub);
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const __half2* vh = reinterpret_cast<const __half2*>(&v[u]);
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            float2 f = __half22float2(vh[q]);
                            acc[2 * q] += wt[u] * f.x; acc[2 * q + 1] += wt[u] * f.y;
                        }
                        wsum += wt[u];
                    }
                }
                for (; k < cnt; ++k) {
                    const int j = nbi[k * n];
                    const float wt = nbw[k * n];
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(src + (size_t)j * WIDTH) + sub);
                    const __half2* vh = reinterpret_cast<const __half2*>(&v);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float2 f = __half22float2(vh[q]);
                        acc[2 * q] += wt * f.x; acc[2 * q + 1] += wt * f.y;
                    }
                    wsum += wt;
                }
            } else {
                const int key = P.ckey[L][i];
                const int nx = P.cnx[L];
                const int* map = P.cmap[L];
#pragma unroll
                for (int oy = -1; oy <= 1; ++oy)
#pragma unroll
                    for (int ox = -1; ox <= 1; ++ox) {
                        const int m = map[key + oy * nx + ox];
                        if (m >= 0) {
                            const uint4 v = *(reinterpret_cast<const uint4*>(src + (size_t)m * WIDTH) + sub);
                            const __half2* vh = reinterpret_cast<const __half2*>(&v);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                float2 f = __half22float2(vh[q]);
                                acc[2 * q] += f.x; acc[2 * q + 1] += f.y;
                            }
                            wsum += 1.f;
                        }
                    }
            }
        }
        if (sub < NT) {
            const float inv = wsum > 0.f ? 1.f / fmaxf(wsum, 1e-12f) : 0.f;
            u32* dst = reinterpret_cast<u32*>(tile + row * TSTRIDE + sub * 8);
#pragma unroll
            for (int q = 0; q < 4; ++q) dst[q] = pack2(acc[2 * q] * inv, acc[2 * q + 1] * inv);
        }
    }
}

// ----------------------------------------------------------------------------------------- GNN
// Tile kernels: grid-stride over 16-row tiles; CTA = 4 warps = 4 / TWW tile groups. Each kernel is a template on
// TWW with extern "C" instances <name>_1, <name>_2 and <name>_4 (where NT % TWW == 0; the engine picks per particle
// count).

#define GNN_SETUP(TWW)                                                                     \
    __shared__ TileSmem<TWW> smem[4 / TWW];                                                \
    const int lane = threadIdx.x & 31, w = (threadIdx.x >> 5) % TWW, grp = (threadIdx.x >> 5) / TWW; \
    TileSmem<TWW>& S = smem[grp];                                                          \
    (void)S
#define TILE_LOOP(TWW, count) \
    for (int row0 = (blockIdx.x * (4 / TWW) + grp) * 16; row0 < (count); row0 += gridDim.x * (4 / TWW) * 16)

// features -> encoder -> LN1 of the fine block -> y0; level-0 cell ids and cell sizes of the particles, and the
// parent cell of every coarse cell of the levels above
template <int TWW> __device__ void encode_t() {
    GNN_SETUP(TWW);
    {
        const int stride = gridDim.x * blockDim.x;
        for (int L = 1; L < P.nlev; ++L) {
            const int cells = *P.ccount[L - 1];
            for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < cells; c += stride) {
                const int id = P.cmap[L][parent_key(L, P.ckey[L - 1][c])];
                P.cof[L][c] = id;
                P.crank[L][c] = atomicAdd(P.csize + P.coff[L] + id, 1);
            }
        }
    }
    TILE_LOOP(TWW, P.n) {
        if (w == 0 && lane < 16) {
            const int i = row0 + lane;
            if (i < P.n) {
                const int id = P.cmap[0][coarse_key(0, P.cand[i])];
                P.cof[0][i] = id;
                P.crank[0][i] = atomicAdd(P.csize + id, 1);
            }
        }
        float x[NT / TWW][4], m[2], r[2];
        encoder_own<TWW>(row0, w, lane, x, S.a);
        row_norm<TWW>(x, S, w, lane, m, r);
        apply_norm<TWW>(x, m, r, P.blk[0].n1g, P.blk[0].n1b, x, w, lane);
        store_own_half<TWW>(P.y0, x, row0, P.n, w, lane);
        group_sync<TWW>();
    }
}

// fine block: h2 = block(h0), h0 recomputed from the features
template <int TWW> __device__ void block_fine_t() {
    GNN_SETUP(TWW);
    TILE_LOOP(TWW, P.n) {
        float x[NT / TWW][4];
        encoder_own<TWW>(row0, w, lane, x, S.a);
        gather<0>(P.y0, row0, P.n, S.a, lane, 16 / TWW * w, 16 / TWW * (w + 1));
        group_sync<TWW>();
        block_body<TWW>(S, P.blk[0], x, w, lane);
        store_own_half<TWW>(P.h2, x, row0, P.n, w, lane);
        group_sync<TWW>();
    }
}

// coarse level L, round r: block over the cell graph; then the next round's LN1 (-> cy round r + 1, residual -> cx)
// or, after the last round, the back projection -> cdelta
template <int TWW> __device__ void coarse_block_t(int L, int r) {
    GNN_SETUP(TWW);
    const int count = *P.ccount[L];
    const int b = 1 + L * P.rounds + r;
    const bool last = r + 1 == P.rounds;
    const size_t round_rows = (size_t)P.cmax[L] * WIDTH;
    TILE_LOOP(TWW, count) {
        gather<1>(P.cy[L] + r * round_rows, row0, count, S.a, lane, 16 / TWW * w, 16 / TWW * (w + 1), L);
        float x[NT / TWW][4];
        load_own_float<TWW>(r == 0 && !P.force ? P.cmean[L] : P.cx[L], x, row0, count, w, lane);   // force: cx = mean + force_in
        group_sync<TWW>();
        block_body<TWW>(S, P.blk[b], x, w, lane);
        if (!last) {                 // (in place for r > 0: each row is read and written by its own tile only)
            float m[2], rs[2];
            store_own_float<TWW>(P.cx[L], x, row0, count, w, lane);
            row_norm<TWW>(x, S, w, lane, m, rs);
            apply_norm<TWW>(x, m, rs, P.blk[b + 1].n1g, P.blk[b + 1].n1b, x, w, lane);
            store_own_half<TWW>(P.cy[L] + (r + 1) * round_rows, x, row0, count, w, lane);
            group_sync<TWW>();
            continue;
        }
        put_tile<TWW>(x, S.a, w, lane);
        group_sync<TWW>();
        u32 a[KS][4];
        load_a(S.a, a, lane);
        float d[NT / TWW][4];
        lin_own<TWW>(a, P.backW[L], P.backb[L], d, w, lane);
        store_own_float<TWW>(P.cdelta[L], d, row0, count, w, lane);
        group_sync<TWW>();
    }
}

// h4 = h2 + (sum of the levels' deltas) -> LN1 of the post block -> y4
template <int TWW> __device__ void post_pre_t() {
    GNN_SETUP(TWW);
    TILE_LOOP(TWW, P.n) {
        float x[NT / TWW][4], m[2], r[2];
        load_own_half<TWW>(P.h2, x, row0, P.n, w, lane);
        add_own_cell<TWW>(P.dtot, P.cof[0], x, row0, w, lane);
        row_norm<TWW>(x, S, w, lane, m, r);
        apply_norm<TWW>(x, m, r, P.blk[1 + P.nlev * P.rounds].n1g, P.blk[1 + P.nlev * P.rounds].n1b, x, w, lane);
        store_own_half<TWW>(P.y4, x, row0, P.n, w, lane);
        group_sync<TWW>();
    }
}

// post block, output norm, direction head, pooled output sum
template <int TWW> __device__ void post_block_t() {
    GNN_SETUP(TWW);
    constexpr int OWNT = NT / TWW;
    const int g = lane >> 2, t = lane & 3;
    float pool[OWNT][2];
#pragma unroll
    for (int j = 0; j < OWNT; ++j) pool[j][0] = pool[j][1] = 0.f;
    TILE_LOOP(TWW, P.n) {
        gather<0>(P.y4, row0, P.n, S.a, lane, 16 / TWW * w, 16 / TWW * (w + 1));
        float x[OWNT][4], m[2], r[2];
        load_own_half<TWW>(P.h2, x, row0, P.n, w, lane);
        add_own_cell<TWW>(P.dtot, P.cof[0], x, row0, w, lane);
        group_sync<TWW>();
        block_body<TWW>(S, P.blk[1 + P.nlev * P.rounds], x, w, lane);
        row_norm<TWW>(x, S, w, lane, m, r);
        apply_norm<TWW>(x, m, r, P.onw, P.onb, x, w, lane);          // z = output_norm(h)
        const bool v0 = row0 + g < P.n, v1 = row0 + g + 8 < P.n;
#pragma unroll
        for (int j = 0; j < OWNT; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) pool[j][e] += (v0 ? x[j][e] : 0.f) + (v1 ? x[j][2 + e] : 0.f);
        put_tile<TWW>(x, S.a, w, lane);
        group_sync<TWW>();
        // direction head: tanh(W2 SiLU(W1 z + b1) + b2)
        u32 a[KS][4];
        load_a(S.a, a, lane);
        float hd[OWNT][4];
        lin_own<TWW>(a, P.d1W, P.d1b, hd, w, lane);
        float o[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
#pragma unroll
        for (int j = 0; j < OWNT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = (OWNT * w + j) * 8 + 2 * t + (e & 1), rr = e >> 1;
                const float s = silu(hd[j][e]);
                o[rr][0] += __ldg(P.d2w + col) * s;
                o[rr][1] += __ldg(P.d2w + WIDTH + col) * s;
            }
#pragma unroll
        for (int rr = 0; rr < 2; ++rr)
#pragma unroll
            for (int a2 = 0; a2 < 2; ++a2) {
                o[rr][a2] += __shfl_xor_sync(0xffffffff, o[rr][a2], 1);
                o[rr][a2] += __shfl_xor_sync(0xffffffff, o[rr][a2], 2);
            }
        if constexpr (TWW == 1) {
            if (t == 0) {
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    const int i = row0 + g + 8 * rr;
                    if (i < P.n) P.dir[i] = make_float2(tanhf(o[rr][0] + P.d2b[0]), tanhf(o[rr][1] + P.d2b[1]));
                }
            }
            __syncwarp();
        } else {
            if (t == 0) {
                S.dir[w][g][0] = o[0][0]; S.dir[w][g][1] = o[0][1];
                S.dir[w][g + 8][0] = o[1][0]; S.dir[w][g + 8][1] = o[1][1];
            }
            group_sync<TWW>();
            if (w == 0 && lane < 16) {
                const int row = lane, i = row0 + row;
                if (i < P.n) {
                    float ox = 0.f, oy = 0.f;
#pragma unroll
                    for (int q = 0; q < TWW; ++q) { ox += S.dir[q][row][0]; oy += S.dir[q][row][1]; }
                    P.dir[i] = make_float2(tanhf(ox + P.d2b[0]), tanhf(oy + P.d2b[1]));
                }
            }
            group_sync<TWW>();
        }
    }
    // pooled sum of the normalized output: reduce over the 8 row groups, one atomic per column per warp
#pragma unroll
    for (int j = 0; j < OWNT; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float s = pool[j][e];
            s += __shfl_xor_sync(0xffffffff, s, 4);
            s += __shfl_xor_sync(0xffffffff, s, 8);
            s += __shfl_xor_sync(0xffffffff, s, 16);
            if (g == 0) atomicAdd(P.red + 8 + (OWNT * w + j) * 8 + 2 * t + e, s);
        }
}

#define INSTANCES(TWW)                                                                                 \
    extern "C" __global__ void __launch_bounds__(128) k_encode_##TWW() { encode_t<TWW>(); }             \
    extern "C" __global__ void __launch_bounds__(128) k_block_fine_##TWW() { block_fine_t<TWW>(); }     \
    extern "C" __global__ void __launch_bounds__(128) k_coarse_block_##TWW(int L, int r) { coarse_block_t<TWW>(L, r); } \
    extern "C" __global__ void __launch_bounds__(128) k_post_pre_##TWW() { post_pre_t<TWW>(); }         \
    extern "C" __global__ void __launch_bounds__(128) k_post_block_##TWW() { post_block_t<TWW>(); }
INSTANCES(1)
#if NT % 2 == 0
INSTANCES(2)
#endif
#if NT % 4 == 0
INSTANCES(4)
#endif

// member lists of the coarse cells (after the scan of the cell sizes): particles of level 0, child cells of L >= 1
extern "C" __global__ void k_members() {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P.n) return;
    for (int L = 0; L < P.nlev; ++L) {
        if (L > 0 && i >= *P.ccount[L - 1]) continue;
        const int c = P.coff[L] + P.cof[L][i];
        P.cmem[P.cstart[c] + P.cbsum[c >> 12] + P.crank[L][i]] = i;
    }
}

// coarse level L: mean over the cell's members (level 0: h2 of the particles; level L >= 1: particle-count-weighted
// mean of the child cells' pooled input + delta, i.e. the mean of h2 + delta_0 + ... + delta_{L-1} over the
// particles), LN1 of round 0 -> cy. One CTA (4 warps) per cell; warps split the members.
extern "C" __global__ void __launch_bounds__(128) k_coarse_pre(int L) {
    __shared__ float part[4][WIDTH];
    __shared__ float red2[2][4];
    __shared__ float wpart[4];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int count = *P.ccount[L];
    const BlockW& B = P.blk[1 + L * P.rounds];
    for (int c = blockIdx.x; c < count; c += gridDim.x) {
        const int slot = P.coff[L] + c;
        const int begin = P.cstart[slot] + P.cbsum[slot >> 12], size = P.csize[slot];
        float v[CW];
#pragma unroll
        for (int q = 0; q < CW; ++q) v[q] = 0.f;
        float num = 0.f;
        int m = w;
        if (L == 0) {
            for (; m + 4 < size; m += 8) {               // two members per pass (independent loads)
                const int i0 = P.cmem[begin + m], i1 = P.cmem[begin + m + 4];
                const __half* h0 = P.h2 + (size_t)i0 * WIDTH;
                const __half* h1 = P.h2 + (size_t)i1 * WIDTH;
#pragma unroll
                for (int q = 0; q < CW; ++q)
                    if (lane + 32 * q < WIDTH) v[q] += __half2float(h0[lane + 32 * q]) + __half2float(h1[lane + 32 * q]);
            }
            for (; m < size; m += 4) {
                const int i = P.cmem[begin + m];
                const __half* h = P.h2 + (size_t)i * WIDTH;
#pragma unroll
                for (int q = 0; q < CW; ++q)
                    if (lane + 32 * q < WIDTH) v[q] += __half2float(h[lane + 32 * q]);
            }
            num = (float)size;
        } else {
            const float* mean = P.cmean[L - 1];
            const float* delta = P.cdelta[L - 1];
            for (; m < size; m += 4) {
                const int k = P.cmem[begin + m];
                const float wk = P.cnum[L - 1][k];
#pragma unroll
                for (int q = 0; q < CW; ++q) {
                    const int col = lane + 32 * q;
                    if (col < WIDTH) v[q] += wk * (mean[(size_t)k * WIDTH + col] + delta[(size_t)k * WIDTH + col]);
                }
                num += wk;
            }
            if (lane == 0) wpart[w] = num;
        }
#pragma unroll
        for (int q = 0; q < CW; ++q)
            if (lane + 32 * q < WIDTH) part[w][lane + 32 * q] = v[q];
        __syncthreads();
        if (L > 0) num = wpart[0] + wpart[1] + wpart[2] + wpart[3];
        if (threadIdx.x == 0) P.cnum[L][c] = num;
        float mean = 0.f, val = 0.f;
        if (threadIdx.x < WIDTH) {
            val = (part[0][threadIdx.x] + part[1][threadIdx.x] + part[2][threadIdx.x] + part[3][threadIdx.x]) / num;
            P.cmean[L][(size_t)c * WIDTH + threadIdx.x] = val;
            if (P.force) {   // CoarseLevel.force_in: pooled hidden + Linear(asinh(cell force means)); round 0 input -> cx
                const float* cf = P.cforce[L] + (size_t)c * CFS;
                const float* wr = P.fiW[L] + threadIdx.x * NCF;
                float a = P.fib[L][threadIdx.x];
#pragma unroll
                for (int k = 0; k < NCF; ++k)
                    a += wr[k] * asinhf(cf[k] / cf[NCF] / (k < NCF - 1 ? STEP_UNIT : COMPRESSION_UNIT));
                val += a;
                P.cx[L][(size_t)c * WIDTH + threadIdx.x] = val;
            }
        }
        float s = val;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
        if (lane == 0) red2[0][w] = s;
        __syncthreads();
        mean = (red2[0][0] + red2[0][1] + red2[0][2] + red2[0][3]) * (1.f / WIDTH);
        const float d = threadIdx.x < WIDTH ? val - mean : 0.f;
        float q2 = d * d;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) q2 += __shfl_xor_sync(0xffffffff, q2, o);
        if (lane == 0) red2[1][w] = q2;
        __syncthreads();
        const float rstd = rsqrtf((red2[1][0] + red2[1][1] + red2[1][2] + red2[1][3]) * (1.f / WIDTH) + 1e-5f);
        if (threadIdx.x < WIDTH)
            P.cy[L][(size_t)c * WIDTH + threadIdx.x] = __float2half_rn(d * rstd * B.n1g[threadIdx.x] + B.n1b[threadIdx.x]);
        __syncthreads();
    }
}

// dtot = delta_0 + delta_1 + ... per level-0 cell (nlev >= 2; with one level dtot is cdelta[0])
extern "C" __global__ void k_delta_sum() {
    const int total = *P.ccount[0] * WIDTH;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < total; e += gridDim.x * blockDim.x) {
        const int col = e % WIDTH;
        int k = e / WIDTH;
        float v = P.cdelta[0][e];
        for (int L = 1; L < P.nlev; ++L) {
            k = P.cof[L][k];
            v += P.cdelta[L][(size_t)k * WIDTH + col];
        }
        P.dtot[e] = v;
    }
}

// per-episode step-size controller; resets the per-iteration accumulators
extern "C" __global__ void k_scale() {   // one block of 128 threads
    __shared__ float pooled[WIDTH], hid[WIDTH], out[2][4];
    const int tid = threadIdx.x;
    if (tid < WIDTH) pooled[tid] = P.red[8 + tid] * P.inv_n;
    __syncthreads();
    if (tid < WIDTH) {
        float s = P.s1b[tid];
        for (int c = 0; c < WIDTH; ++c) s += P.s1w[tid * WIDTH + c] * pooled[c];
        hid[tid] = silu(s);
    }
    __syncthreads();
    if (tid < 64) {
        const int a = tid >> 5, lane = tid & 31;
        float s = 0.f;
        for (int c = lane; c < WIDTH; c += 32) s += P.s2w[a * WIDTH + c] * hid[c];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
        if (lane == 0) out[a][0] = s + P.s2b[a];
    }
    __syncthreads();
    if (tid < 2) {
        const float ctrl = 2.f * tanhf(out[tid][0] * 0.5f) - 1.f;
        const float ls = fmaxf(P.red[2 + tid] + ctrl, -20.f);
        P.red[4 + tid] = expf(ls);
        P.red[2 + tid] = fminf(ls, P.max_log);
    }
    if (tid < WIDTH) P.red[8 + tid] = 0.f;
    if (tid == 0) { P.red[0] = 0.f; P.red[1] = 0.f; }
    if (tid < P.nlev) { *P.cprev[tid] = *P.ccount[tid]; *P.ccount[tid] = 0; }
}

// update = scale * direction, smooth truncation, box clamp, history; resets coarse-cell scratch
extern "C" __global__ void k_apply() {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    for (int L = 0; L < P.nlev; ++L) {
        if (i < *P.cprev[L]) {
            P.cmap[L][P.ckey[L][i]] = -1;
            P.csize[P.coff[L] + i] = 0;
            if (P.force)
#pragma unroll
                for (int k = 0; k <= NCF; ++k) P.cforce[L][(size_t)i * CFS + k] = 0.f;
        }
    }
    if (i >= P.n) return;
    const float2 d = P.dir[i], c = P.cand[i];
    float ux = P.red[4] * d.x, uy = P.red[5] * d.y;
    if (P.gate_c > 0.f) {   // optimizer.residual_gate: u c|q| / sqrt(|u|^2 + c^2 |q|^2 + eps^2), |q|^2 nbhd mean
        float q2 = P.gq2[i];
        if (P.gate_nb) {
            float ws = 1.f;
            const int cnt = P.nbcnt[i];
            for (int k = 0; k < cnt; ++k) {
                const float w = P.nbw[k * P.n + i];
                q2 += w * P.gq2[P.nb[k * P.n + i]];
                ws += w;
            }
            q2 /= ws;
        }
        const float cq = P.gate_c * sqrtf(q2);
        const float gate = cq / sqrtf(ux * ux + uy * uy + cq * cq + P.gate_eps * P.gate_eps);
        ux *= gate; uy *= gate;
    }
    const float len = fmaxf(sqrtf(ux * ux + uy * uy), 1e-30f);
    const float f = P.limit * tanhf(len / P.limit) / len;
    float mx = c.x + ux * f, my = c.y + uy * f;
    mx = fminf(fmaxf(mx, 0.f), P.tank_w);
    my = fmaxf(my, 0.f);
    if (P.nobs) project_out(mx, my);
    P.lu[i] = make_float2(mx - c.x, my - c.y);
    P.lg[i] = P.g[i];
    P.cand[i] = make_float2(mx, my);
}

// One classical Jacobi iteration (sim/solver.py jacobi_iteration): move = -alpha g / diag with the Gauss-Newton
// diagonal of fluid.gauss_newton_diagonal, smooth truncation, box clamp + obstacle projection. After k_neighbours(2) and
// k_gradient; leaves the learned history (lg, lu) alone and resets the gradient reductions for the next step's GNN.
// The new positions go to dir (free after k_apply), then k_jacobi_commit copies them to cand.
extern "C" __global__ void k_jacobi() {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) { P.red[0] = 0.f; P.red[1] = 0.f; }
    if (i >= P.n) return;
    const float2 xi = P.cand[i], g = P.g[i];
    const int cnt = P.nbcnt[i];
    float ox = 0.f, oy = 0.f, cx = 0.f, cy = 0.f;
    for (int k = 0; k < cnt; ++k) {
        const int j = P.nb[k * P.n + i];
        const float2 xj = P.cand[j];
        const float dx = xi.x - xj.x, dy = xi.y - xj.y;
        const float q = sqrtf(dx * dx + dy * dy + 1e-30f) * P.inv_h;
        const float tq = fmaxf(1.f - q, 0.f);
        const float f = P.gradC * tq * tq * tq * P.inv_rho0;
        const float wx = f * dx, wy = f * dy;
        ox += wx; oy += wy;
        if (P.pres[j] > 0.f) { cx += wx * wx; cy += wy * wy; }
    }
    // own wall-fill gradient (tank walls, obstacles) and wall curvature
    const float S = wall_fill(xi.x) + wall_fill(P.tank_w - xi.x), F = wall_fill(xi.y);
    const float dSx = wall_fill_grad(xi.x) - wall_fill_grad(P.tank_w - xi.x), dFy = wall_fill_grad(xi.y);
    const float r = P.wall_r;
    float wallx = (xi.x < r || xi.x > P.tank_w - r) ? P.kw : 0.f, wally = xi.y < r ? P.kw : 0.f;
    if (P.nobs) {
        float2 gd;
        const float d = obstacle_distance(xi, gd);
        const float O = wall_fill(d), dO = wall_fill_grad(d), T = S + F - S * F;
        ox += dSx * (1.f - F) * (1.f - O) + dO * gd.x * (1.f - T);
        oy += dFy * (1.f - S) * (1.f - O) + dO * gd.y * (1.f - T);
        if (d < r) { wallx += P.kw; wally += P.kw; }
    } else {
        ox += dSx * (1.f - F);
        oy += dFy * (1.f - S);
    }
    const float active = P.pres[i] > 0.f ? 1.f : 0.f;
    const int mi = P.use_mat ? P.mat[i] : 0;
    const float inertia = P.inv_dt2 * (P.use_mat ? P.mat_mass[mi] : 1.f);
    float visc = 0.f;
    if (P.use_visc) {
        const int vc = P.vnbcnt[i];
        for (int k = 0; k < vc; ++k) visc += P.vnbw[k * P.n + i];
        visc *= P.use_mat ? P.mat_visc[mi] : P.visc;
    }
    const float dgx = inertia + P.k * (active * ox * ox + cx) + visc + wallx;
    const float dgy = inertia + P.k * (active * oy * oy + cy) + visc + wally;
    const float ux = -JACOBI_ALPHA * g.x / dgx, uy = -JACOBI_ALPHA * g.y / dgy;
    const float len = fmaxf(sqrtf(ux * ux + uy * uy), 1e-30f);
    const float t = P.limit * tanhf(len / P.limit) / len;
    float mx = fminf(fmaxf(xi.x + ux * t, 0.f), P.tank_w), my = fmaxf(xi.y + uy * t, 0.f);
    if (P.nobs) project_out(mx, my);
    P.dir[i] = make_float2(mx, my);   // neighbours still read cand: k_jacobi_commit moves it over
}

extern "C" __global__ void k_jacobi_commit() {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < P.n) P.cand[i] = P.dir[i];
}

// finish_step: velocities and accepted positions
extern "C" __global__ void k_finish() {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P.n) return;
    const float2 c = P.cand[i], x = P.x[i], v = P.v[i];
    P.pv[i] = v;
    P.v[i] = make_float2((c.x - x.x) * P.inv_dt, (c.y - x.y) * P.inv_dt);
    P.x[i] = c;
}
