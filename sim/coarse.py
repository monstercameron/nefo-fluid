"""Offline two-level Galerkin coarse correction for the implicit-Euler step (round 6, Astra section 3).

At the current candidate x of an Episode, with r = grad Phi(x) (Phi = fluid.packed_energy, the incremental potential)
and the Gauss-Newton Hessian

    A = M / dt^2 + k J_a^T J_a + K_wall          (J_a: rows of the active density constraints, as gauss_newton_diagonal;
                                                  K_wall: kw n n^T per wall/obstacle contact; viscosity is zero here)

the correction minimizes the local quadratic model over coarse displacements dx = P z:

    A_c = P^T A P,   A_c z = -P^T r,   dx = P z,

with P a vector-valued bilinear prolongation from grid nodes `cell` spacings apart (2, 4 or 8). P is fluid-connected:
a particle-node link is dropped when the segment between them passes more than half a spacing into a solid (obstacle
SDF), and each particle's remaining weights are renormalized, so P keeps rigid translations and never couples fluid
across a wall. A_c is assembled directly from the pair kernel gradients (J P is formed sparsely, never the particle
Hessian) and solved densely in float64: fine offline, a few hundred to a few thousand nodes.

Active set: gauss_newton_diagonal's rule (C + lambda/k > 0) gives a useless coarse model here. On the jittered lattice
most particles sit just below activation (U-tube, frame 2: median C = -0.011, 13% active), so the strict model has no
density curvature for 87% of the fluid; the coarse solve then compresses them freely and Phi rises (at alpha = 1 by
~100x the predicted decrease; 2s cell: every step rejected). Counting rows with C > -ACTIVE_MARGIN (0.05) as active
makes the model hold: same state, 4s cell, actual decrease 35.2 against 27.9 predicted at alpha = 1 (Phi 74.6).
The Gauss-Newton curvature itself was checked against an exact Hessian-vector product (z^T A_c z 109 vs 110).
That margin set is still not enough after the learned iterations: a handful of rows outside it (2-10 of ~1,500) get
compressed by the full step, and Phi rises (wave tank, coarse after K3: +397 actual against -2.9 predicted, dx_max
only 0.3 spacings). So the correction is a small active-set loop: solve, add the rows the clamped step x + dx would
activate, solve again (ACTIVE_PASSES solves at most; the set converges in 2-3). With it the same 12 frames accept
alpha = 1 in 11 of 12 calls and the actual decrease is at least the predicted one. Nodes carrying under
MIN_NODE_MASS particles are dropped from P (they had moved surface particles by up to 40-100 spacings).

The step x + alpha dx (then box/obstacle clamped) is accepted for the first alpha in 1, 0.5, 0.25 that lowers Phi,
evaluated with a fresh neighbour list; otherwise alpha = 0. The neighbour list is refreshed after acceptance.

make_coarse_stepper inserts it into the learned stepper (sweep.make_stepper's structure) after learned iteration
`after` (default 1): learned x1, coarse, learned x(K - 1), Jacobi finish, finish_step. solver.py and sweep.py are
used unchanged. The learned history is left as the network wrote it (the coarse move is not in last_update).

Placement (measured, pool, 1,800 particles, CPU, 24 frames): after=1 makes the following learned iterations add
energy (v_rms 0.184 m/s at frame 25 against 0.061 for plain K3; the fleet runs with after=1 diverge on the wave tank
and U-tube). after=K (coarse after the last learned iteration, before the Jacobi finish) stays at plain-K3 levels
(v_rms 0.053). Hypothesis: the network was trained on its own iterates, and a state with the long modes already
removed is outside what it saw; its later iterations then over-correct.
"""

import torch

from fluid import (
    StepData, build_pairs, compression, obstacle_distance, obstacle_sdf_rows, packed_clamp_box, packed_energy,
    pair_weights, walls_fill_gradient,
)
from solver import accept_learned, jacobi_iteration, learned_iteration, wendland_gradient
from sweep import JACOBI_ALPHA

ALPHAS = (1.0, 0.5, 0.25)
ACTIVE_MARGIN = 0.05  # density rows with C > -margin count as active in A (see the module notes)
MIN_NODE_MASS = 2.0   # particles of bilinear weight a node needs to stay in P (see prolongation)
ACTIVE_PASSES = 3     # coarse solves per correction; each later one adds the rows the previous step would activate
LINK_SAMPLES = 8
LINK_DEPTH = 0.5      # spacings a link may pass inside a solid (nodes just inside a wall stay usable)
CORNERS = ((0, 0), (1, 0), (0, 1), (1, 1))


def prolongation(x, fields, cell, min_node_mass=MIN_NODE_MASS):
    """Bilinear fluid-connected prolongation: (node index (N, 4) into 0..count-1, weights (N, 4) rows summing to 1,
    node count). cell is the node spacing in metres; nodes sit at integer multiples of it from the tank origin.
    Nodes carrying less than min_node_mass particles of weight are dropped (their particles renormalize over the
    remaining corners): such a node is nearly free in A_c, so the solve moves it, and its few particles, far."""
    base = torch.floor(x / cell)
    frac = x / cell - base
    offsets = x.new_tensor(CORNERS)
    corner = base[:, None, :] + offsets[None]                                    # (N, 4, 2) node coordinates
    wx = torch.stack((1 - frac[:, 0], frac[:, 0], 1 - frac[:, 0], frac[:, 0]), 1)
    wy = torch.stack((1 - frac[:, 1], 1 - frac[:, 1], frac[:, 1], frac[:, 1]), 1)
    weight = wx * wy
    if fields.obstacles is not None:
        node = corner * cell
        t = torch.arange(1, LINK_SAMPLES + 1, device=x.device, dtype=x.dtype) / LINK_SAMPLES
        points = x[:, None, None, :] + t[None, None, :, None] * (node - x[:, None, :])[:, :, None, :]
        sdf = obstacle_sdf_rows(points.reshape(-1, 2), fields.obstacles[:, :6]).min(1).values
        connected = (sdf.reshape(len(x), 4, LINK_SAMPLES) > -LINK_DEPTH * float(fields.spacing[0])).all(-1)
        orphan = ~(connected & (weight > 0)).any(1)
        nearest = torch.nn.functional.one_hot(weight.argmax(1), 4).bool()
        connected = connected | (orphan[:, None] & nearest)                      # never leave a particle unlinked
        weight = weight * connected
    key = corner[..., 0].long() * 1_000_003 + corner[..., 1].long()
    if min_node_mass > 0:
        used = weight > 0
        _, index = torch.unique(key[used], return_inverse=True)
        mass = weight.new_zeros(int(index.max()) + 1).index_add(0, index, (weight / weight.sum(1, keepdim=True))[used])
        keep = torch.zeros_like(used)
        keep[used] = mass[index] >= min_node_mass
        lost = ~keep.any(1)
        keep = keep | (lost[:, None] & torch.nn.functional.one_hot(weight.argmax(1), 4).bool())
        weight = weight * keep
    weight = weight / weight.sum(1, keepdim=True).clamp_min(1e-30)
    used = weight > 0
    unique, index = torch.unique(key[used], return_inverse=True)
    nodes = torch.zeros_like(key)
    nodes[used] = index
    return nodes, weight * used, len(unique)


def wall_hessian(x, fields):
    """(N, 2, 2) Gauss-Newton curvature of the soft walls and obstacles, kw n n^T per active contact."""
    r = 0.5 * fields.spacing
    kw = fields.kw
    h = x.new_zeros(len(x), 2, 2)
    h[:, 0, 0] = kw * (((x[:, 0] < r) | (x[:, 0] > fields.tank_width - r)).to(x.dtype))
    h[:, 1, 1] = kw * (x[:, 1] < r).to(x.dtype)
    if fields.obstacles is not None:
        with torch.enable_grad():
            xg = x.detach().requires_grad_(True)
            d = obstacle_distance(xg, fields)
            (n,) = torch.autograd.grad(d.sum(), xg)
        contact = (d.detach() < r).to(x.dtype) * kw
        h = h + contact[:, None, None] * n[:, :, None] * n[:, None, :]
    return h


def coarse_system(ep, cell, margin=ACTIVE_MARGIN):
    """Coarse Gauss-Newton pieces at ep.candidate: (A_c without the density term (2C, 2C) float64, J P (N, 2C),
    active density rows (N,) float64, P dense (N, C) float64, gradient r (N, 2), energy, node count C).
    The full A_c is the first piece + k (J P)^T diag(active) (J P)."""
    fields, step = ep.node_fields(), ep.step_data()
    x = ep.candidate.detach()
    energy, r = ep.energy_and_gradient()
    nodes, weight, count = prolongation(x, fields, cell)
    n, dev, f64 = len(x), x.device, torch.float64
    rows = torch.arange(n, device=dev)[:, None].expand(n, 4)
    P = torch.zeros(n, count, dtype=f64, device=dev).index_put_((rows, nodes), weight.to(f64), accumulate=True)
    mass = torch.ones(n, dtype=f64, device=dev) if fields.mass is None else fields.mass.to(f64)
    dt2 = float(fields.dt[0]) ** 2
    A = torch.zeros(count, 2, count, 2, dtype=f64, device=dev)
    inertia = (P * mass[:, None]).T @ P / dt2
    hw = wall_hessian(x, fields).to(f64)
    for a in range(2):
        A[:, a, :, a] += inertia
        for b in range(2):
            if bool(hw[:, a, b].any()):
                A[:, a, :, b] += P.T @ (P * hw[:, a, b][:, None])
    # density: k (J P)^T diag(active) (J P), J P formed from the pair gradients and each particle's 4 nodes
    i, j = step.pairs[:, 0], step.pairs[:, 1]
    rho0, h = float(fields.rho0[0]), float(fields.h[0])
    g = (wendland_gradient(x[i] - x[j], h) / rho0).to(f64)
    c = compression(x, step.pairs, fields)
    active = ((c + step.pressure / fields.k) > -margin).to(f64)
    own = (torch.zeros(n, 2, dtype=f64, device=dev).index_add(0, i, g).index_add(0, j, -g)
           + walls_fill_gradient(x, fields).to(f64))
    JP = own[:, None, :] * P[:, :, None]                                          # (N, C, 2)
    w64 = weight.to(f64)
    for row, col, sign in ((i, j, -1.0), (j, i, 1.0)):                          # d rho_i/d x_j = -g_ij, d rho_j/d x_i = g_ij
        values = sign * w64[col][:, :, None] * g[:, None, :]                       # (P, 4, 2)
        r_idx = row[:, None, None].expand(-1, 4, 2)
        n_idx = nodes[col][:, :, None].expand(-1, 4, 2)
        a_idx = torch.arange(2, device=dev)[None, None, :].expand(len(row), 4, 2)
        JP.index_put_((r_idx, n_idx, a_idx), values, accumulate=True)
    return A.reshape(2 * count, 2 * count), JP.reshape(n, 2 * count), active, P, r, energy, count


def active_rows(x, ep, margin):
    """Density rows with C + lambda / k > -margin at positions x (fresh neighbour list)."""
    fields = ep.node_fields()
    c = compression(x, build_pairs(x, ep.params.search_radius), fields)
    return ((c + ep.step_data().pressure / fields.k) > -margin).to(torch.float64)


def coarse_correction(ep, cell_spacings=4.0, log=None, margin=ACTIVE_MARGIN, active_passes=ACTIVE_PASSES):
    """Apply one Galerkin coarse correction to ep.candidate (in place); returns the accepted alpha."""
    fields = ep.node_fields()
    cell = cell_spacings * ep.params.spacing
    base, JP, active, P, r, energy, count = coarse_system(ep, cell, margin)
    b = (P.T @ r.to(torch.float64)).reshape(-1)
    base = base + 1e-12 * float(base.diagonal().mean()) * torch.eye(len(base), dtype=base.dtype, device=base.device)
    x0 = ep.candidate
    for solve in range(active_passes):                                            # grow the active set (see notes)
        z = torch.linalg.solve(base + float(fields.k[0]) * (JP * active[:, None]).T @ JP, -b)
        dx = (P @ z.reshape(count, 2)).to(x0.dtype)
        if solve == active_passes - 1:
            break
        grown = torch.maximum(active, active_rows(packed_clamp_box(x0 + dx, fields), ep, margin))
        if bool((grown == active).all()):
            break
        active = grown
    predicted = float(-0.5 * (b * z).sum())                                       # model decrease 1/2 b^T A^-1 b
    accepted, after = 0.0, float(energy)
    for alpha in ALPHAS:
        trial = packed_clamp_box(x0 + alpha * dx, fields)
        pairs = build_pairs(trial, ep.params.search_radius)
        step = StepData(ep.inertial, ep.x, ep.step_data().pressure, pairs, pair_weights(ep.x, pairs, ep.params.h))
        value = float(packed_energy(trial, step, fields)[0])
        if value < float(energy):
            accepted, after = alpha, value
            ep.candidate = trial
            ep.refresh_pairs()
            break
    if log is not None:
        s = ep.params.spacing
        move = dx.norm(dim=1)
        log.append({"nodes": count, "alpha": accepted, "energy": float(energy), "decrease": float(energy) - after,
                    "predicted": predicted, "dx_rms_s": float(move.square().mean().sqrt()) / s,
                    "dx_max_s": float(move.max()) / s})
    return accepted


def make_coarse_stepper(network, learned, jacobi, cell_spacings, after=1, log=None, active_passes=ACTIVE_PASSES):
    """sweep.make_stepper with a coarse correction before learned iteration `after` (after=learned: at the end)."""
    def step(ep):
        with torch.no_grad():
            for k in range(learned + 1):
                if k == after and cell_spacings:
                    coarse_correction(ep, cell_spacings, log, active_passes=active_passes)
                if k == learned:
                    break
                proposals, scales, _, _, grads, _ = learned_iteration(network, [ep])
                accept_learned([ep], proposals, scales, grads)
        for _ in range(jacobi):
            jacobi_iteration(ep, JACOBI_ALPHA)
        ep.finish_step()
    return step


def summarize(log):
    """Aggregate coarse-correction diagnostics over a run (grad-div locking shows as decrease << predicted)."""
    if not log:
        return {}
    alphas = [e["alpha"] for e in log]
    ratio = [e["decrease"] / e["predicted"] for e in log if e["predicted"] > 0]
    rel = [e["decrease"] / max(abs(e["energy"]), 1e-30) for e in log]
    ratio.sort()
    return {"coarse_calls": len(log), "coarse_nodes": round(sum(e["nodes"] for e in log) / len(log), 1),
            "coarse_alpha1_pct": round(100 * sum(a == 1.0 for a in alphas) / len(alphas), 1),
            "coarse_rejected_pct": round(100 * sum(a == 0.0 for a in alphas) / len(alphas), 1),
            "coarse_decrease_over_predicted_median": round(ratio[len(ratio) // 2], 3) if ratio else None,
            "coarse_rel_decrease_mean": float(f"{sum(rel) / len(rel):.3g}"),
            "coarse_dx_rms_s": round(sum(e["dx_rms_s"] for e in log) / len(log), 4),
            "coarse_dx_max_s": round(max(e["dx_max_s"] for e in log), 3)}

