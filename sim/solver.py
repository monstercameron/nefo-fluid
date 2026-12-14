# Portions adapted from NeDO (https://github.com/zhojyu/nedo, commit 8124a20), Copyright the NeDO authors,
# licensed under the Apache License 2.0 (licenses/NeDO-Apache-2.0.txt). Modified for 2D particle fluids.
"""Time stepping: one Episode = one fluid simulation, advanced by any of the solvers below.

All solvers share the same step structure (NeDO's solver.py):
    prepare_step  -> inertial target x~, adaptive first guess, neighbour list at that guess
    iterate K     -> candidate <- solver update (each particle's move truncated to MAX_MOVE spacings,
                     then clamped to the box); neighbour list refreshed when a particle drifts 0.5 spacing
    finish_step   -> v = (x_new - x_old) / dt; augmented-Lagrangian pressure update
"""

import math
import time

import torch

from fluid import (
    GRAVITY, MAX_MOVE, NodeFields, Params, Scene, StepData, build_pairs, compression, gauss_newton_diagonal,
    initial_guess, inertial_target, obstacle_distance, packed_clamp_box, packed_energy, pair_weights,
    truncate_moves, walls_fill, walls_fill_gradient, wendland,
)
from optimizer import (
    COMPRESSION_UNIT, STEP_UNIT, History, Packed, features, force_features, preconditioned_features, soft_clip,
)


class Episode:
    def __init__(self, scene: Scene, device, *, budget=10, horizon=10**9, stiffness_scale=1.0,
                 initial_scale=1e-4, generator=None):
        self.scene = scene
        self.params = Params.from_scene(scene, stiffness_scale)
        self.base_k = self.params.k / stiffness_scale
        x, v = scene.initial_state(generator)
        self.x, self.v = x.to(device), v.to(device)
        self.previous_v = self.v.clone()
        self.pressure = torch.zeros(len(self.x), device=device)
        self.history = History.initial(len(self.x), device, initial_scale)
        self.budget = budget
        self.horizon = horizon
        self.frame = 0
        self.max_compression = 0.0
        self._fields = None
        self.prepare_step()

    @property
    def n(self):
        return len(self.x)

    def set_stiffness_scale(self, scale):
        if self.params.k != self.base_k * scale:
            self.params.k = self.base_k * scale
            self._fields = None

    def node_fields(self):
        """Per-node constants for the packed energy, cached until the stiffness changes."""
        if self._fields is None:
            self._fields = NodeFields.build([self.params], [self.n], self.x.device)
        return self._fields

    def prepare_step(self):
        self.inertial = inertial_target(self.x, self.v, self.params)
        self.candidate = packed_clamp_box(initial_guess(self.x, self.v, self.previous_v, self.params), self.node_fields())
        self.refresh_pairs()
        self.iteration = 0

    def refresh_pairs(self):
        self.pairs = build_pairs(self.candidate, self.params.search_radius)
        self.pair_weight = pair_weights(self.x, self.pairs, self.params.h)
        self.pair_reference = self.candidate.clone()

    def drift(self):
        return (self.candidate - self.pair_reference).norm(dim=1).max()

    def drift_limit(self):
        return 0.5 * self.params.spacing

    def step_data(self) -> StepData:
        pressure = self.pressure if self.scene.augmented else torch.zeros_like(self.pressure)
        return StepData(self.inertial, self.x, pressure, self.pairs, self.pair_weight)

    def accept(self, proposal, refresh=True):
        self.candidate = proposal.detach()
        self.iteration += 1
        if refresh and self.drift() > self.drift_limit():
            self.refresh_pairs()

    def finish_step(self):
        fields = self.node_fields()
        c = compression(self.candidate, self.pairs, fields)
        self.max_compression = c.max()
        if self.scene.augmented:
            self.pressure = (self.pressure + fields.k * c).clamp_min(0)
        self.previous_v = self.v
        self.v = (self.candidate - self.x) / self.params.dt
        self.x = self.candidate
        self.frame += 1
        self.prepare_step()

    def energy(self, x=None):
        return packed_energy(self.candidate if x is None else x, self.step_data(), self.node_fields())[0]

    def energy_and_gradient(self, x=None):
        with torch.enable_grad():
            x = (self.candidate if x is None else x).detach().requires_grad_(True)
            e = self.energy(x)
            (g,) = torch.autograd.grad(e, x)
        return e.detach(), g

    def state_compression(self):
        """Compression of the accepted state (own neighbour list, so valid at any time)."""
        return compression(self.x, build_pairs(self.x, self.params.h), self.node_fields())

    def healthy(self):
        return bool(torch.isfinite(self.x).all()) and float(self.v.abs().max()) < 50.0 \
            and float(self.max_compression) < 1.0


# ---------------------------------------------------------------- learned optimizer (NeDO)

def pack_step_data(episodes, offsets) -> StepData:
    data = [e.step_data() for e in episodes]
    return StepData(
        torch.cat([d.inertial for d in data]),
        torch.cat([d.start for d in data]),
        torch.cat([d.pressure for d in data]),
        torch.cat([d.pairs + o for d, o in zip(data, offsets)]),
        torch.cat([d.pair_weight for d in data]),
    )


def offsets_of(sizes):
    offsets = [0]
    for n in sizes[:-1]:
        offsets.append(offsets[-1] + n)
    return offsets


# 2D Wendland C2 kernel gradient: grad_i W_ij = WENDLAND_GRADIENT / h^4 (1 - q)^3 (x_i - x_j)
WENDLAND_GRADIENT = -140.0 / math.pi


def force_split(x, step, f):
    """--force-features (owner 2026-12-14; reworked after Gemini round 7): everything the features need, from ONE
    forward and ONE backward pass that replace the packed_energy gradient pass of the iteration.

    The energy is fluid.packed_energy's, written out term by term, with every term on its own leaf copy of x so one
    backward returns each term's gradient separately (runs/debug/r6_force_check.py checks the energies, the summed
    gradient and the diagonal against packed_energy / gauss_newton_diagonal to fp32 precision). Returns a dict:
      energy (B,), gradient (N, D)           as packed_energy and its autograd gradient
      terms   5 x (N, D)                      FORCE_TERMS gradients: inertia M(x - x~)/dt^2 (carries gravity),
                                              density k (C + lambda/k)+ grad C (wall fill included), walls (tank and
                                              obstacle penalties, moving obstacles where they are now), viscosity,
                                              interface (immiscibility)
      diagonal 4 x (N, D)                     Gauss-Newton diagonal per term: inertia, density, walls, viscosity
                                              (their sum is gauss_newton_diagonal)
      compression, fill, neighbours (N,)      C, the wall/obstacle kernel fill, neighbours within h
      distance (N,), normal (N, D)            nearest tank wall or obstacle and its outward normal
      pressure_gradient (N, D), divergence (N,)  sum_j (C+_j - C+_i) grad_i W_ij / rho0 and sum_j (d_j - d_i) .
                                              grad_i W_ij / rho0 (d = this step's move), both times s: dimensionless"""
    x = x.detach()
    i, j = step.pairs[:, 0], step.pairs[:, 1]
    xd, xf, xw, xv, xi, xb = (x.clone().requires_grad_(True) for _ in range(6))
    r = 0.5 * f.spacing
    with torch.enable_grad():
        w = wendland((xd[i] - xd[j]).square().sum(-1), f.h[i])
        rho = wendland(torch.zeros_like(f.h), f.h).index_add(0, i, w).index_add(0, j, w)
        c = rho / f.rho0 + walls_fill(xd, f) - 1.0
        density = 0.5 * f.k * (c + step.pressure / f.k).clamp_min(0).square()
        fill = walls_fill(xf, f)
        walls = ((r - xw[:, 0]).clamp_min(0).square() + (r - (f.tank_width - xw[:, 0])).clamp_min(0).square()
                 + (r - xw[:, 1]).clamp_min(0).square())
        obstacle = None
        if f.obstacles is not None:
            obstacle = obstacle_distance(xw, f)
            walls = walls + (r - obstacle).clamp_min(0).square()
        walls = 0.5 * f.kw * walls
        d = xv - step.start
        rate = f.viscosity / f.dt
        pair_rate = rate[i] if f.mass is None else 0.5 * (rate[i] + rate[j])
        viscosity = 0.5 * pair_rate * step.pair_weight * (d[i] - d[j]).square().sum(-1)
        interface = None
        if f.immiscibility is not None:
            unlike = (f.material[i] != f.material[j]).to(x.dtype)
            shape = wendland((xi[i] - xi[j]).square().sum(-1), f.h[i]) / wendland(torch.zeros_like(f.h[i]), f.h[i])
            interface = 0.5 * f.immiscibility[i] * unlike * shape.square()
        distance = torch.stack((xb[:, 0], f.tank_width - xb[:, 0], xb[:, 1])).min(0).values
        if f.obstacles is not None:
            distance = torch.minimum(distance, obstacle_distance(xb, f))
        total = density.sum() + fill.sum() + walls.sum() + viscosity.sum() + distance.sum()
        if interface is not None:
            total = total + interface.sum()
        g_density, g_fill, g_walls, g_viscosity, g_interface, normal = torch.autograd.grad(
            total, (xd, xf, xw, xv, xi, xb), allow_unused=True, materialize_grads=True)
    mass = torch.ones_like(f.h) if f.mass is None else f.mass
    inv_dt2 = 1.0 / f.dt.square()
    g_inertia = (mass * inv_dt2)[:, None] * (x - step.inertial)
    terms = (g_inertia, g_density, g_walls, g_viscosity, g_interface)
    gradient = sum(terms)
    per_node = 0.5 * mass * inv_dt2 * (x - step.inertial).square().sum(-1) + density + walls
    pair_energy = viscosity if interface is None else viscosity + interface
    per_node = per_node.detach().index_add(0, i, pair_energy.detach())
    energy = per_node.new_zeros(f.count).index_add(0, f.segment, per_node)
    # Gauss-Newton diagonal per term (as fluid.gauss_newton_diagonal, with the kernel gradient written out)
    c = c.detach()
    rij = x[i] - x[j]
    q = ((rij.square().sum(-1) + 1e-30).sqrt() / f.h[i]).clamp_max(1.0)
    grad_w = (WENDLAND_GRADIENT / f.h[i] ** 4 * (1 - q) ** 3 / f.rho0[i])[:, None] * rij
    active = ((c + step.pressure / f.k) > 0).to(x.dtype)
    own = torch.zeros_like(x).index_add(0, i, grad_w).index_add(0, j, -grad_w) + g_fill
    cross = torch.zeros_like(x).index_add(0, i, active[j, None] * grad_w.square())
    cross = cross.index_add(0, j, active[i, None] * grad_w.square())
    d_density = f.k[:, None] * (active[:, None] * own.square() + cross)
    links = torch.zeros_like(f.k).index_add(0, i, step.pair_weight).index_add(0, j, step.pair_weight)
    d_viscosity = (f.viscosity / f.dt * links)[:, None].expand_as(x)
    d_walls = torch.stack((((x[:, 0] < r) | (x[:, 0] > f.tank_width - r)).to(x.dtype),
                           (x[:, 1] < r).to(x.dtype)), 1) * f.kw[:, None]
    if obstacle is not None:
        d_walls = d_walls + (obstacle.detach() < r).to(x.dtype)[:, None] * f.kw[:, None]
    d_inertia = (mass * inv_dt2)[:, None].expand_as(x)
    # neighbours within h, and the directional channels
    near = (q < 1.0).to(x.dtype)
    neighbours = torch.zeros_like(f.h).index_add(0, i, near).index_add(0, j, near)
    s = f.spacing
    plus = c.clamp_min(0)
    push = (plus[j] - plus[i])[:, None] * grad_w
    pressure_gradient = (torch.zeros_like(x).index_add(0, i, push).index_add(0, j, push)) * s[:, None]
    move = (x - step.start) / s[:, None]
    flow = ((move[j] - move[i]) * grad_w).sum(-1)
    divergence = torch.zeros_like(f.h).index_add(0, i, flow).index_add(0, j, flow) * s
    return {"energy": energy, "gradient": gradient, "terms": terms,
            "diagonal": (d_inertia, d_density, d_walls, d_viscosity),
            "compression": c, "fill": fill.detach(), "fill_gradient": g_fill, "links": links,
            "neighbours": neighbours, "distance": distance.detach(),
            "normal": normal, "move": move, "pressure_gradient": pressure_gradient, "divergence": divergence}


def force_inputs(split, step, f, full=True):
    """--force-features node inputs (N, NODE_FORCE_FEATURES[set]) and the linear per-node quantities pooled into
    the coarse cells (N, CELL_FORCE_FEATURES) - see optimizer.force_features for the units. full=False is the
    "basic" set (forces as free-flight steps u_t, particle state, kernel-gradient channels); full adds the local
    compliance (q_t, log10 D dt^2/m, diagonal shares), the dimensionless groups and the density rate."""
    mass = torch.ones_like(f.h) if f.mass is None else f.mass
    s = f.spacing[:, None]
    dt2 = f.dt.square()
    inertial = [-t * (dt2 / mass)[:, None] / s for t in split["terms"]]                   # u_t, spacings
    c = split["compression"]
    occupancy = math.pi * (f.h / f.spacing).square() - 1.0
    node = [torch.asinh(t / STEP_UNIT) for t in inertial] + [
        torch.asinh(c / COMPRESSION_UNIT)[:, None],
        (c > 0).to(c.dtype)[:, None],
        (split["neighbours"] / occupancy + split["fill"])[:, None],
        (split["distance"] / f.spacing).clamp(-2.0, 8.0)[:, None],
        split["normal"],
        soft_clip(split["move"]),
        torch.asinh(split["pressure_gradient"] / COMPRESSION_UNIT),
        torch.asinh(split["divergence"] / COMPRESSION_UNIT)[:, None],
    ]
    if full:
        diagonal = sum(split["diagonal"])
        newton = [-t / (diagonal * s) for t in split["terms"]]                             # q_t, spacings
        mean_diagonal = diagonal.mean(-1)
        shares = torch.stack([d.mean(-1) / mean_diagonal for d in split["diagonal"]], -1)
        # Astra round 7 2.3: G = g dt^2 / s, R = k dt^2 / s^2, R_w = k_w dt^2, viscous nu dt sum_j w_ij / m
        groups = torch.stack((GRAVITY * dt2 / f.spacing, f.k * dt2 / f.spacing.square(), f.kw * dt2,
                              (f.viscosity * f.dt * split["links"] / mass).clamp_min(1e-6)), -1)
        # density rate times dt (Astra 2.4): sum_j grad W_ij . (d_i - d_j) s / rho0 + grad fill_i . d_i s (walls at rest)
        rate = -split["divergence"] + (split["fill_gradient"] * split["move"]).sum(-1) * f.spacing
        node += [torch.asinh(t / STEP_UNIT) for t in newton] + [
            torch.log10(mean_diagonal * dt2 / mass)[:, None],
            shares,
            torch.log10(groups),
            torch.asinh(rate / COMPRESSION_UNIT)[:, None],
        ]
    cell = torch.cat(inertial + [sum(inertial), c.clamp_min(0)[:, None]], -1)
    return torch.cat(node, -1), cell


def network_update(network, episodes, candidate, step, fields, sizes):
    """Energies before (B,), the detached gradient, and the network's update (N, D) at `candidate`.

    Returns (before, gradient, history signal, updates, log scales): the history signal is what the next iteration
    sees as its previous gradient (the gradient, or the Newton step p = -D^-1 g for the preconditioned head).
    With network.reset_history the previous gradient/update are zeroed at the first iteration of every time step
    (only this function reads the history, so this equals zeroing them in Episode.prepare_step, for every caller)."""
    device = candidate.device
    split = None
    if network.force_features:   # one pass gives the energy, the gradient and every feature input
        split = force_split(candidate, step, fields)
        before, gradient = split["energy"], split["gradient"]
    else:
        with torch.enable_grad():
            x = candidate.detach().requires_grad_(True)
            before = packed_energy(x, step, fields)
            (gradient,) = torch.autograd.grad(before.sum(), x)
    packed = Packed.build(sizes, [e.pairs for e in episodes], device, positions=candidate.detach(), h=fields.h,
                          spacing=fields.spacing, weighted=network.weighted, level_factors=network.level_factors)
    previous = torch.stack([e.history.log_scale for e in episodes])

    def history(name):
        return torch.cat([torch.zeros_like(getattr(e.history, name)) if network.reset_history and e.iteration == 0
                          else getattr(e.history, name) for e in episodes])

    newton = None
    if network.needs_newton_step():
        with torch.no_grad():
            diagonal = sum(split["diagonal"]) if split is not None else \
                gauss_newton_diagonal(candidate.detach(), step, fields)
            newton = gradient / diagonal.clamp_min(1e-12)
    if network.preconditioned:
        signal = -newton
        feats = preconditioned_features(signal, history("last_gradient"), history("last_update"), fields.spacing)
    else:
        signal = gradient
        feats = features(gradient, history("last_gradient"), history("last_update"), previous, packed)
    cells = None
    if network.force_features:
        node, cell = force_inputs(split, step, fields, network.force_features == "full")
        extra, cells = force_features(node, cell, packed)
        feats = torch.cat((feats, extra), -1)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=network.bf16):
        updates, log_scales = network(feats, previous, packed, newton, fields.spacing, cells)
    updates, log_scales = updates.float(), log_scales.float()
    return before.detach(), gradient, signal, updates, log_scales


def stored_log_scales(log_scales, episodes):
    # Like NeDO's clamp_log_scale: cap only the stored scale, never the differentiable step.
    max_log = torch.tensor([math.log(MAX_MOVE * e.params.spacing) for e in episodes], device=log_scales.device)
    return torch.minimum(log_scales.detach(), max_log[:, None])


def learned_iteration(network, episodes, *, train=False, terminal_weight=1.0, work_loss=0.0, diagnostics=None):
    """One learned update for every episode, packed into one graph and one energy evaluation.

    work_loss (training, --terminal-work-loss): adds work_loss * sum_i max(0, r_i . d_i) over the nodes of episodes
    on their last iteration (Astra round 5), with r = grad E(x') a differentiable terminal gradient at the proposed
    x' and d = x' - x_n. diagnostics (dict): filled with the cosine between the base and auxiliary loss gradients
    with respect to x' (terminal nodes).

    Returns (proposals, stored log scales, energies before (B,), energies after (B,) or None,
    history signals, loss); loss is the summed energy after the update when training."""
    device = episodes[0].x.device
    sizes = [e.n for e in episodes]
    fields = episodes[0].node_fields() if len(episodes) == 1 else \
        NodeFields.build([e.params for e in episodes], sizes, device)
    step = pack_step_data(episodes, offsets_of(sizes))
    candidate = torch.cat([e.candidate for e in episodes])
    terminal = [e.iteration == e.budget - 1 for e in episodes]
    if train and terminal_weight != 1.0:   # weight the last iteration of each step: its residual becomes velocity
        network.segment_weight = torch.tensor([terminal_weight if t else 1.0 for t in terminal], device=device)
    with torch.set_grad_enabled(train):
        before, _, signal, updates, log_scales = network_update(network, episodes, candidate, step, fields, sizes)
    network.segment_weight = None
    with torch.set_grad_enabled(train):
        moved = candidate + truncate_moves(updates, fields)
        # The loss sees the unclamped move (soft walls penalize it); only the accepted state is clamped.
        after = packed_energy(moved, step, fields) if train else None
        loss = after.sum() if train else None
        if train and work_loss and any(terminal):
            mask = torch.tensor(terminal, device=device)[fields.segment]
            (residual,) = torch.autograd.grad(after.sum(), moved, create_graph=True)
            work = ((residual * (moved - step.start)).sum(-1).clamp_min(0) * mask).sum()
            if diagnostics is not None:
                base_g, aux_g = (torch.autograd.grad(v, moved, retain_graph=True)[0][mask] for v in (after.sum(), work))
                diagnostics["work_cosine"] = float(torch.nn.functional.cosine_similarity(
                    base_g.flatten(), aux_g.flatten(), dim=0))
                diagnostics["work"] = float(work.detach())
            loss = loss + work_loss * work
        proposal = packed_clamp_box(moved.detach(), fields)
    return (list(proposal.detach().split(sizes)), stored_log_scales(log_scales, episodes), before.detach(),
            None if after is None else after.detach(), list(signal.split(sizes)), loss)


def stored_energy(x, v, pairs, fields):
    """Full stored energy per episode (Astra round 5): kinetic (B,), gravitational (B,), stored potential (B,) and
    mass (B,), all mass-weighted in the energy's units (unit particle mass). The potential is U_density + U_wall +
    U_interface of packed_energy, evaluated with the inertia and viscosity terms switched off (inertial target = x,
    start = x, zero pressure); pairs must hold every pair closer than h at x. Divide by the mass for J/kg."""
    zeros = torch.zeros(len(x), device=x.device)
    potential = packed_energy(x, StepData(x, x, zeros, pairs, torch.zeros(len(pairs), device=x.device)), fields)
    mass = torch.ones_like(zeros) if fields.mass is None else fields.mass
    count = fields.count

    def total(values):
        return values.new_zeros(count).index_add(0, fields.segment, values)

    return (total(0.5 * mass * v.square().sum(-1)), total(GRAVITY * mass * x[:, 1]), potential, total(mass))


def unrolled_step(network, episodes, *, diss_weight=0.0, norm_floor=0.0, terminal_weight=1.0):
    """--unroll-step (Gemini round 5): all K learned iterations of each episode's current time step in one graph,
    differentiable through the chain of iterates (features and history detached; frames detached).

    Per episode: loss = sum_k w_k E(x_k) / E_norm + diss_weight * max(0, H(x_K, v') - H(x_n, v_n)) / E_norm, with
    w = 0.25 for inner iterations and terminal_weight for the last, v' = (x_K - x_n)/dt, H = stored_energy and
    E_norm = max(|E(x_0)|, norm_floor * n) (1 when norm_floor is 0; then NormalizeSegments stays on). The chain
    continues from the box-clamped iterate with a straight-through gradient; E(x_k) sees the unclamped move.
    The episodes end at iteration == budget (the caller finishes the step).
    Returns (loss, energies before (B,), terminal energies (B,), finite flags (B,) list, mean hinge)."""
    device = episodes[0].x.device
    count = len(episodes)
    x = [e.candidate.detach() for e in episodes]
    loss_terms = [None] * count
    first = torch.zeros(count, device=device)
    last = torch.zeros(count, device=device)
    norm = [1.0] * count   # host floats: an in-place write to a tensor read by earlier terms breaks backward
    for k in range(max(e.budget for e in episodes)):
        active = [b for b, e in enumerate(episodes) if e.budget > k]
        group = [episodes[b] for b in active]
        sizes = [e.n for e in group]
        fields = NodeFields.build([e.params for e in group], sizes, device)
        step = pack_step_data(group, offsets_of(sizes))
        candidate = torch.cat([x[b] for b in active])
        before, _, signal, updates, log_scales = network_update(network, group, candidate, step, fields, sizes)
        moved = candidate + truncate_moves(updates, fields)
        energies = packed_energy(moved, step, fields)
        clamped = moved + (packed_clamp_box(moved.detach(), fields) - moved).detach()
        stored = stored_log_scales(log_scales, group)
        for j, (b, e, xb, sig, s) in enumerate(zip(active, group, clamped.split(sizes), signal.split(sizes), stored)):
            if k == 0:
                first[b] = before[j]
                if norm_floor:
                    norm[b] = max(float(before[j].abs()), norm_floor * e.n)
            terminal = k == e.budget - 1
            term = (terminal_weight if terminal else 0.25) * energies[j] / norm[b]
            loss_terms[b] = term if loss_terms[b] is None else loss_terms[b] + term
            if terminal:
                last[b] = energies[j].detach()
            e.history = History(sig.detach(), (xb - x[b]).detach(), s)
            e.accept(xb.detach(), refresh=False)
            x[b] = xb
        refresh_drifted(group)
    hinge_mean = 0.0
    if diss_weight:
        sizes = [e.n for e in episodes]
        offsets = offsets_of(sizes)
        fields = NodeFields.build([e.params for e in episodes], sizes, device)
        x_end = torch.cat(x)
        start = torch.cat([e.x for e in episodes])
        dt = fields.dt[:, None]
        with torch.no_grad():
            start_pairs = torch.cat([build_pairs(e.x, e.params.h) + o for e, o in zip(episodes, offsets)])
            h_before = sum(stored_energy(start, torch.cat([e.v for e in episodes]), start_pairs, fields)[:3])
        end_pairs = torch.cat([e.pairs + o for e, o in zip(episodes, offsets)])
        h_after = sum(stored_energy(x_end, (x_end - start) / dt, end_pairs, fields)[:3])
        hinge = (h_after - h_before).clamp_min(0) / torch.tensor(norm, device=device)
        hinge_mean = float(hinge.detach().mean())
        loss_terms = [t + diss_weight * hinge[b] for b, t in enumerate(loss_terms)]
    loss = torch.stack(loss_terms).sum()
    finite = torch.isfinite(last).tolist()
    return loss, first.detach(), last, finite, hinge_mean


def accept_learned(episodes, proposals, log_scales, gradients):
    for e, p, s, g in zip(episodes, proposals, log_scales, gradients):
        e.history = History(g, p - e.candidate, s)
        e.accept(p, refresh=False)
    refresh_drifted(episodes)


def refresh_drifted(episodes):
    """Rebuild neighbour lists of episodes whose particles drifted past the limit (one host sync)."""
    drift = torch.stack([e.drift() for e in episodes])
    limits = torch.tensor([e.drift_limit() for e in episodes], device=drift.device)
    for e, stale in zip(episodes, (drift > limits).tolist()):
        if stale:
            e.refresh_pairs()


@torch.no_grad()
def learned_step(network, episode, iterations):
    for _ in range(iterations):
        proposals, scales, _, _, grads, _ = learned_iteration(network, [episode])
        accept_learned([episode], proposals, scales, grads)
    episode.finish_step()


# ---------------------------------------------------------------- classical baselines (same energy)

@torch.no_grad()
def jacobi_iteration(episode, alpha):
    """Gauss-Newton-diagonal (Jacobi) preconditioned gradient descent with a fixed relaxation."""
    _, g = episode.energy_and_gradient()
    diag = gauss_newton_diagonal(episode.candidate, episode.step_data(), episode.node_fields())
    fields = episode.node_fields()
    move = truncate_moves(-alpha * g / diag, fields)
    episode.accept(packed_clamp_box(episode.candidate + move, fields))


@torch.no_grad()
def jacobi_step(episode, iterations, alpha):
    for _ in range(iterations):
        jacobi_iteration(episode, alpha)
    episode.finish_step()


def lbfgs_solve(episode, iterations, history_size=20):
    """L-BFGS with strong-Wolfe line search on the same energy (no truncation or clamp).
    Returns per-iteration energies and times; the energy logging is excluded from the timing."""
    x = episode.candidate.detach().clone().requires_grad_(True)
    # max_eval: with max_iter=1 torch defaults max_eval=1, which leaves the strong-Wolfe search max_ls=0 tries, so
    # every step was rejected (t=0) and the "reference" never moved (found by GPT-6.3 Astra, 2026-12-14).
    opt = torch.optim.LBFGS([x], lr=1.0, max_iter=1, max_eval=26, history_size=history_size,
                            line_search_fn="strong_wolfe", tolerance_grad=0.0, tolerance_change=0.0)

    def closure():
        opt.zero_grad()
        e = episode.energy(x)
        e.backward()
        return e

    energies, times, elapsed = [], [], 0.0
    for _ in range(iterations):
        sync()
        start = time.perf_counter()
        opt.step(closure)
        sync()
        elapsed += time.perf_counter() - start
        with torch.no_grad():
            energies.append(float(episode.energy(x)))
        times.append(elapsed)
    return energies, times, x.detach()


# ---------------------------------------------------------------- Position Based Fluids (different model)

def wendland_gradient(d, h):
    """Gradient of the 2D Wendland C2 kernel w.r.t. d = x_i - x_j: -140/(pi h^4) (1 - q)^3 d."""
    q = d.norm(dim=-1) / h
    return (-140.0 / (math.pi * h ** 4) * (1 - q).clamp_min(0) ** 3)[..., None] * d


@torch.no_grad()
def pbf_step(episode, iterations, relaxation):
    """Macklin & Mueller 2013 density constraints (one-sided, Wendland kernel, wall fill), Jacobi-style.
    Its own hard-constraint model, not our energy: compared on density error only."""
    p = episode.params
    fields = episode.node_fields()
    r = 0.5 * p.spacing
    lo = episode.x.new_tensor([r, r])
    hi = episode.x.new_tensor([p.tank_width - r, float("inf")])
    for _ in range(iterations):
        x = episode.candidate
        i, j = episode.pairs[:, 0], episode.pairs[:, 1]
        grad_w = wendland_gradient(x[i] - x[j], p.h) / p.rho0
        constraint = compression(x, episode.pairs, fields).clamp_min(0)
        own = torch.zeros_like(x).index_add(0, i, grad_w).index_add(0, j, -grad_w) + walls_fill_gradient(x, fields)
        sq = grad_w.square().sum(-1)
        norm2 = own.square().sum(-1).index_add(0, i, sq).index_add(0, j, sq)
        lam = -constraint / (norm2 + relaxation)
        coeff = (lam[i] + lam[j])[:, None] * grad_w
        delta = torch.zeros_like(x).index_add(0, i, coeff).index_add(0, j, -coeff)
        delta = delta + lam[:, None] * walls_fill_gradient(x, fields)
        delta = truncate_moves(delta, fields)
        episode.accept(torch.maximum(torch.minimum(x + delta, hi), lo))
    episode.finish_step()


def pbf_relaxation(scene: Scene) -> float:
    """1% of the constraint-gradient norm of an interior particle in the rest lattice."""
    s, h = scene.spacing, scene.h
    params = Params.from_scene(scene)
    reach = int(math.ceil(h / s)) + 1
    coords = torch.arange(-reach, reach + 1, dtype=torch.float64) * s
    gx, gy = torch.meshgrid(coords, coords, indexing="ij")
    d = torch.stack((gx.flatten(), gy.flatten()), 1)
    grad = wendland_gradient(d, h) / params.rho0
    return 0.01 * float(grad.square().sum())


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
