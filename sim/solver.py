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
    initial_guess, inertial_target, packed_clamp_box, packed_energy, pair_weights, truncate_moves,
    walls_fill_gradient,
)
from optimizer import History, Packed, features, preconditioned_features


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


def network_update(network, episodes, candidate, step, fields, sizes):
    """Energies before (B,), the detached gradient, and the network's update (N, D) at `candidate`.

    Returns (before, gradient, history signal, updates, log scales): the history signal is what the next iteration
    sees as its previous gradient (the gradient, or the Newton step p = -D^-1 g for the preconditioned head).
    With network.reset_history the previous gradient/update are zeroed at the first iteration of every time step
    (only this function reads the history, so this equals zeroing them in Episode.prepare_step, for every caller)."""
    device = candidate.device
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
            newton = gradient / gauss_newton_diagonal(candidate.detach(), step, fields).clamp_min(1e-12)
    if network.preconditioned:
        signal = -newton
        feats = preconditioned_features(signal, history("last_gradient"), history("last_update"), fields.spacing)
    else:
        signal = gradient
        feats = features(gradient, history("last_gradient"), history("last_update"), previous, packed)
    updates, log_scales = network(feats, previous, packed, newton, fields.spacing)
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
    norm = torch.ones(count, device=device)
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
                    norm[b] = torch.clamp_min(before[j].abs(), norm_floor * e.n)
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
        hinge = (h_after - h_before).clamp_min(0) / norm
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
