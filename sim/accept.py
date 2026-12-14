"""Energy-stable acceptance of a time step (Astra round 5, Version C: position-consistent acceptance).

Any stepper (learned iterations, optional Jacobi finish) leaves a candidate x' in episode.candidate. Before
finish_step commits it, the acceptance checks the full stored energy

    H(x, v) = sum_i m_i (|v_i|^2 / 2 + g y_i) + U_density(x) + U_walls(x) + U_interface(x)

(solver.stored_energy: the potential terms of packed_energy, without the inertia and viscosity terms) at the
position-consistent velocity v' = (x' - x_n) / dt, and accepts x' when H(x', v') <= H_n + W_ext + eps * M.
Otherwise it reduces the step, always keeping v = (x - x_n) / dt (positions and velocities never disagree):

  repair  (optional) R classical Jacobi iterations on the candidate, then re-check; the lower-H of the two is kept.
  global  (a) x(alpha) = x_n + alpha (x' - x_n) for alpha in 0.75, 0.5, 0.25, 0, all four evaluated in one packed
          energy call; the largest feasible alpha is taken. alpha = 0 (x = x_n, v = 0, H = U(x_n) <= H_n) is always
          feasible for an unforced scene; reaching it counts as a fallback (a quality failure).
  local   (b) a per-particle alpha_i, bilinearly interpolated from alpha nodes on a coarse grid (cells of 4
          spacings, at x_n). Each pass (at most 3) ranks the nodes by the energy rise of the particles they carry,
          lowers alpha on the highest-ranked nodes until their rise covers the excess (alpha <= 0.5, 0.25, 0 in
          passes 1, 2, 3), and re-checks the total H; the lowest-H configuration so far is kept. Still over budget after 3 passes: the global backtrack (a) is
          applied to the local result and counted as a local fallback.

The per-particle rise used only for ranking is m(|v|^2/2 + g y) + k/2 max(C, 0)^2 (walls and interface left out of
the ranking); every accept/reject decision uses the full total H.

GPU: no per-particle host syncs. One scalar sync per check (candidate, repair, each local pass); the backtrack
evaluates all alphas at once and selects on the device. Fresh neighbour lists (build_pairs, r < h) are built for
every backtracked configuration; the candidate itself uses the episode's Verlet list (valid within drift limits).
"""

import torch

from fluid import GRAVITY, NodeFields, build_pairs, compression
from solver import jacobi_iteration, stored_energy

ALPHAS = (0.75, 0.5, 0.25, 0.0)
LOCAL_LEVELS = (0.5, 0.25, 0.0)   # alpha cap of the selected nodes in local passes 1, 2, 3
CELL = 4.0                         # local cell size in spacings
TOLERANCE = 1e-5                   # eps, J/kg: float32 round-off allowance on H
JACOBI_ALPHA = 0.1                 # sweep.JACOBI_ALPHA (the only stable relaxation, DEVLOG)
HEIGHT_BOUND = 2.5                 # local grid height in metres; particles above share the top row


class EnergyAcceptance:
    """Accept / backtrack one episode's candidate so H never rises by more than the external work.

    mode: "global" (a) or "local" (b); repair: Jacobi iterations tried first (0 = none).
    Usage per step: (stepper iterations) -> acceptance(ep) -> ep.finish_step() -> acceptance.committed(ep).
    Call invalidate() after anything else changes x or v between steps (pokes, recycling, an obstacle pose update):
    H_n is then re-evaluated on the changed state, which books the external work of that change into the budget
    (W_q = U(x_n, q_{n+1}) - U(x_n, q_n) for a moving obstacle). external_work (J, unit particle mass) is added to the
    next budget for work booked by other means."""

    def __init__(self, episode, mode="global", repair=0, cell=CELL, tolerance=TOLERANCE):
        if mode not in ("global", "local"):
            raise ValueError(f"unknown acceptance mode {mode!r}")
        self.mode, self.repair, self.cell, self.tolerance = mode, repair, cell, tolerance
        self.device = episode.x.device
        self._fields = {}
        self._h_n = None           # H of the accepted state (sum, unit particle mass), a device scalar
        self._accepted = None      # H of the candidate this step accepted
        self.external_work = 0.0
        p = episode.params
        self.cell_size = cell * p.spacing
        self.nx = int(p.tank_width / self.cell_size) + 2
        self.ny = int(HEIGHT_BOUND / self.cell_size) + 2
        self.totals = {k: 0.0 for k in ("removed_repair", "removed_global", "removed_local", "injected")}
        self.counts = {k: 0 for k in ("steps", "rejected", "repaired", "local_ok", "local_fallback", "partial",
                                      "fallback", "infeasible", "evals")}

    # ------------------------------------------------------------------ energy
    def fields(self, episode, copies):
        """NodeFields for `copies` packed copies of the episode (cached; the stiffness never changes mid-run)."""
        if copies not in self._fields:
            self._fields[copies] = episode.node_fields() if copies == 1 else \
                NodeFields.build([episode.params] * copies, [episode.n] * copies, self.device)
        return self._fields[copies]

    def energy(self, episode, xs, pairs=None):
        """H (B,) of B position sets (list of (N, 2)) at v = (x - x_n) / dt; fresh pairs unless given (B = 1)."""
        self.counts["evals"] += len(xs)
        n, dt = episode.n, episode.params.dt
        if pairs is None:
            pairs = torch.cat([build_pairs(x, episode.params.h) + b * n for b, x in enumerate(xs)])
        x = torch.cat(xs)
        v = (x - episode.x.repeat(len(xs), 1)) / dt
        fields = self.fields(episode, len(xs))
        rows = episode.node_fields().obstacles
        if rows is not None and len(xs) > 1:   # current (possibly moved) obstacle pose for every packed copy
            fields.obstacles = torch.cat([torch.cat((rows[:, :6], torch.full_like(rows[:, 6:], float(b))), 1)
                                          for b in range(len(xs))])
        kin, grav, pot, _ = stored_energy(x, v, pairs, fields)
        return kin + grav + pot

    def state_energy(self, episode):
        """H of the accepted state (stored x_n, v_n)."""
        if self._h_n is None:
            kin, grav, pot, _ = stored_energy(episode.x, episode.v, build_pairs(episode.x, episode.params.h),
                                              self.fields(episode, 1))
            self._h_n = (kin + grav + pot)[0]
        return self._h_n

    def node_energy(self, episode, x, v):
        """Per-particle ranking energy m(|v|^2/2 + g y) + k/2 max(C, 0)^2 (N,)."""
        f = self.fields(episode, 1)
        m = torch.ones(episode.n, device=self.device) if f.mass is None else f.mass
        c = compression(x, build_pairs(x, episode.params.h), f)
        return m * (0.5 * v.square().sum(1) + GRAVITY * x[:, 1]) + 0.5 * f.k * c.clamp_min(0).square()

    def invalidate(self):
        self._h_n = None

    def committed(self, episode):
        """After finish_step: the accepted H is the next step's H_n (v = (x - x_n)/dt holds exactly)."""
        self._h_n = self._accepted

    # ------------------------------------------------------------------ acceptance
    @torch.no_grad()
    def __call__(self, episode):
        """Replace episode.candidate by an energy-feasible one. Returns the accepted H (device scalar)."""
        self.counts["steps"] += 1
        mass = float(episode.n) if episode.node_fields().mass is None else float(episode.node_fields().mass.sum())
        budget = self.state_energy(episode) + self.external_work + self.tolerance * mass
        self.external_work = 0.0
        candidate = episode.candidate
        h = self.energy(episode, [candidate], episode.pairs)[0]   # Verlet list is valid at the candidate
        excess = float(h - budget)                               # sync 1
        self.totals["injected"] += max(excess, 0.0) / mass
        if excess <= 0:
            return self._accept(episode, candidate, h)
        self.counts["rejected"] += 1
        if self.repair:
            for _ in range(self.repair):
                jacobi_iteration(episode, JACOBI_ALPHA)
            h_repair = self.energy(episode, [episode.candidate], episode.pairs)[0]
            gain = float(h - h_repair)                           # sync 2
            if gain > 0:
                self.totals["removed_repair"] += gain / mass
                candidate, h = episode.candidate, h_repair
                if float(h - budget) <= 0:
                    self.counts["repaired"] += 1
                    return self._accept(episode, candidate, h)
            # repair did not lower H: keep the original candidate
        if self.mode == "local":
            local, h_local = self.local(episode, candidate, h, budget)
            self.totals["removed_local"] += float(h - h_local) / mass
            if float(h_local - budget) <= 0:
                self.counts["local_ok"] += 1
                return self._accept(episode, local, h_local)
            self.counts["local_fallback"] += 1
            candidate, h = local, h_local
        x, h_new = self.backtrack(episode, candidate, budget)
        self.totals["removed_global"] += float(h - h_new) / mass
        return self._accept(episode, x, h_new)

    def _accept(self, episode, x, h):
        episode.candidate = x
        self._accepted = h
        return h

    def backtrack(self, episode, candidate, budget):
        """(a): largest alpha in ALPHAS with H <= budget, selected on the device."""
        x_n = episode.x
        d = candidate - x_n
        xs = [x_n + a * d for a in ALPHAS]
        hs = self.energy(episode, xs)
        feasible = hs <= budget
        index = torch.where(feasible.any(), feasible.to(torch.int64).argmax(), torch.tensor(len(ALPHAS) - 1,
                                                                                         device=self.device))
        alpha = torch.tensor(ALPHAS, device=self.device)[index]
        i = int(index)                                            # sync: the counters need it
        if not bool(feasible[-1]):
            self.counts["infeasible"] += 1
        if ALPHAS[i] == 0.0:
            self.counts["fallback"] += 1
        else:
            self.counts["partial"] += 1
        return x_n + alpha * d, hs[index]

    def local(self, episode, candidate, h, budget):
        """(b): per-cell alphas, at most len(LOCAL_LEVELS) passes. Returns (positions, H)."""
        x_n, v_n, dt = episode.x, episode.v, episode.params.dt
        d = candidate - x_n
        # bilinear weights of each particle on the cell-centre nodes (fixed at x_n for the whole step)
        u = (x_n / self.cell_size - 0.5)
        i0 = u[:, 0].floor().clamp(0, self.nx - 2)
        j0 = u[:, 1].floor().clamp(0, self.ny - 2)
        fu = (u[:, 0] - i0).clamp(0, 1)
        fv = (u[:, 1] - j0).clamp(0, 1)
        i0, j0 = i0.long(), j0.long()
        nodes = torch.stack([i0 * self.ny + j0, (i0 + 1) * self.ny + j0, i0 * self.ny + j0 + 1,
                             (i0 + 1) * self.ny + j0 + 1], 1)                       # (N, 4)
        weights = torch.stack([(1 - fu) * (1 - fv), fu * (1 - fv), (1 - fu) * fv, fu * fv], 1)
        count = self.nx * self.ny
        alpha_nodes = torch.ones(count, device=self.device)
        e_n = self.node_energy(episode, x_n, v_n)
        x, h_x = candidate, h
        best, h_best = candidate, h
        for level in LOCAL_LEVELS:
            excess = h_x - budget
            rise = self.node_energy(episode, x, (x - x_n) / dt) - e_n
            score = torch.zeros(count, device=self.device).index_add_(0, nodes.flatten(),
                                                                       (weights * rise[:, None]).flatten())
            score = torch.where(alpha_nodes > level, score, torch.zeros_like(score))   # already at this cap
            order = score.argsort(descending=True)
            ranked = score[order]
            covered_before = ranked.clamp_min(0).cumsum(0) - ranked.clamp_min(0)
            pick = torch.zeros(count, dtype=torch.bool, device=self.device)
            pick[order] = (ranked > 0) & (covered_before < excess)
            alpha_nodes = torch.where(pick, alpha_nodes.clamp_max(level), alpha_nodes)
            alpha = (alpha_nodes[nodes] * weights).sum(1)
            x = x_n + alpha[:, None] * d
            h_x = self.energy(episode, [x])[0]
            better = h_x < h_best
            best, h_best = torch.where(better, x, best), torch.where(better, h_x, h_best)
            if float(h_best - budget) <= 0:                      # one sync per pass
                break
        return best, h_best

    def summary(self):
        """Counters plus the energy (J/kg) removed by each mechanism over the run."""
        return {**{k: round(v, 5) for k, v in self.totals.items()}, **self.counts}
