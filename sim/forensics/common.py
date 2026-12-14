"""Shared helpers for the energy-injection forensics (2026-12-14): scenes, cached states, an instrumented learned
iteration that exposes the network's internals and supports ablations/patches, and the exact per-frame energy
identity of implicit Euler.

Energy identity (unit masses, sums over particles). With d = x' - x_n, v' = d/dt, r = grad Phi(x'):
    sum r.d = dKE + dPE_grav + 1/2 sum |v' - v_n|^2 + grad U(x').d + grad V(x').d
so  dH = W_res - D_num - D_visc - Gap,  W_res = sum r.d,  D_num = 1/2 sum |v' - v_n|^2,
    D_visc = grad V.d (= 2 V >= 0),  Gap = grad U(x').d - (U(x') - U(x_n)),
where H = KE + PE_grav + U (U = density + wall penalty). An exact solve has r = 0 and only dissipates.
"""

import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim"))

import torch  # noqa: E402

from bench import load_network  # noqa: E402
from exact import exact_solve  # noqa: E402
from fluid import (  # noqa: E402
    GRAVITY, Scene, StepData, build_pairs, gauss_newton_diagonal, packed_clamp_box, packed_energy, truncate_moves,
)
from optimizer import MIN_LOG_SCALE, History, Packed, features, segment_sum  # noqa: E402
from solver import Episode, jacobi_iteration, refresh_drifted, stored_energy, stored_log_scales  # noqa: E402
from sweep import JACOBI_ALPHA, scene_at  # noqa: E402

OUT = ROOT / "results" / "forensics"
WEIGHTS = {"e5-b3-long": ROOT / "runs/fleet/e5-b3-long/weights.pt", "c3-2lvl": ROOT / "runs/fleet/c3-2lvl/weights.pt"}
HZ = 60
DEVICE = torch.device("cpu" if os.environ.get("FORENSICS_CPU") or not torch.cuda.is_available() else "cuda")
if DEVICE.type == "cpu":
    torch.set_num_threads(int(os.environ.get("FORENSICS_THREADS", "4")))


def pool_scene():
    """1,800-particle still pool (120 x 15 lattice, 1.6 m tank, 60 Hz, physical stiffness as energy_bench)."""
    return scene_at(Scene(tank_width=1.6, blocks=[(0.0, 0.0, 1.6, 0.2, 0.0, 0.0)], spacing=0.0133, jitter=0.01), HZ)


def dam_scene():
    from bench import SCENES
    return scene_at(SCENES["dambreak"], HZ)   # 30 x 60 = 1,800 particles


def network(name):
    return load_network(str(WEIGHTS[name]), DEVICE)


def mechanical(ep):
    """Owner's metric: mean |v|^2/2 + g mean(y) (J/kg)."""
    return float(0.5 * ep.v.square().sum(1).mean() + GRAVITY * ep.x[:, 1].mean())


def full_energy(ep, x=None, v=None):
    """(KE, PE_grav, U) sums at (x, v) (default the accepted state)."""
    x = ep.x if x is None else x
    v = ep.v if v is None else v
    ke, pe, u, _ = stored_energy(x, v, build_pairs(x, ep.params.h), ep.node_fields())
    return float(ke), float(pe), float(u)


class StaticEpisode(Episode):
    """Episode whose 'step energy' is the static potential G(x) = U(x) + g sum y (no inertia, no viscosity), so
    exact_solve finds a static equilibrium of the stored potential (the GN diagonal still includes 1/dt^2, which
    only regularises the preconditioner)."""

    def energy(self, x=None):
        x = self.candidate if x is None else x
        zeros = torch.zeros(self.n, device=x.device)
        step = StepData(x, x, zeros, self.pairs, torch.zeros(len(self.pairs), device=x.device))
        return packed_energy(x, step, self.node_fields())[0] + GRAVITY * x[:, 1].sum()


@torch.no_grad()
def relaxed_pool(cache=OUT / "state_relaxed.pt"):
    """Static equilibrium of the pool: one long preconditioned L-BFGS minimisation of G = U + g sum y (exact.py
    solver, 3 rounds of 3,000 iterations), cached. Reports the implicit-Euler step residual at the result."""
    scene = pool_scene()
    ep = Episode(scene, DEVICE, generator=torch.Generator().manual_seed(0))
    if cache.exists():
        s = torch.load(cache, map_location=DEVICE)
        ep.x, ep.v, ep.previous_v = s["x"].clone(), torch.zeros_like(s["x"]), torch.zeros_like(s["x"])
        ep.prepare_step()
        return ep
    static = StaticEpisode(scene, DEVICE, generator=torch.Generator().manual_seed(0))
    for round_ in range(3):
        energies, x = exact_solve(static, 3000, relative_tolerance=1e-9)
        static.candidate = packed_clamp_box(x, static.node_fields())
        print(f"relax round {round_}: {len(energies)} iterations, G {energies[0]:.6f} -> {energies[-1]:.6f}", flush=True)
    ep.x = static.candidate.clone()
    ep.v.zero_()
    ep.previous_v.zero_()
    ep.prepare_step()
    _, g = ep.energy_and_gradient()
    print(f"relaxed: step residual rms {float(g.square().sum(1).mean().sqrt()):.3f} m/s^2, max "
          f"{float(g.norm(dim=1).max()):.3f}", flush=True)
    torch.save({"x": ep.x}, cache)
    return ep


def copy_state(ep, history=True):
    new = Episode(ep.scene, DEVICE)
    new.x, new.v, new.previous_v = ep.x.clone(), ep.v.clone(), ep.previous_v.clone()
    if history:
        h = ep.history
        new.history = History(h.last_gradient.clone(), h.last_update.clone(), h.log_scale.clone())
    new.prepare_step()
    return new


# ------------------------------------------------------------------ instrumented network

FEATURE_GROUPS = {"g": slice(0, 2), "g_prev": slice(2, 4), "dx_prev": slice(4, 6)}


@torch.no_grad()
def forward_parts(net, feats, previous_log_scale, packed: Packed, ablate=()):
    """LearnedOptimizer.forward (non-preconditioned, no gate) split into parts. ablate: 'fine_msg' (drop the
    neighbour-mean term of the fine block), 'level0'/'level1' (drop that coarse level's add-back), 'post_msg',
    'controller' (log scale held: controller = 0)."""
    count = len(packed.lengths)
    hidden = net.input_encoder(feats)
    for block in net.blocks:
        message = block.projection(packed.graph.mean(block.norm1(hidden)))
        hidden = hidden + (0 if "fine_msg" in ablate else message)
        hidden = hidden + block.mlp(block.norm2(hidden))
    adds = []
    for i, (module, level) in enumerate(zip(net.levels, packed.levels)):
        coarse = level.pool(hidden)
        for b in module.blocks:
            coarse = b(coarse, level.graph)
        add = module.back(coarse)[level.cluster]
        adds.append(add)
        if f"level{i}" not in ablate:
            hidden = hidden + add
    if net.post is not None:
        b = net.post
        message = b.projection(packed.graph.mean(b.norm1(hidden)))
        hidden = hidden + (0 if "post_msg" in ablate else message)
        hidden = hidden + b.mlp(b.norm2(hidden))
    hidden = net.output_norm(hidden)
    head_in = net.direction_head[1](net.direction_head[0](hidden))
    last = net.direction_head[2]
    head_wh = head_in @ last.weight.T
    pre = head_wh + last.bias
    direction = torch.tanh(pre)
    pooled = segment_sum(hidden, packed.segment, count) / packed.lengths[:, None]
    scale_in = net.scale_head[1](net.scale_head[0](pooled))
    spre = net.scale_head[2](scale_in)
    controller = 2.0 * torch.tanh(spre / 2.0) - 1.0
    if "controller" in ablate:
        controller = torch.zeros_like(controller)
    log_scale = (previous_log_scale + controller).clamp_min(MIN_LOG_SCALE)
    update = log_scale.exp()[packed.segment] * direction
    return {"update": update, "direction": direction, "pre": pre, "head_wh": head_wh, "head_bias": last.bias,
            "controller": controller, "scale_pre": spre, "log_scale": log_scale, "level_adds": adds,
            "hidden": hidden}


def iteration_inputs(net, ep):
    """Energy, gradient, packed graph, GN diagonal and features at the current candidate."""
    fields = ep.node_fields()
    step = ep.step_data()
    with torch.enable_grad():
        x = ep.candidate.detach().requires_grad_(True)
        phi = packed_energy(x, step, fields)
        (g,) = torch.autograd.grad(phi.sum(), x)
    packed = Packed.build([ep.n], [ep.pairs], DEVICE, positions=ep.candidate, h=fields.h, spacing=fields.spacing,
                          weighted=net.weighted, level_factors=net.level_factors)
    diag = gauss_newton_diagonal(ep.candidate, step, fields).clamp_min(1e-12)
    prev = ep.history.log_scale[None]
    return {"phi": float(phi), "g": g, "packed": packed, "diag": diag, "prev": prev, "fields": fields}


def make_features(g, last_g, last_u, prev, packed):
    return features(g, last_g, last_u, prev, packed)


@torch.no_grad()
def learned_iteration_x(net, ep, ablate=(), feature_edit=None, patch=None, record=None):
    """One learned iteration on one episode, identical to solver.learned_iteration + accept_learned when ablate,
    feature_edit and patch are empty. feature_edit(feats, inputs) -> feats; patch(update, inputs, parts) -> update.
    Appends a dict of diagnostics to record (list) if given."""
    inp = iteration_inputs(net, ep)
    feats = make_features(inp["g"], ep.history.last_gradient, ep.history.last_update, inp["prev"], inp["packed"])
    if feature_edit is not None:
        feats = feature_edit(feats, inp)
    parts = forward_parts(net, feats, inp["prev"], inp["packed"], ablate)
    update = parts["update"] if patch is None else patch(parts["update"], inp, parts)
    fields = inp["fields"]
    moved = ep.candidate + truncate_moves(update, fields)
    proposal = packed_clamp_box(moved, fields)
    stored = stored_log_scales(parts["log_scale"], [ep])[0]
    if record is not None:
        newton = -inp["g"] / inp["diag"]
        record.append({"phi_before": inp["phi"], "g": inp["g"], "newton": newton, "update": update,
                       "parts": parts, "feats": feats, "prev_log_scale": inp["prev"][0].clone(),
                       "candidate": ep.candidate.clone(), "proposal": proposal})
    ep.history = History(inp["g"], proposal - ep.candidate, stored)
    ep.accept(proposal, refresh=False)
    refresh_drifted([ep])
    return proposal


def phi_of(ep, x=None):
    return float(packed_energy(ep.candidate if x is None else x, ep.step_data(), ep.node_fields()))


def residual(ep):
    _, g = ep.energy_and_gradient()
    return g


@torch.no_grad()
def frame(net, ep, k=5, jacobi=1, ablate=(), feature_edit=None, patch=None, account=False, record=None):
    """One time step: k learned iterations, `jacobi` Jacobi finishes, finish_step. With account=True returns the
    energy identity terms (sums, J per unit mass) and per-particle residual work."""
    x_n, v_n = ep.x.clone(), ep.v.clone()
    phis = [phi_of(ep)]
    guess = ep.candidate.clone()
    steps = []
    for _ in range(k):
        before = ep.candidate.clone()
        learned_iteration_x(net, ep, ablate, feature_edit, patch, record)
        steps.append(ep.candidate - before)
        phis.append(phi_of(ep))
    for _ in range(jacobi):
        before = ep.candidate.clone()
        jacobi_iteration(ep, JACOBI_ALPHA)
        steps.append(ep.candidate - before)
        phis.append(phi_of(ep))
    out = None
    if account:
        fields = ep.node_fields()
        step = ep.step_data()
        x1 = ep.candidate.clone()
        r = residual(ep)
        d = x1 - x_n
        dt = ep.params.dt
        v1 = d / dt
        ke0, pe0, u0 = full_energy(ep, x_n, v_n)
        ke1, pe1, u1 = full_energy(ep, x1, v1)
        inertia_grad = (x1 - step.inertial) / dt ** 2
        # grad V . d: viscosity is linear in its gradient (quadratic form): grad V(x').d = 2 V(x')
        visc = 0.0
        if ep.params.viscosity:
            i, j = step.pairs[:, 0], step.pairs[:, 1]
            visc = float((ep.params.viscosity / dt * step.pair_weight * (d[i] - d[j]).square().sum(-1)).sum())
        grad_u = r - inertia_grad   # (viscosity gradient folded in; removed below through visc)
        work_i = (r * d).sum(1)
        out = {
            "dH": (ke1 + pe1 + u1) - (ke0 + pe0 + u0), "dKE": ke1 - ke0, "dPE": pe1 - pe0, "dU": u1 - u0,
            "W_res": float(work_i.sum()), "D_num": float(0.5 * (v1 - v_n).square().sum()), "D_visc": visc,
            "Gap": float((grad_u * d).sum()) - visc - (u1 - u0),
            "phis": phis, "work_i": work_i, "dnum_i": 0.5 * (v1 - v_n).square().sum(1),
            "work_steps": [float((r * s).sum()) for s in steps], "work_guess": float((r * (guess - x_n)).sum()),
            "x": x1, "r": r, "d": d, "n": ep.n,
        }
    ep.finish_step()
    return out
