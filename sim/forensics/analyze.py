"""Mechanistic forensics of the learned optimizer's energy injection (needs forensics/states.py first).

States (1,800-particle pool, 60 Hz, K = 5 learned + 1 Jacobi):
  rest_fresh  : relaxed pool, fresh history (log_scale = log 1e-4, zero last g / dx)
  rest_pinned : relaxed pool with the history the network converges to when asked to step the still pool again and
                again (20 steps, x and v put back to rest after each; the history is kept)
  churn       : the pool after 3 s of the learned stepper (states.py)

Sections (--sections, comma-separated): weights, ablate, energy, scale, objective, dam.
Writes results/forensics/analysis_<model>.json and PNGs.
"""

import argparse
import json
import math

import numpy as np
import torch

from common import (
    DEVICE, FEATURE_GROUPS, GRAVITY, OUT, copy_state, forward_parts, frame, full_energy, iteration_inputs,
    learned_iteration_x, make_features, mechanical, network, relaxed_pool, dam_scene,
)
from exact import exact_solve
from fluid import StepData, build_pairs, packed_clamp_box, packed_energy, pair_weights
from optimizer import features
from solver import Episode, History, stored_energy
import plots


# ------------------------------------------------------------------ states

def load_churn(rest, name):
    s = torch.load(OUT / f"state_churn_{name}.pt", map_location=DEVICE)
    ep = copy_state(rest, history=False)
    ep.x, ep.v, ep.previous_v = s["x"].clone(), s["v"].clone(), s["previous_v"].clone()
    ep.history = History(s["last_gradient"].clone(), s["last_update"].clone(), s["log_scale"].clone())
    ep.prepare_step()
    return ep


def pin_to_rest(net, rest, frames=20):
    ep = copy_state(rest, history=False)
    injected = []
    for _ in range(frames):
        e0 = mechanical(ep)
        frame(net, ep, 5, 1)
        injected.append(mechanical(ep) - e0)
        ep.x, ep.v, ep.previous_v = rest.x.clone(), torch.zeros_like(rest.x), torch.zeros_like(rest.x)
        ep.prepare_step()
    return ep, injected


def states_for(net, name):
    rest = relaxed_pool()
    pinned, injected = pin_to_rest(net, rest)
    return {"rest_fresh": copy_state(rest, history=False), "rest_pinned": pinned, "churn": load_churn(rest, name)}, \
        injected


# ------------------------------------------------------------------ helpers

def phi_at(ep, x):
    """Phi of the current step at x with a fresh complete pair list."""
    pairs = build_pairs(x, ep.params.search_radius)
    step = StepData(ep.inertial, ep.x, torch.zeros(ep.n, device=DEVICE), pairs,
                    pair_weights(ep.x, pairs, ep.params.h))
    return float(packed_energy(x, step, ep.node_fields()))


def h_after(ep, x):
    """(H, E_mech) per particle if the step were finished at x (from the episode's x_n)."""
    v = (x - ep.x) / ep.params.dt
    ke, pe, u = full_energy(ep, x, v)
    return (ke + pe + u) / ep.n, (ke + pe) / ep.n


def h_now(ep):
    ke, pe, u = full_energy(ep)
    return (ke + pe + u) / ep.n, (ke + pe) / ep.n


def efin_grad(ep, x):
    """grad_x of H after finishing at x: (x - x_n)/dt^2 + g y_hat + grad U(x)."""
    with torch.enable_grad():
        xg = x.detach().requires_grad_(True)
        v = (xg - ep.x) / ep.params.dt
        ke, pe, u, _ = stored_energy(xg, v, build_pairs(x, ep.params.h), ep.node_fields())
        (g,) = torch.autograd.grad((ke + pe + u).sum(), xg)
    return g


def grad_phi(ep, x):
    pairs = build_pairs(x, ep.params.search_radius)
    step = StepData(ep.inertial, ep.x, torch.zeros(ep.n, device=DEVICE), pairs, pair_weights(ep.x, pairs, ep.params.h))
    with torch.enable_grad():
        xg = x.detach().requires_grad_(True)
        (g,) = torch.autograd.grad(packed_energy(xg, step, ep.node_fields()).sum(), xg)
    return g


def cos(a, b):
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-30))


def exact_counterfactual(ep):
    """x* for the episode's current step (exact solve from the same first guess), on a copy."""
    c = copy_state(ep)
    c.candidate = ep.candidate.clone()
    c.refresh_pairs()
    energies, x = exact_solve(c, 1500)
    x = packed_clamp_box(x, c.node_fields())
    exact_counterfactual.residual_rms = float(grad_phi(ep, x).square().sum(1).mean().sqrt())
    return x


# ------------------------------------------------------------------ sections

def section_weights(net, name, states):
    out = {"params": {}}
    for key, p in net.state_dict().items():
        entry = {"shape": list(p.shape), "fro": round(float(p.norm()), 4)}
        if p.dim() == 2:
            entry["spectral"] = round(float(torch.linalg.matrix_norm(p.float(), 2)), 4)
        out["params"][key] = entry
    head = net.direction_head[2]
    out["direction_head_bias"] = head.bias.tolist()
    out["scale_head_bias"] = net.scale_head[2].bias.tolist()
    # constant output: all features zero -> every node identical
    feats0 = torch.zeros(10, 6, device=DEVICE)
    from optimizer import Packed
    pairs = torch.zeros(0, 2, dtype=torch.int64, device=DEVICE)
    x = torch.stack((torch.arange(10.0, device=DEVICE), torch.zeros(10, device=DEVICE)), 1)
    h = torch.full((10,), 0.5, device=DEVICE)
    packed = Packed.build([10], [pairs], DEVICE, positions=x, h=h, spacing=torch.full((10,), 1.0, device=DEVICE),
                          weighted=net.weighted, level_factors=net.level_factors)
    parts = forward_parts(net, feats0, torch.zeros(1, 2, device=DEVICE), packed)
    out["zero_input"] = {"direction": parts["direction"][0].tolist(), "pre_tanh": parts["pre"][0].tolist(),
                         "controller": parts["controller"][0].tolist(),
                         "note": "features all 0: every node emits this direction; log_scale += controller per iteration"}
    per_state = {}
    for sname, ep in states.items():
        e = copy_state(ep)
        inp = iteration_inputs(net, e)
        feats = make_features(inp["g"], e.history.last_gradient, e.history.last_update, inp["prev"], inp["packed"])
        p = forward_parts(net, feats, inp["prev"], inp["packed"])
        d = p["direction"]
        per_state[sname] = {
            "feature_rms": {k: float(feats[:, s].square().mean().sqrt()) for k, s in FEATURE_GROUPS.items()},
            "feature_abs_max": {k: float(feats[:, s].abs().max()) for k, s in FEATURE_GROUPS.items()},
            "head_bias_abs": [abs(v) for v in head.bias.tolist()],
            "head_Wa_rms": p["head_wh"].square().mean(0).sqrt().tolist(),
            "head_Wa_mean": p["head_wh"].mean(0).tolist(),
            "direction_mean": d.mean(0).tolist(), "direction_rms": d.square().mean(0).sqrt().tolist(),
            "direction_saturated_frac": float((d.abs() > 0.95).float().mean()),
            "controller": p["controller"][0].tolist(), "prev_log_scale": inp["prev"][0].tolist(),
            "scale_over_spacing": (p["log_scale"][0].exp() / e.params.spacing).tolist(),
            "level_add_rms": [float(a.square().mean().sqrt()) for a in p["level_adds"]],
            "hidden_rms": float(p["hidden"].square().mean().sqrt()),
        }
    out["states"] = per_state
    trace = json.loads((OUT / f"trace_{name}.json").read_text())
    ls = np.array(trace["log_scale"])        # (frames, K, 2)
    ctl = np.array(trace["controller"])
    s = 0.0133
    out["log_scale_trace"] = {
        "first_frame_scale_over_spacing": (np.exp(ls[0]) / s).round(4).tolist(),
        "last60_mean_by_iteration_over_spacing": (np.exp(ls[-60:]).mean(0) / s).round(4).tolist(),
        "last60_controller_mean_by_iteration": ctl[-60:].mean(0).round(3).tolist(),
        "frame_to_frame_std_log": ls[-60:].std(0).round(3).tolist(),
        "cap_over_spacing": 0.5,
    }
    xs = np.arange(ls.shape[0] * ls.shape[1]) / ls.shape[1] / 60
    plots.lines(OUT / f"log_scale_{name}.png", f"{name}: step scale exp(log_scale)/spacing per iteration, 3 s churn run",
                [("x axis", xs, np.log10(np.exp(ls[:, :, 0].ravel()) / s)),
                 ("y axis", xs, np.log10(np.exp(ls[:, :, 1].ravel()) / s))], "time (s)", "log10 scale/spacing")
    plots.lines(OUT / f"energy_trace_{name}.png", f"{name}: E = mean|v|^2/2 + g mean y, relaxed pool, K5+J1",
                [("E (J/kg)", np.arange(len(trace["E"])) / 60, trace["E"]),
                 ("rms v (m/s)", np.arange(len(trace["rms_v"])) / 60, trace["rms_v"])], "time (s)", "")
    return out


VARIANTS = {
    "none": ((), None),
    "zero_g": ((), "zero_g"), "zero_g_prev": ((), "zero_g_prev"), "zero_dx_prev": ((), "zero_dx_prev"),
    "zero_history": ((), "zero_history"), "rest_history": ((), "rest_history"),
    "no_level0": (("level0",), None), "no_level1": (("level1",), None), "no_levels": (("level0", "level1"), None),
    "no_fine_msg": (("fine_msg",), None), "no_post_msg": (("post_msg",), None),
    "no_messages": (("fine_msg", "post_msg", "level0", "level1"), None),
    "hold_scale": (("controller",), None),
    "g0_real_history": ((), "g0_real"), "g0_zero_history": ((), "g0_zero"), "g0_history_rms_prev": ((), "g0_prevrms"),
}


def feature_editor(kind):
    if kind is None:
        return None

    def edit(feats, inp):
        f = feats.clone()
        if kind == "zero_g":
            f[:, 0:2] = 0
        elif kind == "zero_g_prev":
            f[:, 2:4] = 0
        elif kind == "zero_dx_prev":
            f[:, 4:6] = 0
        elif kind == "zero_history":
            f[:, 2:6] = 0
        elif kind == "rest_history":      # as if the previous iteration saw this gradient and did not move
            f[:, 2:4] = f[:, 0:2]
            f[:, 4:6] = 0
        elif kind == "g0_zero":
            f[:] = 0
        elif kind in ("g0_real", "g0_prevrms"):
            ep = edit.ep
            zero = torch.zeros_like(inp["g"])
            if kind == "g0_real":          # literal features(): rms(0) = tiny, the history saturates at +-10
                f = features(zero, ep.history.last_gradient, ep.history.last_update, inp["prev"], inp["packed"])
            else:                          # history normalised by its own rms instead
                f = features(ep.history.last_gradient, ep.history.last_gradient, ep.history.last_update,
                             inp["prev"], inp["packed"])
                f[:, 0:2] = 0
        return f
    return edit


def section_ablate(net, states):
    out = {}
    for sname, ep0 in states.items():
        rows = {}
        for vname, (ablate, kind) in VARIANTS.items():
            # one iteration
            e = copy_state(ep0)
            edit = feature_editor(kind)
            if edit is not None:
                edit.ep = e
            h0, m0 = h_after(e, e.candidate)
            rec = []
            learned_iteration_x(net, e, ablate, edit, None, rec)
            r = rec[0]
            dx = r["proposal"] - r["candidate"]
            g, q = r["g"], r["newton"]
            h1, m1 = h_after(e, e.candidate)
            s = e.params.spacing
            # whole frame with the same edit at every learned iteration
            f = copy_state(ep0)
            if edit is not None:
                edit.ep = f
            hb, mb = h_now(f)
            acc = frame(net, f, 5, 1, ablate, edit, account=True)
            ha, ma = h_now(f)
            rows[vname] = {
                "dx_rms_spacings": float(dx.square().sum(1).mean().sqrt()) / s,
                "dx_mean_spacings": (dx.mean(0) / s).tolist(),
                "cos_dx_neg_g": cos(dx, -g), "cos_dx_newton": cos(dx, q),
                "ascent_node_frac": float(((dx * g).sum(1) > 0).float().mean()),
                "dphi_1": (phi_at(e, e.candidate) - r["phi_before"]) / e.n,
                "dH_if_finished_1": h1 - h0, "dEmech_if_finished_1": m1 - m0,
                "log_scale": r["parts"]["log_scale"][0].tolist(), "controller": r["parts"]["controller"][0].tolist(),
                "frame_dH": ha - hb, "frame_dEmech": ma - mb, "frame_W_res": acc["W_res"] / acc["n"],
            }
        out[sname] = rows
    return out


def classify(x, scene, net):
    """Spatial class per particle at x (first match wins)."""
    s, W = scene.spacing, scene.tank_width
    pairs = build_pairs(x, 1.5 * s)
    count = torch.zeros(len(x), device=DEVICE).index_add_(0, pairs[:, 0], torch.ones(len(pairs), device=DEVICE))
    count.index_add_(0, pairs[:, 1], torch.ones(len(pairs), device=DEVICE))
    xb = (x[:, 0] / (2 * s)).long()
    top = torch.full((int(xb.max()) + 1,), -1.0, device=DEVICE).scatter_reduce(0, xb, x[:, 1], "amax")
    surface = x[:, 1] > top[xb] - 2 * s
    near_wall = (x[:, 0] < 3 * s) | (x[:, 0] > W - 3 * s)
    near_floor = x[:, 1] < 3 * s
    corner = ((x[:, 0] < 5 * s) | (x[:, 0] > W - 5 * s)) & (x[:, 1] < 5 * s)

    def boundary(cell):
        f = x / cell
        return ((f - f.round()).abs() * cell < 0.5 * s).any(1)

    b16 = boundary(16 * s)
    b4 = boundary(4 * s)
    labels = np.full(len(x), "bulk", dtype=object)
    order = [("isolated", count < 2), ("corner", corner), ("wall", near_wall), ("floor", near_floor),
             ("surface", surface), ("cell16_edge", b16), ("cell4_edge", b4)]
    taken = torch.zeros(len(x), dtype=torch.bool, device=DEVICE)
    for label, mask in order:
        m = mask & ~taken
        labels[m.cpu().numpy()] = label
        taken |= mask
    return labels


def section_energy(net, name, states, frames=5):
    out = {}
    panels = []
    for sname in ("rest_pinned", "churn"):
        ep = copy_state(states[sname])
        start_x = ep.x.clone().cpu().numpy()
        labels = classify(ep.x, ep.scene, net)
        rows, work_sum = [], None
        for f in range(frames):
            xstar = exact_counterfactual(ep)
            hs, ms = h_after(ep, xstar)
            phi_star = phi_at(ep, xstar)
            hb, mb = h_now(ep)
            v_n = ep.v.clone()
            x_n = ep.x.clone()
            snap = copy_state(ep)
            acc = frame(net, ep, 5, 1, account=True)
            x_k = acc["x"]
            phi_k = phi_at(snap, x_k)
            e = x_k - xstar
            ha, ma = h_now(ep)
            n = acc["n"]
            row = {k: acc[k] / n for k in ("dH", "dKE", "dPE", "dU", "W_res", "D_num", "D_visc", "Gap")}
            row.update({
                "dEmech": ma - mb, "dH_exact": hs - hb, "dEmech_exact": ms - mb,
                "excess_H": (ha - hs), "excess_Emech": ma - ms,
                "opt_gap_phi": (phi_k - phi_star) / n,
                "momentum_coupling": float((v_n * e).sum()) / ep.params.dt / n,
                "err_rms_spacings": float(e.square().sum(1).mean().sqrt()) / ep.scene.spacing,
                "exact_residual_rms": exact_counterfactual.residual_rms,
                "learned_residual_rms": float(acc["r"].square().sum(1).mean().sqrt()),
                "phi_by_stage": [p / n for p in acc["phis"]],
                "work_guess": acc["work_guess"] / n, "work_steps": [w / n for w in acc["work_steps"]],
            })
            rows.append(row)
            w = acc["work_i"].cpu().numpy()
            work_sum = w if work_sum is None else work_sum + w
            if f == 0:
                panels.append((f"{sname}: one step, residual work r_i.d_i per particle", x_n.cpu().numpy(), w,
                               float(np.percentile(np.abs(w), 98)) + 1e-30))
        total = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if not isinstance(rows[0][k], list)}
        total["work_steps"] = np.mean([r["work_steps"] for r in rows], 0).tolist()
        total["phi_by_stage"] = np.mean([r["phi_by_stage"] for r in rows], 0).tolist()
        classes = {}
        pos = np.clip(work_sum, 0, None)
        for label in ["isolated", "corner", "wall", "floor", "surface", "cell16_edge", "cell4_edge", "bulk"]:
            m = labels == label
            if m.sum() == 0:
                continue
            classes[label] = {"population_pct": round(100 * m.mean(), 1),
                              "share_of_positive_work_pct": round(100 * pos[m].sum() / pos.sum(), 1),
                              "share_of_net_work_pct": round(100 * work_sum[m].sum() / work_sum.sum(), 1),
                              "mean_work_per_particle_rel": round(float(work_sum[m].mean() / work_sum.mean()), 2)}
        out[sname] = {"per_frame_mean": total, "frames": rows, "classes": classes,
                      "negative_work_particle_frac": float((work_sum < 0).mean())}
        panels.append((f"{sname}: residual work summed over {frames} steps (positions at start)", start_x, work_sum,
                       float(np.percentile(np.abs(work_sum), 98)) + 1e-30))
    plots.scatter(OUT / f"injection_map_{name}.png", panels, 1.6, 0.26,
                  f"{name}: per-particle residual work r.d (red = energy injected, blue = removed); K5 + J1, 60 Hz",
                  "blue = -98th pct, red = +98th pct |r.d| (per panel)")
    return out


def section_scale(net, name, states):
    out, series_ratio, series_dx, series_q, series_cos = {}, [], [], [], []
    for sname in ("rest_fresh", "rest_pinned", "churn"):
        ep = copy_state(states[sname])
        rec = []
        frame(net, ep, 5, 1, record=rec)
        s = ep.scene.spacing
        dxs, qs, cs = [], [], []
        per_it = []
        for k, r in enumerate(rec):
            dx = (r["proposal"] - r["candidate"])
            q = r["newton"]
            ndx, nq = dx.norm(dim=1), q.norm(dim=1)
            c = (dx * q).sum(1) / (ndx * nq).clamp_min(1e-30)
            dxs.append(ndx), qs.append(nq), cs.append(c)
            lr = (ndx.clamp_min(1e-30) / nq.clamp_min(1e-30)).log10()
            A = torch.stack((nq.clamp_min(1e-30).log10(), torch.ones_like(nq)), 1)
            slope = torch.linalg.lstsq(A, ndx.clamp_min(1e-30).log10()[:, None]).solution[0, 0]
            per_it.append({"iteration": k, "median_dx_sp": float(ndx.median()) / s, "median_q_sp": float(nq.median()) / s,
                           "median_log10_ratio": float(lr.median()), "iqr_log10_ratio":
                               float(lr.quantile(0.75) - lr.quantile(0.25)),
                           "slope_logdx_vs_logq": float(slope), "median_cos_dx_q": float(c.median()),
                           "ascent_frac": float((c < 0).float().mean()),
                           "scale_over_spacing": (r["parts"]["log_scale"][0].exp() / s).tolist()})
        ndx, nq, c = torch.cat(dxs), torch.cat(qs), torch.cat(cs)
        out[sname] = per_it
        series_ratio.append((sname, (ndx / nq.clamp_min(1e-30)).cpu().numpy()))
        series_dx.append((f"{sname} |dx|", (ndx / s).cpu().numpy()))
        series_q.append((f"{sname} |D^-1 g|", (nq / s).cpu().numpy()))
        series_cos.append((sname, c.cpu().numpy()))
    plots.histograms(OUT / f"scale_ratio_{name}.png", f"{name}: |dx_learned| / |D^-1 g| per node (all 5 iterations)",
                     series_ratio, np.linspace(-3, 4, 71), "log10 ratio", logx=True, vlines=[(0, "GN step")])
    plots.histograms(OUT / f"scale_magnitudes_{name}.png", f"{name}: per-node step lengths in spacings",
                     series_dx + series_q, np.linspace(-8, 0, 81), "log10 length / spacing", logx=True)
    plots.histograms(OUT / f"direction_cos_{name}.png", f"{name}: cos(dx_learned, -D^-1 g) per node",
                     series_cos, np.linspace(-1, 1, 41), "cosine")
    return out


def section_objective(net, states):
    out = {}
    for sname in ("rest_fresh", "rest_pinned", "churn"):
        ep = copy_state(states[sname])
        rows = []
        for k in range(5):
            x0 = ep.candidate.clone()
            phi0, (h0, m0) = phi_at(ep, x0), h_after(ep, x0)
            learned_iteration_x(net, ep)
            x1 = ep.candidate.clone()
            phi1, (h1, m1) = phi_at(ep, x1), h_after(ep, x1)
            gp, ge = grad_phi(ep, x1), efin_grad(ep, x1)
            dx = x1 - x0
            n, dt = ep.n, ep.params.dt
            rows.append({"iteration": k, "dphi": (phi1 - phi0) / n, "dH_fin": h1 - h0, "dEmech_fin": m1 - m0,
                         "momentum_term": float((ep.v * dx).sum()) / dt / n,
                         "lowers_phi_raises_H": (phi1 < phi0) and (h1 > h0),
                         "cos_grad_phi_grad_H": cos(gp, ge),
                         "v_over_dt_rms": float(ep.v.square().sum(1).mean().sqrt()) / dt,
                         "grad_phi_rms": float(gp.square().sum(1).mean().sqrt())})
        out[sname] = rows
    return out


def section_dam(net, steps=120, every=10):
    """Learned K5+J1 dam break; every `every` steps compare the learned step with the exact step from the same
    state: the learned excess energy beyond the converged step (network share) and the converged step's own dH
    (physics share)."""
    ep = Episode(dam_scene(), DEVICE, generator=torch.Generator().manual_seed(0))
    rows, e_mech = [], [mechanical(ep)]
    for s in range(steps):
        if s % every == every - 1:
            xstar = exact_counterfactual(ep)
            hs, ms = h_after(ep, xstar)
            hb, mb = h_now(ep)
            acc = frame(net, ep, 5, 1, account=True)
            ha, ma = h_now(ep)
            rows.append({"t": round((s + 1) / 60, 3), "dH_learned": ha - hb, "dH_exact": hs - hb,
                         "dEmech_learned": ma - mb, "dEmech_exact": ms - mb,
                         "W_res": acc["W_res"] / acc["n"], "Gap": acc["Gap"] / acc["n"], "D_num": acc["D_num"] / acc["n"],
                         "exact_residual_rms": exact_counterfactual.residual_rms,
                         "learned_residual_rms": float(acc["r"].square().sum(1).mean().sqrt())})
        else:
            frame(net, ep, 5, 1)
        e_mech.append(mechanical(ep))
    return {"rows": rows, "E_mech": e_mech}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="e5-b3-long")
    parser.add_argument("--sections", default="weights,ablate,energy,scale,objective")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    net = network(args.model)
    states, pinned_injection = states_for(net, args.model)
    path = OUT / f"analysis_{args.model}.json"
    result = json.loads(path.read_text()) if path.exists() else {}
    result["pinned_rest_injection_per_step_Emech"] = pinned_injection
    for section in args.sections.split(","):
        if section == "weights":
            result["weights"] = section_weights(net, args.model, states)
        elif section == "ablate":
            result["ablate"] = section_ablate(net, states)
        elif section == "energy":
            result["energy"] = section_energy(net, args.model, states)
        elif section == "scale":
            result["scale"] = section_scale(net, args.model, states)
        elif section == "objective":
            result["objective"] = section_objective(net, states)
        elif section == "dam":
            result["dam"] = section_dam(net)
        path.write_text(json.dumps(result, indent=1, default=float))
        print(f"section {section} done", flush=True)


if __name__ == "__main__":
    main()
