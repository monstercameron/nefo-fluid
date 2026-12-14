"""Learned-lambda Step 0 (peer round 11): no ML training, only the measurements that decide whether to train.

    frontier   deterministic warm-start / iteration frontier on the PBF_AUDIT gate scenes (pool, wave_tank, u_tube,
               dambreak) at one N and several jitter seeds; specs as lam_pbf.PBFOptions.parse ("4x2:ws0.5",
               "4x3:ws0.8-bulk", "4x2:ws1:rel"). Rows append to <out>/frontier.jsonl; reruns skip finished rows.
    spectrum   residual spectrum + oracle-polish test: about 17 snapshots x 3 seeds per scene from 4x6 trajectories,
               Lambda* (TorchPBF.converged: linearised active-set CG solve, checked by doubling), delta = Lambda* - g Lprev
               split into bands (< 2h, 2-4h, 4-8h, 8-16h, > 16h; obstacle-aware Gaussian smoothing), the actionable
               energy |J^T delta|^2 per band, pointwise ridge / MLP oracles on the 12 features and a memoryless MLP
               without the Lambda_prev inputs (train seeds 0-1, eval seed 2), one-substep polish error from each initial
               multiplier, then closed-loop gate rollouts with the MLP oracles + 2 polish iterations, classical or with
               release (an oracle fed its own Lambda_prev under compression-only polish runs away). Writes <out>/spectrum.json, polish.jsonl, rollouts.jsonl, bank.pt.
    star       closed-loop gate rollouts from Lambda* (+1, +2 polish) and from P_2h(Lambda*) (+2): the upper bound of
               any initialiser. Rows to <out>/rollouts.jsonl.
    table      gate table + headroom from frontier/rollout rows (run locally on runs/fleet/lam0-*).

Run from sim/. Fleet boxes have no C compiler for Triton: set LAM_PBF_COMPILE=0 there.
"""

import argparse
import glob
import json
import math
from pathlib import Path
import time

import torch

from lam_pbf import FEATURES, HZ, PBFOptions, TorchPBF, displacement, make_scene, obstacles, rollout

GATE_SCENES = ("pool", "wave_tank", "u_tube", "dambreak")


def append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)


def done_keys(path):
    if not path.exists():
        return set()
    return {(r["spec"], r["scene"], r["seed"], r.get("arm", "")) for r in map(json.loads, path.read_text().splitlines())}


# ------------------------------------------------------------------------------------------------ frontier

def frontier(a):
    out = Path(a.out) / "frontier.jsonl"
    done = done_keys(out)
    for spec in a.specs.split(","):
        for seed in map(int, a.seeds.split(",")):
            for scene in a.scenes.split(","):
                if (PBFOptions.parse(spec).label(), scene, seed, "") in done:
                    continue
                row = rollout(scene, a.count, PBFOptions.parse(spec), seed=seed)
                row["count_target"] = a.count
                append(out, row)


# ------------------------------------------------------------------------------------------------ smoothing / bands

SCALES = (2, 4, 8, 16)        # band edges in h
BANDS = ("lt2h", "2-4h", "4-8h", "8-16h", "gt16h")


class Smoother:
    """Obstacle-aware Gaussian smoothing over the fluid: P_L f_i = sum_j w_ij f_j / sum_j w_ij, w = exp(-r^2 / (2
    (L/2)^2)) for r < 1.5 L, zero when the segment i-j passes through an obstacle (3 interior sample points)."""

    def __init__(self, sim, p, rows, chunk=512, lmax=SCALES[-1]):
        self.p, self.d2, self.blocked = p, [], []
        n = len(p)
        rmax = 1.5 * lmax * sim.h
        for a in range(0, n, chunk):
            q = p[a:a + chunk]
            d2 = (q[:, None, :] - p[None, :, :]).square().sum(-1)
            blk = torch.zeros_like(d2, dtype=torch.bool)
            if rows.shape[0]:
                near = d2 < rmax ** 2
                ii, jj = near.nonzero(as_tuple=True)
                for t in (0.25, 0.5, 0.75):
                    pts = q[ii] + t * (p[jj] - q[ii])
                    inside = torch.zeros(len(pts), dtype=torch.bool, device=p.device)
                    for b in range(0, len(pts), 1 << 22):
                        dist, _ = obstacles(pts[b:b + (1 << 22)], rows)
                        inside[b:b + (1 << 22)] = (dist < 0).any(1)
                    blk[ii[inside], jj[inside]] = True
            self.d2.append(d2)
            self.blocked.append(blk)

    def __call__(self, f, L):
        sig2 = 2 * (L / 2) ** 2
        out = []
        for d2, blk in zip(self.d2, self.blocked):
            w = torch.exp(-d2 / sig2) * ((d2 < (1.5 * L) ** 2) & ~blk)
            out.append((w @ f) / w.sum(1))
        return torch.cat(out)


def bands(f, smoother, h):
    """f = sum of the 5 band components (difference of successive low-passes)."""
    lows = [smoother(f, k * h) for k in SCALES]
    return [f - lows[0], lows[0] - lows[1], lows[1] - lows[2], lows[2] - lows[3], lows[3]], lows


# ------------------------------------------------------------------------------------------------ snapshots

SPECTRUM_SECONDS = {"pool": 3.0, "wave_tank": 4.0, "u_tube": 3.0, "dambreak": 1.0}


def collect(scene_name, count, seed, per_traj, gen):
    """States at `per_traj` random substeps of a 4 x 6 trajectory: (x, v, lam_acc, frame, sub) before the substep."""
    scene, sc = make_scene(scene_name, count)
    sim = TorchPBF(scene, sc, options=PBFOptions(), seed=seed)
    frames = int(round(SPECTRUM_SECONDS[scene_name] * HZ))
    lo = 6 if scene_name == "dambreak" else 12
    picks = sorted(torch.randperm(frames - lo, generator=gen)[:per_traj].add(lo).tolist())
    snaps = []
    with torch.no_grad():
        for f in range(frames):
            take = f in picks
            sub_pick = int(torch.randint(0, sim.o.substeps, (1,), generator=gen)) if take else -1
            for sub in range(sim.o.substeps):
                if sub == sub_pick:
                    snaps.append({"x": sim.x.clone(), "v": sim.v.clone(), "lam": sim.lam_acc.clone(), "frame": f,
                                  "sub": sub, "scene": scene_name, "seed": seed})
                sim.substep(sub)
            sim.frame += 1
    return sim, snaps


def analyse(sim, snap, star_iters, gammas):
    """Lambda* and its convergence, the band split of delta for each gamma, the 12 features."""
    sim.frame = snap["frame"]
    sim.load_state(snap["x"], snap["v"], snap["lam"])
    v, p, rows = sim.predict(snap["sub"])
    nb, valid = sim.pairs(p)
    dens0 = sim.density(p, nb, valid, rows)
    _, shape0, _ = dens0["pair"]
    mask = ((shape0 > 0).sum(1) >= 4).to(p.dtype)
    lam_star, p_star, resid = sim.converged(p, nb, valid, rows, star_iters)
    lam_star2, _, _ = sim.converged(p, nb, valid, rows, 2 * star_iters)
    lam_star = lam_star * mask
    conv = ((lam_star2 * mask - lam_star).norm() / lam_star.norm().clamp_min(1e-30)).item()
    sm = Smoother(sim, p, rows)
    out = {"p": p, "v": v, "nb": nb, "valid": valid, "rows": rows, "dens0": dens0, "mask": mask, "lam_star": lam_star,
           "p_star": p_star, "conv_rel": conv, "smoother": sm,
           "feats": sim.features(v, nb, dens0, snap["lam"])["x"], "lam_prev": snap["lam"]}
    stats = {"scene": snap["scene"], "seed": snap["seed"], "frame": snap["frame"], "sub": snap["sub"], "n": sim.n,
             "conv_rel": conv, "cg_resid": resid, "lam_star_rms_units": (lam_star.square().mean().sqrt() / sim.lunit).item()}
    for g in gammas:
        delta = (lam_star - g * snap["lam"]) * mask
        comps, _ = bands(delta, sm, sim.h)
        e_tot = delta.square().sum().item()
        a_frac, a_ge8h, a_tot = action_bands(sim, delta, out, sm)
        stats[f"g{g:g}"] = {
            "delta_rms_units": (delta.square().mean().sqrt() / sim.lunit).item(),
            "energy_frac": [c.square().sum().item() / max(e_tot, 1e-300) for c in comps],
            "action_frac": a_frac, "action_ge8h_frac": a_ge8h, "action_total": a_tot}
    return out, stats


def displacement_energy(sim, lam, ctx):
    """|J^T lam|^2 / s^2 summed over particles: the squared move the multiplier asks for, in spacings."""
    dp = displacement(lam, ctx["dens0"], ctx["nb"])
    return (dp.square().sum() / sim.s ** 2).item()


def action_bands(sim, lam, ctx, sm, norm=None):
    """The induced displacement u = J^T lam split into the 5 bands (each component smoothed): band energies |u_b|^2 and
    the >= 8h part |P_8h u|^2 as fractions of |u|^2 (or of `norm`), and |u|^2 / s^2. Banding u, not lam: a smoothed
    multiplier is biased at the free surface and walls, where its J^T is large, so lam bands do not add up in action."""
    u = displacement(lam, ctx["dens0"], ctx["nb"])
    parts = [bands(u[:, c].contiguous(), sm, sim.h) for c in (0, 1)]
    tot = u.square().sum().item()
    norm = tot if norm is None else norm
    frac = [sum(parts[c][0][b].square().sum().item() for c in (0, 1)) / max(norm, 1e-300) for b in range(len(BANDS))]
    ge8h = sum(parts[c][1][2].square().sum().item() for c in (0, 1)) / max(norm, 1e-300)
    return frac, ge8h, tot / sim.s ** 2


def polish_error(sim, ctx, lam0, k):
    """After lam0 (omega 1, no s_corr) and k classical iterations: mean C+ (%), RMS distance to the Lambda* positions
    (spacings)."""
    lam0 = torch.minimum(lam0, torch.zeros_like(lam0)) * ctx["mask"]
    p = sim.delta(ctx["p"], ctx["nb"], lam0, ctx["dens0"], ctx["rows"], 1.0, scorr=False)
    p, _, _ = sim.iterate(p, ctx["nb"], ctx["valid"], ctx["rows"], lam0, k, release=False, cheb=0.0)
    dens = sim.density(p, ctx["nb"], ctx["valid"], ctx["rows"])
    return {"C_plus_pct": 100 * dens["C"].clamp_min(0).mean().item(),
            "C_plus_p99_pct": 100 * torch.quantile(dens["C"].clamp_min(0).float(), 0.99).item(),
            "pos_err_s": ((p - ctx["p_star"]).square().sum(1).mean().sqrt() / sim.s).item()}


# ------------------------------------------------------------------------------------------------ oracles

def poly2(x):
    n = x.shape[1]
    i, j = torch.triu_indices(n, n)
    return torch.cat((torch.ones_like(x[:, :1]), x, x[:, i] * x[:, j]), 1)


class Ridge:
    def __init__(self, x, y, alpha=1e-3):
        z = poly2(x).double()
        self.mu, self.sd = z[:, 1:].mean(0), z[:, 1:].std(0).clamp_min(1e-9)
        z = self._z(z)
        A = z.T @ z
        A += alpha * A.diagonal().mean() * torch.eye(len(A), dtype=A.dtype, device=A.device)
        self.w = torch.linalg.solve(A, z.T @ y.double())

    def _z(self, z):
        return torch.cat((z[:, :1], (z[:, 1:] - self.mu) / self.sd), 1)

    def __call__(self, x):
        return (self._z(poly2(x).double()) @ self.w).to(x.dtype)


class MLP(torch.nn.Module):
    def __init__(self, x, y, width=64, steps=3000, batch=1 << 16, lr=3e-3, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.mu, self.sd = x.mean(0), x.std(0).clamp_min(1e-6)
        self.net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], width), torch.nn.SiLU(), torch.nn.Linear(width, width),
                                       torch.nn.SiLU(), torch.nn.Linear(width, 1)).to(x.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for _ in range(steps):
            idx = torch.randint(0, len(x), (min(batch, len(x)),), device=x.device)
            loss = (self.forward(x[idx]) - y[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

    def forward(self, x):
        return self.net((x - self.mu) / self.sd)[:, 0]


MEMORYLESS = [c for c in range(FEATURES) if c not in (5, 11)]   # no Lambda_prev inputs


def oracle_initialiser(model, cols=None):
    """lam0 = model(features) lunit (the model predicts Lambda* in units of g dt^2 s); cols: the feature subset."""
    def init(sim, ctx):
        with torch.no_grad():
            x = ctx["feats"]["x"]
            return {"lam0": model(x if cols is None else x[:, cols]) * sim.lunit}
    return init


def star_initialiser(iters, smooth=None):
    def init(sim, ctx):
        with torch.no_grad():
            lam, _, _ = sim.converged(ctx["p"], ctx["nb"], ctx["valid"], ctx["rows"], iters)
            if smooth:
                lam = Smoother(sim, ctx["p"], ctx["rows"], lmax=smooth)(lam, smooth * sim.h)
            return {"lam0": lam}
    return init


def gate_rollouts(out, count, seeds, scenes, arms):
    """arms: [(arm name, spec, initialiser)]."""
    path = out / "rollouts.jsonl"
    done = done_keys(path)
    for arm, spec, init in arms:
        for seed in seeds:
            for scene in scenes:
                if (spec, scene, seed, arm) in done:
                    continue
                row = rollout(scene, count, PBFOptions.parse(spec), seed=seed, initialiser=init)
                row["arm"], row["count_target"] = arm, count
                append(path, row)


def spectrum(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(a.seed)
    gammas = (0.0, 0.5, 0.8)
    rows_stats, polish_rows = [], []
    train_x, train_y, eval_ctx = [], [], []
    t0 = time.time()
    for scene in a.scenes.split(","):
        for seed in map(int, a.seeds.split(",")):
            sim, snaps = collect(scene, a.count, seed, a.per_traj, gen)
            for snap in snaps:
                ctx, st = analyse(sim, snap, a.star_iters, gammas)
                rows_stats.append(st)
                m = ctx["mask"] > 0
                x, y = ctx["feats"][m], (ctx["lam_star"] / sim.lunit)[m]
                if seed in a.eval_seeds:
                    eval_ctx.append((sim, snap, ctx))
                else:
                    train_x.append(x)
                    train_y.append(y)
                del ctx["smoother"]
            print(f"{scene} seed {seed}: {len(snaps)} snapshots, {time.time() - t0:.0f} s", flush=True)
    X, Y = torch.cat(train_x), torch.cat(train_y)
    sub = torch.randperm(len(X), device=X.device)[:500_000]
    ridge = Ridge(X[sub], Y[sub])
    mlp = MLP(X, Y)
    mlp.eval()
    mlp_nomem = MLP(X[:, MEMORYLESS], Y)   # Lambda_prev feeds back in closed loop; this oracle cannot run away on it
    mlp_nomem.eval()
    for sim, snap, ctx in eval_ctx:
        lunit, lam_prev = sim.lunit, ctx["lam_prev"]
        with torch.no_grad():
            pr, pm = ridge(ctx["feats"]) * lunit * ctx["mask"], mlp(ctx["feats"]) * lunit * ctx["mask"]
            pn = mlp_nomem(ctx["feats"][:, MEMORYLESS]) * lunit * ctx["mask"]
        sm = Smoother(sim, ctx["p"], ctx["rows"])
        ctx["smoother"] = sm
        a_tot = displacement_energy(sim, ctx["lam_star"], ctx) * sim.s ** 2
        row = {"scene": snap["scene"], "seed": snap["seed"], "frame": snap["frame"], "n": sim.n}
        for name, pred in (("ridge", pr), ("mlp", pm), ("mlp_nomem", pn), ("ws0.5", 0.5 * lam_prev * ctx["mask"])):
            resid = ctx["lam_star"] - pred
            _, ge8h, r_tot = action_bands(sim, resid, ctx, sm, norm=a_tot)
            row[f"{name}_action_resid_frac"] = r_tot * sim.s ** 2 / max(a_tot, 1e-300)
            row[f"{name}_action_resid_ge8h_frac"] = ge8h
            row[f"{name}_r2"] = 1 - resid.square().sum().item() / max((ctx["lam_star"] - ctx["lam_star"].mean()).square().sum().item(), 1e-300)
        p2h = sm(ctx["lam_star"], 2 * sim.h)
        inits = {"cold": torch.zeros_like(lam_prev), "ws0.5": 0.5 * lam_prev, "ws0.8": 0.8 * lam_prev,
                 "star": ctx["lam_star"], "P2h_star": p2h, "ridge": pr, "mlp": pm, "mlp_nomem": pn}
        for k in (1, 2, 4):
            for name, lam0 in inits.items():
                row[f"{name}+{k}"] = polish_error(sim, ctx, lam0, k)
        polish_rows.append(row)
        append(out / "polish.jsonl", row)
        del ctx["smoother"]
    summary = summarise(rows_stats, polish_rows, gammas)
    summary.update({"count": a.count, "star_iters": a.star_iters, "train_rows": len(X), "seeds": a.seeds,
                    "eval_seeds": sorted(a.eval_seeds), "wall_s": round(time.time() - t0)})
    (out / "spectrum.json").write_text(json.dumps({"summary": summary, "snapshots": rows_stats}, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    keep = torch.randperm(len(X))[:2_000_000]
    torch.save({"x": X[keep].cpu(), "y": Y[keep].cpu(), "ridge_w": ridge.w.cpu(), "ridge_mu": ridge.mu.cpu(),
                "ridge_sd": ridge.sd.cpu(), "mlp": mlp.state_dict(), "mlp_nomem": mlp_nomem.state_dict(), "features": FEATURES, "count": a.count},
               out / "bank.pt")
    if a.rollout_seeds:
        seeds = list(map(int, a.rollout_seeds.split(",")))
        gate_rollouts(out, a.count, seeds, a.rollout_scenes.split(","),
                      [("mlp_nomem+2", "4x2", oracle_initialiser(mlp_nomem, MEMORYLESS)),
                       ("mlp+2rel", "4x2:rel", oracle_initialiser(mlp)),
                       ("mlp_nomem+2rel", "4x2:rel", oracle_initialiser(mlp_nomem, MEMORYLESS))])


def summarise(stats, polish, gammas):
    s = {}
    for scene in sorted({r["scene"] for r in stats}) + ["all"]:
        rs = [r for r in stats if scene in ("all", r["scene"])]
        d = {"snapshots": len(rs), "conv_rel_max": max(r["conv_rel"] for r in rs)}
        for g in gammas:
            key = f"g{g:g}"
            w = [r[key]["action_total"] for r in rs]
            tot = sum(w)
            d[key] = {"action_frac": [sum(r[key]["action_frac"][b] * r[key]["action_total"] for r in rs) / tot
                                      for b in range(len(BANDS))],
                      "action_ge8h_frac": sum(r[key]["action_ge8h_frac"] * r[key]["action_total"] for r in rs) / tot,
                      "energy_frac": [sum(r[key]["energy_frac"][b] for r in rs) / len(rs) for b in range(len(BANDS))]}
        ps = [r for r in polish if scene in ("all", r["scene"])]
        if ps:
            for key in [k for k in ps[0] if k.endswith("_frac") or k.endswith("_r2")]:
                d[key] = sum(r[key] for r in ps) / len(ps)
            for key in [k for k in ps[0] if "+" in k]:
                d[key] = {m: sum(r[key][m] for r in ps) / len(ps) for m in ps[0][key]}
        s[scene] = d
    s["bands"] = BANDS
    return s


def star(a):
    out = Path(a.out)
    arms = [("star+1", "4x1", star_initialiser(a.star_iters)), ("star+2", "4x2", star_initialiser(a.star_iters)),
            ("P2h_star+2", "4x2", star_initialiser(a.star_iters, smooth=2))]
    arms = [x for x in arms if x[0] in a.arms.split(",")]
    gate_rollouts(out, a.count, list(map(int, a.seeds.split(","))), a.scenes.split(","), arms)


# ------------------------------------------------------------------------------------------------ table

# GPU ms per frame at 4 substeps (webgpu/PBF_AUDIT.md section 4, dam break in flow), by iterations per substep
AUDIT_MS = {1800: {2: 0.39, 4: 0.66, 6: 0.98}, 5000: {2: 0.46, 4: 0.72, 6: 1.18}, 10000: {2: 0.79, 4: 0.98, 6: 1.64}}


def cost_ms(N, iterations, extra_passes=0.0):
    """4-substep frame cost by linear interpolation in passes per substep (one iteration = a lambda + a delta pass);
    extra_passes: the warm start's delta pass (0.5 iteration), a gate's or a feature head's lambda pass (0.5)."""
    key = min(AUDIT_MS, key=lambda k: abs(k - N))
    pts = sorted(AUDIT_MS[key].items())
    it = iterations + extra_passes
    for (i0, m0), (i1, m1) in zip(pts, pts[1:]):
        if it <= i1 or (i1, m1) == pts[-1]:
            return m0 + (m1 - m0) * (it - i0) / (i1 - i0)


def extra_passes(spec):
    o = PBFOptions.parse(spec)
    return (0.5 if o.warm_gamma else 0.0) + (0.5 if o.warm_gate else 0.0)


def gate(row, ref):
    """PBF_AUDIT section 4 gate against the 4x6 row of the same scene / N / seed: (pass, reasons)."""
    why = []
    sc = row["scene"]
    if "diverged_frame" in row:
        return False, ["diverged"]
    if sc == "pool":
        if row["pool_rms_mm_s"] >= 20:
            why.append(f"pool {row['pool_rms_mm_s']:.0f} mm/s")
        if row["bulk_C_mean_pct"] >= 5:
            why.append(f"bulk C {row['bulk_C_mean_pct']:.1f} %")
    elif sc == "wave_tank" and ref:
        if abs(row["wave_amp_mm"] / ref["wave_amp_mm"] - 1) > 0.2:
            why.append(f"wave amp {row['wave_amp_mm']:.0f}/{ref['wave_amp_mm']:.0f}")
        dph = (row["wave_phase_deg"] - ref["wave_phase_deg"] + 180) % 360 - 180
        if abs(dph) > 72:
            why.append(f"wave phase {dph:.0f} deg")
    elif sc == "u_tube":
        if row["u_cross_s"] is None:
            why.append("U no crossing")
        elif row["u_ext2"] is None or abs(row["u_ext2"]) >= abs(row["u_ext1"]):
            why.append("U no decay")
        if row["u_final_frac"] >= 0.05:
            why.append(f"U final {100 * row['u_final_frac']:.0f} %")
    elif sc == "dambreak" and ref:
        if abs(row["front_0p4_m"] / ref["front_0p4_m"] - 1) > 0.1:
            why.append("front")
        if row["arrival_s"] is None or abs(row["arrival_s"] / ref["arrival_s"] - 1) > 0.1:
            why.append("arrival")
    return not why, why


def table(a):
    rows = []
    for pattern in a.inputs.split(","):
        for f in glob.glob(pattern):
            rows += [json.loads(l) for l in Path(f).read_text().splitlines() if l.strip()]
    by_n = {}
    for r in rows:
        by_n.setdefault(r["count_target"], []).append(r)
    lines = []
    for N in sorted(by_n):
        rs = by_n[N]
        refs = {(r["scene"], r["seed"]): r for r in rs if r["spec"] == "4x6" and not r.get("arm")}
        groups = {}
        for r in rs:
            groups.setdefault((r.get("arm") or "", r["spec"]), []).append(r)
        lines.append(f"\n### N = {N}\n")
        lines.append("| arm | spec | seeds | pool RMS mm/s | bulk C mean / p99 % | wave amp mm / dphase | U cross / ext1 / ext2 "
                     "/ final % | front / arrival | gate | ms | fails |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---|---:|---|")
        best = None
        for (arm, spec), g in sorted(groups.items(), key=lambda kv: (kv[0][0], cost_ms(N, PBFOptions.parse(kv[0][1]).iterations, extra_passes(kv[0][1])), kv[0][1])):
            fails, oks = [], True
            for r in g:
                ok, why = gate(r, refs.get((r["scene"], r["seed"])))
                oks &= ok
                fails += [f"{r['scene'][:4]}/s{r['seed']}: " + ", ".join(why)] if why else []
            scenes = {r["scene"] for r in g}
            complete = set(GATE_SCENES) <= scenes and all((r["scene"], r["seed"]) in refs for r in g)
            def med(key, scene):
                v = sorted(r[key] for r in g if r["scene"] == scene and r.get(key) is not None)
                return v[len(v) // 2] if v else float("nan")
            ms = cost_ms(N, PBFOptions.parse(spec).iterations, extra_passes(spec) + (1.0 if arm else 0.0))
            ref_ph = [refs[(r["scene"], r["seed"])]["wave_phase_deg"] for r in g
                      if r["scene"] == "wave_tank" and (r["scene"], r["seed"]) in refs and "wave_phase_deg" in r]
            dph = med("wave_phase_deg", "wave_tank") - (sorted(ref_ph)[len(ref_ph) // 2] if ref_ph else float("nan"))
            verdict = ("PASS" if oks else "fail") if complete else ("pass*" if oks else "fail*")
            lines.append(f"| {arm or '-'} | {spec} | {len({r['seed'] for r in g})} | {med('pool_rms_mm_s', 'pool'):.1f} | "
                         f"{med('bulk_C_mean_pct', 'pool'):.2f} / {med('bulk_C_p99_pct', 'pool'):.1f} | "
                         f"{med('wave_amp_mm', 'wave_tank'):.1f} / {dph:.0f} | "
                         f"{med('u_cross_s', 'u_tube'):.3f} / {med('u_ext1', 'u_tube'):.2f} / {med('u_ext2', 'u_tube'):.2f} / "
                         f"{100 * med('u_final_frac', 'u_tube'):.1f} | "
                         f"{med('front_0p4_m', 'dambreak'):.3f} / {med('arrival_s', 'dambreak'):.3f} | {verdict} | "
                         f"{ms:.2f} | {'; '.join(fails[:3])} |")
            if not arm and oks and complete and (best is None or ms < best[0]):
                best = (ms, spec)
        if best:
            ms_b = best[0]
            l1, l2 = cost_ms(N, 1, 1.0), cost_ms(N, 2, 1.0)   # + a feature lambda pass and the lam0 delta pass
            lines.append(f"\nCheapest passing deterministic: **{best[1]}** at {ms_b:.2f} ms. Learned + 1 polish "
                         f"(about {l1:.2f} ms) leaves {100 * (1 - l1 / ms_b):.0f} % headroom; learned + 2 polish (about "
                         f"{l2:.2f} ms) leaves {100 * (1 - l2 / ms_b):.0f} % (kill below 25 %).")
    text = "\n".join(lines)
    print(text)
    if a.output:
        Path(a.output).write_text(text + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("frontier")
    f.add_argument("--count", type=int, required=True)
    f.add_argument("--specs", required=True)
    f.add_argument("--seeds", default="0,1")
    f.add_argument("--scenes", default=",".join(GATE_SCENES))
    f.add_argument("--out", required=True)
    s = sub.add_parser("spectrum")
    s.add_argument("--count", type=int, required=True)
    s.add_argument("--scenes", default=",".join(GATE_SCENES))
    s.add_argument("--seeds", default="0,1,2")
    s.add_argument("--eval-seeds", default="2")
    s.add_argument("--per-traj", type=int, default=17)
    s.add_argument("--star-iters", type=int, default=150, help="CG iterations for Lambda* (checked against 2x)")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--rollout-seeds", default="0")
    s.add_argument("--rollout-scenes", default="pool,u_tube,wave_tank")
    s.add_argument("--out", required=True)
    t = sub.add_parser("star")
    t.add_argument("--count", type=int, required=True)
    t.add_argument("--arms", default="star+1,star+2,P2h_star+2")
    t.add_argument("--star-iters", type=int, default=150, help="CG iterations for Lambda*")
    t.add_argument("--seeds", default="0")
    t.add_argument("--scenes", default="pool,u_tube,wave_tank")
    t.add_argument("--out", required=True)
    b = sub.add_parser("table")
    b.add_argument("--inputs", default="../runs/fleet/lam0-*/frontier.jsonl,../runs/fleet/lam0-*/rollouts.jsonl")
    b.add_argument("--output", default="")
    a = ap.parse_args()
    if a.cmd == "spectrum":
        a.eval_seeds = set(map(int, a.eval_seeds.split(",")))
    {"frontier": frontier, "spectrum": spectrum, "star": star, "table": table}[a.cmd](a)


if __name__ == "__main__":
    main()
