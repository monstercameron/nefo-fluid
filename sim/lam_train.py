"""Smoke training of the learned lambda initialiser inside classical PBF (design: review/lambda-init-design.md).

Arm under test, per substep: predict -> pairs -> density read -> pointwise MLP -> Lambda0 = min(0, gamma Lambda_prev +
s^2 r_theta) (zero-initialised last layer: step 0 is exactly the deterministic warm-start control) -> one pressure-
gradient move with Lambda0 -> `polish` classical PBF iterations. Its cost is (1 + polish) lambda passes plus the MLP,
so `--polish 1` is matched against classical 4 x 2.

Loss, over an unroll of `--unroll` substeps from a bank state (neighbour lists not differentiated):
    sum_substeps [ mean (C+_end / 0.01)^2 + alpha mean ((dt C-dot_end)+ / 0.01)^2 ] / unroll
    + beta mean |v - v_teacher|^2 / (g dt)^2           (teacher: classical warm-started 4 x 8 from the same state)
    + kappa mean (Lambda-_end / s^2) (C-_end) / 1e-3      (complementarity: no pressure left on under-dense particles)
Bank: states of the gallery (pool, dam break, U-tube, wave tank, pipe, hourglass, random obstacles) at random
particle counts, from warm-started classical rollouts at the arm's own cost (on-distribution for step 0).

Usage (from sim/):
    python lam_train.py --steps 200 --count-max 1800 --output ../results/lambda_init/smoke   # laptop smoke test
"""

import argparse
import json
import math
from pathlib import Path
import random
import time

import torch
from torch import nn

from fluid import GRAVITY, Scene
from lam_pbf import FEATURES, HZ, PBFOptions, TorchPBF, gauge_height, make_scene
import scenarios

GALLERY = ("pool", "dambreak", "u_tube", "wave_tank", "pipe", "hourglass", "random")


class Initialiser(nn.Module):
    """Pointwise MLP: FEATURES -> width -> width -> 1, SiLU; last layer zero (step 0 = warm-start control)."""

    def __init__(self, width=24, out_scale=0.05):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(FEATURES, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.out_scale = out_scale

    def forward(self, sim, feats):
        return self.out_scale * self.net(feats["x"]).squeeze(1).clamp(-4, 4)


def bank_scene(name, count, rng):
    if name == "random":
        tank = rng.uniform(0.8, 1.6)
        width, height = tank * rng.uniform(0.3, 0.6), rng.uniform(0.3, 0.7)
        s = math.sqrt(width * height / count)
        obstacles = scenarios.random_obstacles(rng, tank, s)
        return Scene(tank_width=tank, blocks=[(0.0, 0.0, width, height, 0.0, 0.0)], spacing=s, jitter=0.05,
                     obstacles=obstacles), None
    return make_scene(name, count)


def build_bank(names, count_min, count_max, per_scene, gamma, polish, seconds, rng, device):
    """Snapshots (scene, scenario, x, v, lam_acc, frame) from warm-started classical 4 x (1 + polish) rollouts."""
    bank = []
    for name in names:
        count = rng.randint(count_min, count_max)
        scene, sc = bank_scene(name, count, rng)
        sim = TorchPBF(scene, sc, device=device, options=PBFOptions(iterations=1 + polish, warm_gamma=gamma))
        frames = int(seconds * HZ)
        takes = sorted(rng.sample(range(6, frames), per_scene))
        with torch.no_grad():
            for f in range(frames):
                sim.step()
                if not torch.isfinite(sim.x).all():
                    print(f"bank: {name} diverged at frame {f}", flush=True)
                    break
                if f in takes:
                    bank.append({"name": name, "scene": scene, "scenario": sc, "x": sim.x.clone(), "v": sim.v.clone(),
                                 "lam": sim.lam_acc.clone(), "frame": sim.frame, "n": sim.n})
        print(f"bank: {name} n={sim.n} spacing={1000 * scene.spacing:.1f} mm, {len(takes)} states", flush=True)
    return bank


def unroll(entry, opts, net, unroll_substeps, device):
    """Run `unroll_substeps` substeps from a bank state; returns (sim, record)."""
    sim = TorchPBF(entry["scene"], entry["scenario"], device=device, options=opts)
    sim.load_state(entry["x"], entry["v"], entry["lam"])
    sim.frame = entry["frame"]
    record = {}
    for k in range(unroll_substeps):
        sim.substep(k % opts.substeps, net, record)
        if (k + 1) % opts.substeps == 0:
            sim.frame += 1
    return sim, record


def losses(sim, record, v_teacher, alpha, beta, kappa):
    """C+ tail, compressive divergence, teacher velocity, and complementarity: pressure (Lambda < 0) left on a particle
    that ends under-dense (C < 0) is over-pressure. Without it the one-sided C+ loss is minimised by inflating the
    fluid (smoke run 1: pool bulk C -3.4 %, level +3 %)."""
    c = torch.stack([(c.clamp_min(0) / 0.01).square().mean() for c in record["C_end"]]).mean()
    d = torch.stack([(r.clamp_min(0) / 0.01).square().mean() for r in record["div_end"]]).mean()
    s2 = sim.s ** 2
    cc = torch.stack([((-lam).clamp_min(0) / s2 * (-c).clamp_min(0)).mean() / 1e-3
                      for lam, c in zip(record["lam_end"], record["C_end"])]).mean()
    vt = ((sim.v - v_teacher).square().sum(1).mean() / (GRAVITY * sim.dt) ** 2) if v_teacher is not None else 0 * c
    return c + alpha * d + beta * vt + kappa * cc, {"C": c.item(), "div": d.item(), "teach": float(vt.detach()),
                                                    "compl": cc.item()}


def teacher_velocity(entry, gamma, unroll_substeps, device):
    with torch.no_grad():
        sim, _ = unroll(entry, PBFOptions(iterations=8, warm_gamma=gamma), None, unroll_substeps, device)
    return sim.v


def evaluate(bank_eval, arms, net, args, device):
    """Mean loss terms on the eval states for each arm: (label, PBFOptions, uses_net)."""
    out = {}
    for label, opts, uses_net in arms:
        tot = {"loss": 0.0, "C": 0.0, "div": 0.0, "teach": 0.0, "compl": 0.0}
        for e in bank_eval:
            with torch.no_grad():
                sim, rec = unroll(e, opts, net if uses_net else None, args.unroll, device)
                loss, parts = losses(sim, rec, e["v_teacher"], args.alpha, args.beta, args.kappa)
            tot["loss"] += loss.item()
            for k, v in parts.items():
                tot[k] += v
        out[label] = {k: v / len(bank_eval) for k, v in tot.items()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--count-min", type=int, default=900)
    ap.add_argument("--count-max", type=int, default=1800)
    ap.add_argument("--scenes", default=",".join(GALLERY))
    ap.add_argument("--per-scene", type=int, default=12)
    ap.add_argument("--eval-per-scene", type=int, default=2)
    ap.add_argument("--bank-seconds", type=float, default=3.0)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--polish", type=int, default=1)
    ap.add_argument("--unroll", type=int, default=4)
    ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--kappa", type=float, default=1.0, help="complementarity weight")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--rollout-check", type=float, default=4.0, help="seconds of pool / wave tank after training")
    ap.add_argument("--rollout-count", type=int, default=1800)
    ap.add_argument("--output", default="../results/lambda_init/smoke")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    names = args.scenes.split(",")
    t0 = time.time()
    bank = build_bank(names, args.count_min, args.count_max, args.per_scene + args.eval_per_scene, args.gamma,
                      args.polish, args.bank_seconds, rng, device)
    rng.shuffle(bank)
    by_name = {}
    for e in bank:
        by_name.setdefault(e["name"], []).append(e)
    bank_eval = [e for name in names for e in by_name.get(name, [])[:args.eval_per_scene]]
    bank_train = [e for name in names for e in by_name.get(name, [])[args.eval_per_scene:]]
    for e in bank:
        e["v_teacher"] = teacher_velocity(e, args.gamma, args.unroll, device)
    lam_scale = torch.cat([e["lam"] / e["scene"].spacing ** 2 for e in bank])
    out_scale = 0.25 * lam_scale.abs().mean().item()
    print(f"bank {len(bank_train)} train / {len(bank_eval)} eval states in {time.time() - t0:.0f} s; "
          f"|Lambda|/s^2 mean {lam_scale.abs().mean():.4f} p99 {lam_scale.abs().quantile(0.99):.4f}; "
          f"out_scale {out_scale:.4f}", flush=True)

    net = Initialiser(args.width, out_scale).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    learned = PBFOptions(iterations=args.polish, warm_gamma=args.gamma)
    arms = [("cold 4x%d (net off, no warm start)" % (1 + args.polish), PBFOptions(iterations=1 + args.polish), False),
            ("warm %.1f + 4x%d (deterministic control)" % (args.gamma, args.polish), learned, False),
            ("warm %.1f + 4x%d (matched-cost control)" % (args.gamma, 1 + args.polish),
             PBFOptions(iterations=1 + args.polish, warm_gamma=args.gamma), False),
            ("learned + 4x%d" % args.polish, learned, True)]
    before = evaluate(bank_eval, arms, net, args, device)
    print("eval before:", json.dumps(before), flush=True)
    curve = []
    t1 = time.time()
    for step in range(1, args.steps + 1):
        e = rng.choice(bank_train)
        sim, rec = unroll(e, learned, net, args.unroll, device)
        loss, parts = losses(sim, rec, e["v_teacher"], args.alpha, args.beta, args.kappa)
        opt.zero_grad()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0).item()
        opt.step()
        row = {"step": step, "loss": loss.item(), **parts, "grad": grad, "scene": e["name"]}
        curve.append(row)
        if not math.isfinite(loss.item()) or not math.isfinite(grad):
            print("non-finite loss/grad:", row, flush=True)
            break
        if step % 20 == 0:
            recent = curve[-20:]
            print(f"step {step} loss(20-avg) {sum(r['loss'] for r in recent) / 20:.4f} "
                  f"C {sum(r['C'] for r in recent) / 20:.4f} div {sum(r['div'] for r in recent) / 20:.4f} "
                  f"teach {sum(r['teach'] for r in recent) / 20:.4f} compl {sum(r['compl'] for r in recent) / 20:.4f} "
                  f"grad {grad:.3g} "
                  f"({time.time() - t1:.0f} s)", flush=True)
    after = evaluate(bank_eval, arms, net, args, device)
    print("eval after:", json.dumps(after), flush=True)
    torch.save({"state_dict": net.state_dict(), "args": vars(args), "out_scale": out_scale}, out / "initialiser.pt")
    summary = {"args": vars(args), "out_scale": out_scale, "eval_before": before, "eval_after": after}
    if args.rollout_check > 0:
        checks = []
        for name in ("pool", "wave_tank"):
            for label, opts, uses in arms:
                row = rollout_metrics(name, args.rollout_count, opts, net if uses else None, args.rollout_check,
                                      device)
                row["arm"] = label
                checks.append(row)
                print(json.dumps(row), flush=True)
        summary["rollout_check"] = checks
    (out / "curve.jsonl").write_text("\n".join(json.dumps(r) for r in curve) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


def rollout_metrics(name, count, opts, net, seconds, device):
    """Closed-loop check: pool RMS speed over the last second and mean C+; wave-tank mid amplitude from 2 s."""
    scene, sc = make_scene(name, count)
    sim = TorchPBF(scene, sc, device=device, options=opts)
    frames = int(seconds * HZ)
    speeds, gauges, cplus = [], [], []
    with torch.no_grad():
        for f in range(frames):
            sim.step(net)
            if not torch.isfinite(sim.x).all():
                return {"scene": name, "n": sim.n, "diverged_frame": f}
            cplus.append(sim.last_comp.mean().item())
            t = (f + 1) / HZ
            if name == "pool" and t > seconds - 1.0:
                speeds.append(sim.v.square().sum(1).mean().item())
            if name == "wave_tank" and t >= 2.0:
                gauges.append(gauge_height(sim.x, 0.75))
    row = {"scene": name, "n": sim.n, "C_plus_mean": sum(cplus[len(cplus) // 2:]) / (len(cplus) - len(cplus) // 2)}
    if speeds:
        row["pool_rms_mm_s"] = 1000 * math.sqrt(sum(speeds) / len(speeds))
    if gauges:
        row["wave_amp_mm"] = 1000 * math.sqrt(2) * torch.tensor(gauges).std().item()
    return row


if __name__ == "__main__":
    main()
