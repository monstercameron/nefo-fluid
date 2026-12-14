"""Smoke training of the learned lambda initialiser inside classical PBF (design: review/lambda-init-design.md).

Arm under test, per substep: predict -> pairs -> density read -> pointwise MLP on the 12 features -> head (round 11,
N-invariant): Lambda0 = min(0, (gamma + 0.5 tanh a) Lambda_prev + tanh b (smooth(Lambda_prev) - Lambda_prev)
+ tanh c lambda_Jacobi), masked on particles with < 4 neighbours (zero-initialised last layer: step 0 is exactly the
deterministic warm-start control) -> one pressure-gradient move with Lambda0 -> `polish` classical PBF iterations.
Its cost is (1 + polish) lambda passes plus the MLP, so `--polish 1` is matched against classical 4 x 2.

Loss, over an unroll of `--unroll` substeps from a bank state (neighbour lists not differentiated):
    sum_substeps [ mean (C+_end / 0.01)^2 + alpha mean ((dt C-dot_end)+ / 0.01)^2 ] / unroll
    + beta mean w (Lambda0 - Lambda*)^2 / lunit^2      (Lambda*: converged projected solve with release from the same
                                                        x*(0); w = `--over` where Lambda0 < Lambda*, over-pressure)
    + kappa mean (Lambda-_end / s^2) (C-_end) / 1e-3      (complementarity: no pressure left on under-dense particles)
Bank: trajectories of the gallery (pool, dam break, U-tube, wave tank, pipe, hourglass, random obstacles), each at its
own random particle count, from warm-started classical rollouts at the arm's own cost (on-distribution for step 0).
Train and eval are split by trajectory, never by frame.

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

from fluid import Scene
from lam_pbf import FEATURES, HZ, PBFOptions, TorchPBF, make_scene, rollout
import scenarios

GALLERY = ("pool", "dambreak", "u_tube", "wave_tank", "pipe", "hourglass", "random")


class Initialiser(nn.Module):
    """Pointwise MLP: FEATURES -> width -> width -> 3 head coefficients (TorchPBF.substep), SiLU; last layer zero
    (step 0 = warm-start control)."""

    def __init__(self, width=24):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(FEATURES, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, sim, ctx):
        return {"raw": self.net(ctx["feats"]["x"])}


def bank_scene(name, count, rng):
    if name == "random":
        tank = rng.uniform(0.8, 1.6)
        width, height = tank * rng.uniform(0.3, 0.6), rng.uniform(0.3, 0.7)
        s = math.sqrt(width * height / count)
        obstacles = scenarios.random_obstacles(rng, tank, s)
        return Scene(tank_width=tank, blocks=[(0.0, 0.0, width, height, 0.0, 0.0)], spacing=s, jitter=0.05,
                     obstacles=obstacles), None
    return make_scene(name, count)


def build_bank(names, count_min, count_max, trajectories, per_traj, gamma, polish, seconds, rng, device):
    """Snapshots (scene, scenario, x, v, lam_acc, frame, traj) from warm-started classical 4 x (1 + polish) rollouts:
    `trajectories` per scene, each at its own random count and jitter seed."""
    bank = []
    for name in names:
        for t in range(trajectories):
            count = rng.randint(count_min, count_max)
            scene, sc = bank_scene(name, count, rng)
            sim = TorchPBF(scene, sc, device=device, options=PBFOptions(iterations=1 + polish, warm_gamma=gamma),
                           seed=rng.randrange(1 << 30))
            frames = int(seconds * HZ)
            takes = sorted(rng.sample(range(6, frames), per_traj))
            with torch.no_grad():
                for f in range(frames):
                    sim.step()
                    if not torch.isfinite(sim.x).all():
                        print(f"bank: {name} diverged at frame {f}", flush=True)
                        break
                    if f in takes:
                        bank.append({"name": name, "traj": t, "scene": scene, "scenario": sc, "x": sim.x.clone(),
                                     "v": sim.v.clone(), "lam": sim.lam_acc.clone(), "frame": sim.frame, "n": sim.n})
            print(f"bank: {name}#{t} n={sim.n} spacing={1000 * scene.spacing:.1f} mm, {len(takes)} states", flush=True)
    return bank


def unroll(entry, opts, net, unroll_substeps, device):
    """Run `unroll_substeps` substeps from a bank state; returns (sim, record)."""
    sim = TorchPBF(entry["scene"], entry["scenario"], device=device, options=opts)
    sim.load_state(entry["x"], entry["v"], entry["lam"])
    sim.frame = entry["frame"]
    record = {"want_star": net is not None or opts.warm_gamma > 0}
    for k in range(unroll_substeps):
        sim.substep(k % opts.substeps, net, record)
        if (k + 1) % opts.substeps == 0:
            sim.frame += 1
    return sim, record


def losses(sim, record, alpha, beta, kappa, over):
    """C+ tail, compressive divergence, the asymmetric distance of Lambda0 to the converged Lambda* (over-pressure
    weighted `over` x; round 11 P0: no 4 x 8 velocity teacher, which was biased against the ws + 4 x 2 bank), and
    complementarity: pressure (Lambda < 0) left on a particle that ends under-dense (C < 0) is over-pressure. Without
    it the one-sided C+ loss is minimised by inflating the fluid (smoke run 1: pool bulk C -3.4 %, level +3 %)."""
    c = torch.stack([(c.clamp_min(0) / 0.01).square().mean() for c in record["C_end"]]).mean()
    d = torch.stack([(r.clamp_min(0) / 0.01).square().mean() for r in record["div_end"]]).mean()
    s2 = sim.s ** 2
    cc = torch.stack([((-lam).clamp_min(0) / s2 * (-c).clamp_min(0)).mean() / 1e-3
                      for lam, c in zip(record["lam_end"], record["C_end"])]).mean()
    if record.get("lam_star"):
        terms = []
        for lam0, star in zip(record["lam0"], record["lam_star"]):
            e = (lam0 - star) / sim.lunit
            terms.append((torch.where(e < 0, over, 1.0) * e.square()).mean())
        st = torch.stack(terms).mean()
    else:
        st = 0 * c
    return c + alpha * d + beta * st + kappa * cc, {"C": c.item(), "div": d.item(), "star": float(st.detach()),
                                                    "compl": cc.item()}


def evaluate(bank_eval, arms, net, args, device):
    """Mean loss terms on the eval states for each arm: (label, PBFOptions, uses_net)."""
    out = {}
    for label, opts, uses_net in arms:
        tot = {"loss": 0.0, "C": 0.0, "div": 0.0, "star": 0.0, "compl": 0.0}
        for e in bank_eval:
            with torch.no_grad():
                sim, rec = unroll(e, opts, net if uses_net else None, args.unroll, device)
                loss, parts = losses(sim, rec, args.alpha, args.beta, args.kappa, args.over)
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
    ap.add_argument("--trajectories", type=int, default=3, help="per scene, each at its own count")
    ap.add_argument("--per-traj", type=int, default=5)
    ap.add_argument("--eval-trajectories", type=int, default=1, help="per scene, held out whole")
    ap.add_argument("--bank-seconds", type=float, default=3.0)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--polish", type=int, default=1)
    ap.add_argument("--unroll", type=int, default=4)
    ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=0.1, help="Lambda* distance weight")
    ap.add_argument("--over", type=float, default=4.0, help="over-pressure weight of the Lambda* distance")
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
    bank = build_bank(names, args.count_min, args.count_max, args.trajectories, args.per_traj, args.gamma,
                      args.polish, args.bank_seconds, rng, device)
    bank_eval = [e for e in bank if e["traj"] < args.eval_trajectories]
    bank_train = [e for e in bank if e["traj"] >= args.eval_trajectories]
    print(f"bank {len(bank_train)} train / {len(bank_eval)} eval states (split by trajectory) in "
          f"{time.time() - t0:.0f} s", flush=True)

    net = Initialiser(args.width).to(device)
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
        loss, parts = losses(sim, rec, args.alpha, args.beta, args.kappa, args.over)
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
                  f"star {sum(r['star'] for r in recent) / 20:.4f} compl {sum(r['compl'] for r in recent) / 20:.4f} "
                  f"grad {grad:.3g} "
                  f"({time.time() - t1:.0f} s)", flush=True)
    after = evaluate(bank_eval, arms, net, args, device)
    print("eval after:", json.dumps(after), flush=True)
    torch.save({"state_dict": net.state_dict(), "args": vars(args)}, out / "initialiser.pt")
    summary = {"args": vars(args), "eval_before": before, "eval_after": after}
    if args.rollout_check > 0:
        checks = []
        for name in ("pool", "wave_tank"):
            for label, opts, uses in arms:
                with torch.no_grad():
                    row = rollout(name, args.rollout_count, opts, initialiser=net if uses else None,
                                  seconds=args.rollout_check, device=device)
                row["arm"] = label
                checks.append(row)
                print(json.dumps(row), flush=True)
        summary["rollout_check"] = checks
    (out / "curve.jsonl").write_text("\n".join(json.dumps(r) for r in curve) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
