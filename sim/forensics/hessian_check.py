"""Is the step energy convex where the pool sits? Dense Hessian of U (density + wall penalty, the stored potential)
at the relaxed 1,800-particle pool and at the churned pool, from batched Hessian-vector products; eigenvalues in
units of the inertia Hessian 1/dt^2 (Hess Phi = I/dt^2 + Hess U, so an eigenvalue of Hess U below -1 makes the
implicit-Euler step energy Phi non-convex: no unique minimiser, no dissipation guarantee).

Usage (from sim/): python forensics/hessian_check.py
"""

import json

import torch
from torch.func import jvp, grad, vmap

from common import DEVICE, OUT, relaxed_pool, network, copy_state
from fluid import StepData, build_pairs, packed_energy


def u_hessian(ep, x):
    pairs = build_pairs(x, ep.params.h)
    zeros = torch.zeros(ep.n, device=DEVICE)
    fields = ep.node_fields()

    def u(flat):
        y = flat.view(-1, 2)
        return packed_energy(y, StepData(y.detach(), y.detach(), zeros, pairs, torch.zeros(len(pairs), device=DEVICE)),
                             fields).sum() - 0.5 / ep.params.dt ** 2 * (y - y.detach()).square().sum()

    # inertia term (x - x~)^2 with x~ = x.detach() has zero value and gradient at x but curvature 1/dt^2 per axis
    # (subtracted above, so u() is U only)
    flat = x.flatten()
    g = grad(u)

    def hvp(v):
        return jvp(g, (flat,), (v,))[1]

    eye = torch.eye(len(flat), device=DEVICE)
    rows = [vmap(hvp)(eye[i:i + 256]) for i in range(0, len(flat), 256)]
    h = torch.cat(rows)
    return 0.5 * (h + h.T)


@torch.no_grad()
def describe(ep, x, label):
    dt2 = ep.params.dt ** 2
    h = u_hessian(ep, x).double()
    lam, vec = torch.linalg.eigh(h)
    lam = lam * dt2
    mode = vec[:, 0].view(-1, 2).norm(dim=1).square()
    s, W = ep.params.spacing, ep.params.tank_width
    top = mode.argsort(descending=True)[:20]
    where = x[top].cpu().tolist()
    out = {"label": label, "min_eig_U_dt2": float(lam[0]), "n_below_minus1": int((lam < -1).sum()),
           "n_negative": int((lam < 0).sum()), "lowest10": lam[:10].tolist(),
           "lowest_mode_participation": float(1.0 / mode.square().sum() / len(mode)),
           "lowest_mode_top20_positions": [[round(a, 4), round(b, 4)] for a, b in where],
           "max_eig_U_dt2": float(lam[-1])}
    print(json.dumps({k: v for k, v in out.items() if k != "lowest_mode_top20_positions"}), flush=True)
    return out


def main():
    rest = relaxed_pool()
    results = [describe(rest, rest.x, "relaxed pool (rest)")]
    s = torch.load(OUT / "state_churn_e5-b3-long.pt", map_location=DEVICE)
    ep = copy_state(rest, history=False)
    results.append(describe(ep, s["x"], "pool after 3 s of e5-b3-long K5+J1"))
    (OUT / "hessian_check.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
