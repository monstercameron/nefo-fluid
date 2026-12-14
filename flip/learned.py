"""The learned pressure correction (design: review/flip-learned-poisson-design.md). Phase A: model, loss, inference
timing and a smoke test only; no real training here.

    python flip/learned.py --time              inference ms of the candidate nets at every grid (CUDA graph)
    python flip/learned.py --smoke [--steps N]  a few hundred steps on the 20K systems: does the pipeline learn?

The net maps the warm start's residual and the cell geometry to a correction of the warm start:
  inputs  (per cell)  r0 / s       r0 = b - A q_warm, s = rms of r0 over liquid cells (the map is linear in r0, so
                                   the scale is taken out and put back: the net is exactly scale-equivariant)
                      liquid, solid, air (0/1), D h^2 (the ghost-fluid / open-top part of the diagonal, carries theta),
                      W_d h^2 for the 6 faces (0 / 1: which faces are open)
  output              d: q = q_warm + s h^2 d on liquid cells, then `sweeps` red-black GS sweeps
  loss                the energy norm of the final error, ||q - q*||_A^2 / ||q_warm - q*||_A^2, written without q*:
                      E(q) = q.A q / 2 - b.q, (E(q) - E(q*)) / (E(q_warm) - E(q*)) (q* only normalises), plus a
                      small residual term so the sweeps' high frequencies stay honest
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as Fn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import poisson as P  # noqa: E402

IN_CH = 11


def features(sys: P.System, q_warm: torch.Tensor):
    """Net input [C, z, y, x], the residual scale s and h^2 (inverse of the 1/h^2 stencil scale)."""
    g = sys.grid
    h2 = min(g.hx, g.hy, g.hz) ** 2
    r0 = torch.where(sys.liquid, sys.b - P.apply_A(sys, q_warm), torch.zeros_like(q_warm))
    s = torch.sqrt((r0 * r0).sum() / sys.liquid.sum().clamp(min=1)).clamp(min=1e-20)
    liq = sys.liquid.float()
    solid = (sys.ctype >= 2).float()
    air = (sys.ctype == P.T_AIR).float()
    x = torch.cat([(r0 / s)[None], liq[None], solid[None], air[None], (sys.dirichlet() * h2)[None], sys.W * h2])
    return x.float(), s, h2


class UNet3(nn.Module):
    """A small 3-level 3D U-Net (3x3x3 convs, stride-2 down, trilinear up, additive skips)."""

    def __init__(self, c=(8, 16, 32), cin=IN_CH):
        super().__init__()
        c0, c1, c2 = c
        self.e0 = nn.Sequential(nn.Conv3d(cin, c0, 3, padding=1), nn.GELU(), nn.Conv3d(c0, c0, 3, padding=1), nn.GELU())
        self.d1 = nn.Conv3d(c0, c1, 3, stride=2, padding=1)
        self.e1 = nn.Sequential(nn.GELU(), nn.Conv3d(c1, c1, 3, padding=1), nn.GELU())
        self.d2 = nn.Conv3d(c1, c2, 3, stride=2, padding=1)
        self.e2 = nn.Sequential(nn.GELU(), nn.Conv3d(c2, c2, 3, padding=1), nn.GELU(), nn.Conv3d(c2, c1, 1))
        self.u1 = nn.Sequential(nn.Conv3d(c1, c1, 3, padding=1), nn.GELU(), nn.Conv3d(c1, c0, 1))
        self.u0 = nn.Sequential(nn.Conv3d(c0, c0, 3, padding=1), nn.GELU(), nn.Conv3d(c0, 1, 1))

    def forward(self, x):
        a0 = self.e0(x)
        a1 = self.e1(self.d1(a0))
        a2 = self.e2(self.d2(a1))
        b1 = self.u1(a1 + Fn.interpolate(a2, size=a1.shape[2:], mode="trilinear", align_corners=False))
        return self.u0(a0 + Fn.interpolate(b1, size=a0.shape[2:], mode="trilinear", align_corners=False))


def rbgs_t(sys: P.System, q, n):
    """Differentiable red-black GS sweeps (omega 1) on the SPD form."""
    g = sys.grid
    z, y, x = torch.meshgrid(*(torch.arange(k, device=q.device) for k in g.shape), indexing="ij")
    red = (((x + y + z) & 1) == 0) & sys.liquid
    black = (((x + y + z) & 1) == 1) & sys.liquid
    for _ in range(n):
        for m in (red, black):
            q = torch.where(m, (sys.b + P.neighbour_sum(sys, q)) / sys.dg, q)
    return q


def energy(sys, q):
    return 0.5 * (q * P.apply_A(sys, q)).sum() - (sys.b * q).sum()


def corrected(net, sys, q_warm, sweeps):
    x, s, h2 = features(sys, q_warm)
    d = net(x[None])[0, 0]
    q = torch.where(sys.liquid, q_warm + s * h2 * d, q_warm)
    return rbgs_t(sys, q, sweeps)


def loss_fn(sys, q, q_warm, q_exact, lam=0.1):
    e_ex = energy(sys, q_exact)
    rel_e = (energy(sys, q) - e_ex) / (energy(sys, q_warm) - e_ex).clamp(min=1e-30)
    r = torch.where(sys.liquid, sys.b - P.apply_A(sys, q), torch.zeros_like(q))
    r0 = torch.where(sys.liquid, sys.b - P.apply_A(sys, q_warm), torch.zeros_like(q))
    rel_r = (r * r).sum() / (r0 * r0).sum().clamp(min=1e-30)
    return rel_e + lam * rel_r, rel_e, rel_r


def flops(net, shape):
    """Multiply-adds x 2 of the convolutions at one grid."""
    tot = 0
    hooks = []

    def hook(m, i, o):
        nonlocal tot
        k = m.kernel_size[0] * m.kernel_size[1] * m.kernel_size[2]
        tot += 2 * o.numel() * k * m.in_channels

    for m in net.modules():
        if isinstance(m, nn.Conv3d):
            hooks.append(m.register_forward_hook(hook))
    with torch.no_grad():
        net(torch.zeros((1, IN_CH) + shape))
    for h in hooks:
        h.remove()
    return tot


def time_inference(grids, widths=((4, 8, 16), (8, 16, 32), (16, 32, 64))):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import solvers as S
    for c in widths:
        for tag, shape in grids:
            net = UNet3(c).eval()
            fl = flops(net, shape)
            out = []
            for dtype in (torch.float32, torch.float16):
                n2 = UNet3(c).cuda().to(dtype).eval()
                x = torch.zeros((1, IN_CH) + shape, device="cuda", dtype=dtype)
                with torch.no_grad():
                    ms, mn, _ = S.time_graph(lambda: n2(x), reps=100)
                out.append(f"{'fp32' if dtype == torch.float32 else 'fp16'} {ms:.3f} ms")
            print(f"UNet3{c} {tag} {shape}: {fl / 1e9:.2f} GFLOP, {sum(p.numel() for p in net.parameters())} params, "
                  + ", ".join(out), flush=True)


def smoke(steps, data="runs/debug/flip/data/n20000.pt", sweeps=2):
    import dataset
    torch.manual_seed(0)
    g, items = dataset.load(data, dev="cuda")
    test = items[::5]
    train = [it for i, it in enumerate(items) if i % 5]
    net = UNet3((8, 16, 32)).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)

    def evaluate():
        with torch.no_grad():
            v = [loss_fn(it["sys"], corrected(net, it["sys"], it["q_warm"], sweeps), it["q_warm"], it["q_exact"])[1]
                 for it in test]
            base = [loss_fn(it["sys"], rbgs_t(it["sys"], it["q_warm"], sweeps), it["q_warm"], it["q_exact"])[1]
                    for it in test]
        return float(torch.stack(v).median()), float(torch.stack(base).median())

    e0, b0 = evaluate()
    print(f"smoke: {len(train)} train / {len(test)} test systems at {g.nx}x{g.ny}x{g.nz}; held-out energy error ratio "
          f"before training {e0:.3f} (RBGS-{sweeps} alone: {b0:.3f})", flush=True)
    t0 = time.time()
    for k in range(steps):
        it = train[k % len(train)]
        q = corrected(net, it["sys"], it["q_warm"], sweeps)
        L, re, rr = loss_fn(it["sys"], q, it["q_warm"], it["q_exact"])
        opt.zero_grad()
        L.backward()
        opt.step()
        if (k + 1) % max(1, steps // 5) == 0:
            e, _ = evaluate()
            print(f"  step {k + 1}: train loss {float(L):.3f}, held-out energy error ratio {e:.3f}", flush=True)
    print(f"smoke done in {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=300)
    a = ap.parse_args()
    if a.time:
        grids = []
        for n in (20000, 35000, 50000, 154440, 400000):
            L = P.layout(n)
            grids.append((f"n{n}", (L["nz"], L["ny"], L["nx"])))
        time_inference(grids)
    if a.smoke:
        smoke(a.steps)


if __name__ == "__main__":
    main()
