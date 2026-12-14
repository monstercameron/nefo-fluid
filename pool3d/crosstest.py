"""Cross-hatch coupling test: does a wave in one family of walls deflect into the other, are drop rings round, is the
water still conserved and calm? Runs the pool headless (no socket), one layout at a time; stop any other pool instance
first (GPU budget).

  python crosstest.py --slices 8 --xslices 8 --particles 1100 --xhead 0.4 [--crosshatch] [--seconds 30] [--rate 0.5]

--rate paces the frames like the server (1 = real time, 0.5 = half), so the test does not take the shared GPU from a
pool someone is watching.

Prints one JSON line:
- kick: walls along x (the z family) in the front-left quarter get +0.8 m/s along x (a paddle stroke in that family
  only); kinetic energy per particle of each family over the next 3 s (the other family starts at rest);
- ring: a ball dropped at the centre; the crest radius along x (z-walls nearest z = 0) and along z (x-walls nearest
  x = 0, or the z-walls' heights at the ball's column without cross-hatch) at fixed times after impact, and their ratio;
- calm: mean water height (bulk particle counts) and kinetic energy per particle over `seconds` with nothing dropped,
  first vs last second (volume drift, energy injection).
"""

import argparse
import json
import math
import time

import numpy as np
import torch

import server

FRAME = 1.0 / server.HZ


def heights(pool):
    """Per family [S, ncols] water height from the bulk particle counts of the last frame."""
    fb, out = pool.frames, []
    host = fb.host.numpy()
    for f, slot in zip(pool.families, fb.slots):
        if "ccnt" not in slot:
            return out
        out.append(host[slot["ccnt"]:slot["ccnt"] + f.S * f.ncols].reshape(f.S, f.ncols) * (f.spacing ** 2 / f.colw))
    return out


def energy(pool):
    """Mean kinetic energy per particle (0.5 |v|^2) of each family."""
    return [float(torch.stack([0.5 * (e.buffers["v"][:e.n] ** 2).sum(1).mean() for e in f.engines]).mean())
            for f in pool.families]


PACE = [FRAME]


def run(pool, frames):
    for _ in range(frames):
        t = time.perf_counter()
        pool.frame_step()
        pool.frame += 1
        time.sleep(max(0.0, PACE[0] - (time.perf_counter() - t)))


def crest(profile, coords, centre, inner=0.12):
    """Distance from `centre` of the highest point of `profile` beyond `inner` (mean of both sides)."""
    d = np.abs(coords - centre)
    out = []
    for side in (coords < centre, coords > centre):
        m = side & (d > inner)
        if m.any():
            out.append(float(d[m][np.argmax(profile[m])]))
    return float(np.mean(out)) if out else math.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slices", type=int, default=8)
    ap.add_argument("--xslices", type=int, default=8)
    ap.add_argument("--particles", type=int, default=1800)
    ap.add_argument("--crosshatch", action="store_true")
    ap.add_argument("--xhead", type=float, default=0.4)
    ap.add_argument("--xcoupling", type=float, default=0.3)
    ap.add_argument("--coupling", type=float, default=0.06)
    ap.add_argument("--checkpoint", default="runs/fleet/e4-long/weights.pt")
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--rate", type=float, default=0.5)
    a = ap.parse_args()
    PACE[0] = FRAME / a.rate
    config = dict(server.DEFAULTS, slices=a.slices, xslices=a.xslices, particles=a.particles, crosshatch=a.crosshatch,
                  xhead=a.xhead, xcoupling=a.xcoupling, coupling=a.coupling, checkpoint=a.checkpoint, K=a.K)
    pool = server.Pool(lambda message: None, config)
    pool.build()
    result = {"layout": f"{a.slices}x{a.xslices}" if a.crosshatch else f"{a.slices} slices", "particles": a.particles,
              "n": [f.S * f.n for f in pool.families], "xhead": a.xhead if a.crosshatch else None}
    run(pool, 120)                                   # settle 2 s

    # calm: volume and energy over `seconds`
    sec = int(server.HZ)
    h0 = [float(h.mean()) for h in heights(pool)]
    e_first = []
    for _ in range(sec):
        run(pool, 1)
        e_first.append(energy(pool))
    run(pool, max(0, int(a.seconds * sec) - 2 * sec))
    e_last = []
    for _ in range(sec):
        run(pool, 1)
        e_last.append(energy(pool))
    h1 = [float(h.mean()) for h in heights(pool)]
    result["calm"] = {"height_mm": [[round(1000 * x, 3) for x in h0], [round(1000 * x, 3) for x in h1]],
                      "ke_first_s": [round(float(x), 6) for x in np.mean(e_first, 0)],
                      "ke_last_s": [round(float(x), 6) for x in np.mean(e_last, 0)],
                      "sim_ms": round(float(np.mean(pool.sim_ms)), 2) if pool.sim_ms else None}

    # kick: the z family only, front-left quarter, +0.8 m/s along x
    fz = pool.families[0]
    for e, plane in zip(fz.engines, fz.planes):
        if plane <= 0:
            continue
        x, v, pv = e.buffers["x"][:e.n], e.buffers["v"][:e.n], e.buffers["pv"][:e.n]
        m = (x[:, 0] + fz.origin) < -0.2
        v[m, 0] += 0.8
        pv[m, 0] += 0.8
    trace = []
    for k in range(3 * sec):
        run(pool, 1)
        if k % 15 == 14:
            trace.append([round((k + 1) * FRAME, 2)] + [round(x, 6) for x in energy(pool)])
    result["kick"] = trace
    run(pool, 6 * sec)                               # let it calm down again

    # ring: ball at the centre
    base = [h.copy() for h in heights(pool)]
    pool.drop({"kind": "ball", "x": 0.0, "z": 0.0})
    impact = None
    rings = []
    for k in range(3 * sec):
        run(pool, 1)
        b = pool.bodies
        if impact is None and len(b) and b.pos[0, 1] - 0.075 < server.WATER_H:
            impact = k
        if impact is not None and k - impact in (int(0.3 * sec), int(0.5 * sec), int(0.7 * sec)):
            hs = [h - b0 for h, b0 in zip(heights(pool), base)]
            fz = pool.families[0]
            xs = fz.origin + (np.arange(fz.ncols) + 0.5) * fz.colw
            near = np.argsort(np.abs(np.array(fz.planes)))[:2]
            rx = crest(hs[0][near].mean(0), xs, 0.0)
            if len(pool.families) > 1:
                fx = pool.families[1]
                zs = fx.origin + (np.arange(fx.ncols) + 0.5) * fx.colw
                nearx = np.argsort(np.abs(np.array(fx.planes)))[:2]
                rz = crest(hs[1][nearx].mean(0), zs, 0.0)
            else:
                col = int((0.0 - fz.origin) / fz.colw)
                rz = crest(hs[0][:, col - 1:col + 2].mean(1), np.array(fz.planes), 0.0, inner=0.0)
            rings.append({"t": round((k - impact) * FRAME, 2), "rx": round(rx, 3), "rz": round(rz, 3),
                          "aspect": round(rx / rz, 2) if rz and rz > 0 else None})
    result["ring"] = rings
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
