"""Visual-gate gallery for one learned candidate: side-by-side clips, contact sheets and over-damping metrics.

Per scene, four cells simulated by energy_bench.run itself (same scenes, k_water, seed-0 start and stepper as the
energy bench; energy_bench.mechanical is wrapped to record every state, as limiter_clip.py does):
  1. the reference: the exact implicit-Euler step (L-BFGS to tolerance), or --reference jacobi300 (300 classical
     Gauss-Newton-Jacobi iterations per step, labelled as such) when the exact step is too slow;
  2. the candidate at K5+J1;  3. the candidate at K3+J1;  4. an older baseline at K5+J1 (contrast);
  5. optionally (--control) a matched-control checkpoint at K5+J1.
Outputs in --out: <scene>.mp4 (2x2, 60 fps, real time), <scene>_sheet.png (one row per cell, columns at --sheet-times)
and metrics.json (energy_bench's row per cell plus the over-damping and compression measurements below).
Recordings are cached in --cache (npz per scene and cell) and reused, so cells can be simulated by parallel workers
(--cells ... --no-render) and drawn by a final pass (--cells none).

Over-damping measurements (from the recorded positions, all frames from t = 0):
  wave tanks  surface gauges (p95 height of a 10 cm column, as energy_bench) at x = 0.30 and 0.75 m: arrival time at
              the mid gauge (first |h - h(0)| > 5 mm), the first crest there (height above h(0), time), and the
              amplitude sqrt(2) std from 2 s on at both gauges;
  u_tube      d(t) = left minus right arm level: zero-crossing times, the period (twice the mean crossing interval)
              and the |d| peak of each half swing (amplitude decay);
  dambreak    front at 0.5 s: max and p99 of x;
  every scene compression C (ep.state_compression, wall fill included): p99 over particles per frame, reported as the
              median and max over frames and the median over the last 3 s.

Usage (from sim/): python candidate_gallery.py --weights ../runs/fleet/ffC-full-nbhd/weights.pt
        --baseline ../runs/ckpt/e5-b3-long.pt --out ../results/candidates/ffC-full-nbhd
        --cache ../runs/candidates-cache/ffC-full-nbhd [--scenes pool,dambreak,...] [--reference exact|jacobi300]
        [--cells ref,candK5,candK3,baseK5] [--no-render] [--device cpu --threads 2]
"""

import argparse
import json
import math
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import energy_bench
import scenarios
from bench import load_network
from render_clip import BOLD, COLORS, FONT, particle_colors

HZ = energy_bench.HZ
WORLD_H = 1.1
SCENES = ("pool", "dambreak", "u_tube", "wave_tank_gentle", "wave_tank", "drop", "oil_water", "honey_water", "pipe",
          "sluice", "weir", "fountain", "hourglass")
OIL_RGB, HONEY_RGB = np.array([250, 200, 70]), np.array([190, 110, 30])
ARRIVAL_M = 0.005


class JacobiOnly:
    """Stands in for a network in energy_bench.run: with K = 0 make_stepper never calls it, so the step is J classical
    Jacobi iterations (run treats network=None as the exact solver)."""


def record(network, scene, k, jacobi, seconds, scenario, device):
    frames = {"pos": [], "comp": [], "energy": []}
    original = energy_bench.mechanical

    def recording_mechanical(ep):
        e = original(ep)
        frames["pos"].append(ep.x.cpu().numpy().astype(np.float32))
        frames["comp"].append(ep.state_compression().cpu().numpy().astype(np.float16))
        frames["energy"].append(e)
        if "mass" not in frames:
            frames["mass"] = energy_bench.masses(ep).cpu().numpy().astype(np.float32)
        return e

    energy_bench.mechanical = recording_mechanical
    start = time.perf_counter()
    try:
        row = energy_bench.run(network, scene, k, seconds, jacobi, 1.0, "none", device, scenario=scenario)
    finally:
        energy_bench.mechanical = original
    wall = time.perf_counter() - start
    out = {key: np.asarray(value) for key, value in frames.items()}
    out["row"] = np.asarray(json.dumps(row))
    out["wall_s_per_frame"] = np.asarray(wall / max(len(frames["pos"]) - 1, 1))
    return out


def gauge(pos, station, half_width=energy_bench.WAVE_GAUGE):
    column = pos[np.abs(pos[:, 0] - station) < half_width, 1]
    return float(np.percentile(column, 95)) if len(column) >= 5 else 0.0


def motion_metrics(name, pos, comp):
    """Over-damping and compression measurements of one recording (frames, n, 2)."""
    p99 = np.percentile(comp.astype(np.float32), 99, axis=1)
    tail = int(energy_bench.TAIL_SECONDS * HZ)
    out = {"comp_p99_median": round(float(np.median(p99)), 4), "comp_p99_max": round(float(p99.max()), 4),
           "comp_p99_tail": round(float(np.median(p99[-tail:])), 4),
           "mean_height_end": round(float(pos[-tail:, :, 1].mean()), 4)}
    if name in energy_bench.WAVE_STATIONS:
        near, mid = (np.array([gauge(p, s) for p in pos]) for s in energy_bench.WAVE_STATIONS[name])
        rise = np.nonzero(np.abs(mid - mid[0]) > ARRIVAL_M)[0]
        late = int(energy_bench.WAVE_FROM * HZ)
        crest = int(np.argmax(mid[: int(3 * HZ)]))
        out.update({"wave_arrival_mid_s": None if len(rise) == 0 else round(rise[0] / HZ, 3),
                    "wave_first_crest_mid_m": round(float(mid[crest] - mid[0]), 4),
                    "wave_first_crest_s": round(crest / HZ, 3),
                    "wave_amp_near_m": round(float(np.sqrt(2) * near[late:].std()), 4),
                    "wave_amp_mid_m": round(float(np.sqrt(2) * mid[late:].std()), 4),
                    "gauge_mid": [round(float(v), 4) for v in mid[::6]]})
    if name in energy_bench.U_TUBE_ARMS:
        (cl, wl), (cr, wr) = energy_bench.U_TUBE_ARMS[name]
        d = np.array([gauge(p, cl, wl) - gauge(p, cr, wr) for p in pos])
        sign = np.sign(d)
        crossings = [i for i in range(1, len(d)) if sign[i] != 0 and sign[i - 1] != 0 and sign[i] != sign[i - 1]]
        bounds = [0] + crossings + [len(d)]
        peaks = [round(float(np.abs(d[a:b]).max()), 4) for a, b in zip(bounds, bounds[1:])]
        out.update({"u_d0_m": round(float(d[0]), 4), "u_crossings_s": [round(c / HZ, 3) for c in crossings],
                    "u_period_s": round(2 * float(np.diff(crossings).mean()) / HZ, 3) if len(crossings) > 1 else None,
                    "u_half_swing_peaks_m": peaks, "u_d": [round(float(v), 4) for v in d[::6]]})
    if name == "dambreak":
        f = int(round(0.5 * HZ))
        out.update({"front_05s_max_m": round(float(pos[f, :, 0].max()), 4),
                    "front_05s_p99_m": round(float(np.percentile(pos[f, :, 0], 99)), 4)})
    return out


def colours(comp, mass):
    rgb = particle_colors(comp).astype(np.float32)
    rgb[np.isclose(mass, 0.8)] = OIL_RGB
    rgb[np.isclose(mass, 1.4)] = HONEY_RGB
    return rgb.astype(np.uint8)


def draw_obstacles(draw, rows, ox, floor, scale):
    for kind, a, b, c, d, e in rows:
        if b - (d if kind == 0 else 0) >= scenarios.LID - 1e-6:
            continue   # the lid above the drawn tank
        if kind == 0:
            ce, se = math.cos(e), math.sin(e)
            corners = [(a + ce * u - se * w, b + se * u + ce * w) for u, w in ((-c, -d), (c, -d), (c, d), (-c, d))]
            draw.polygon([(ox + x * scale, floor - y * scale) for x, y in corners], fill=(70, 78, 92))
        else:
            r = e * scale
            p, q = (ox + a * scale, floor - b * scale), (ox + c * scale, floor - d * scale)
            draw.line([p, q], fill=(70, 78, 92), width=max(1, int(round(2 * r))))
            for x, y in (p, q):
                draw.ellipse((x - r, y - r, x + r, y + r), fill=(70, 78, 92))


def draw_panel(draw, ox, oy, scale, tank, spacing, pos, rgb, obstacle_rows):
    floor = oy + WORLD_H * scale
    radius = max(0.8, 0.62 * spacing * scale)
    draw_obstacles(draw, obstacle_rows, ox, floor, scale)
    draw.line([(ox, oy), (ox, floor), (ox + tank * scale, floor), (ox + tank * scale, oy)], fill=(85, 96, 110), width=2)
    for x, y, c in zip(ox + pos[:, 0] * scale, floor - pos[:, 1] * scale, rgb):
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=tuple(int(v) for v in c))


def obstacles_at(scenario, t):
    return scenario.obstacles_at(t).tolist() if scenario is not None and scenario.scene.obstacles else []


def render(name, scene, scenario, results, labels, seconds, out_dir, sheet_times):
    tank, spacing = scene.tank_width, scene.spacing
    pw, draw_h = 640, 420
    scale = min((pw - 20) / tank, draw_h / WORLD_H)
    ph = int(WORLD_H * scale) + 50
    header = 40
    width, height = 2 * pw, (len(results) + 1) // 2 * ph + header
    width, height = width + width % 2, height + height % 2
    font, bold = ImageFont.truetype(FONT, 15), ImageFont.truetype(BOLD, 16)
    n = results[0]["pos"].shape[1]
    title = f"{name}: {n:,} particles, k_water 500, {HZ} Hz, real time (first cell = reference)"
    rgbs = [[colours(c.astype(np.float32), r["mass"]) for c in r["comp"]] for r in results]
    frames = int(round(seconds * HZ)) + 1
    writer = imageio.get_writer(str(out_dir / f"{name}.mp4"), fps=HZ, codec="libx264", quality=7, macro_block_size=2)
    for f in range(frames):
        image = Image.new("RGB", (width, height), (13, 17, 23))
        draw = ImageDraw.Draw(image)
        draw.text((14, 10), title, font=bold, fill=(216, 222, 230))
        rows = obstacles_at(scenario, f / HZ)
        for c, (result, (label, colour)) in enumerate(zip(results, labels)):
            ox, oy = (c % 2) * pw + 10, header + (c // 2) * ph + 46
            g = min(f, len(result["pos"]) - 1)
            draw_panel(draw, ox, oy, scale, tank, spacing, result["pos"][g], rgbs[c][g], rows)
            draw.text((ox, oy - 40), label, font=bold, fill=colour)
            note = f"t = {f / HZ:4.2f} s   E {result['energy'][g]:.3f} J/kg"
            if f > g:
                note = f"recording ends at t = {g / HZ:.2f} s (last frame held)"
            draw.text((ox, oy - 20), note, font=font, fill=(239, 83, 80) if f > g else (139, 150, 165))
        writer.append_data(np.asarray(image))
    writer.close()

    # contact sheet: one row per cell, one column per time
    tw, label_w, top = 420, 190, 34
    s_scale = min((tw - 12) / tank, 300 / WORLD_H)
    th = int(WORLD_H * s_scale) + 30
    sheet = Image.new("RGB", (label_w + tw * len(sheet_times), top + th * len(results)), (13, 17, 23))
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 8), f"{name}  ({n:,} particles, k_water 500, 60 Hz)", font=bold, fill=(216, 222, 230))
    small = ImageFont.truetype(FONT, 13)
    for j, t in enumerate(sheet_times):
        draw.text((label_w + j * tw + 6, top - 2), f"t = {t:g} s", font=bold, fill=(216, 222, 230))
    for c, (result, (label, colour)) in enumerate(zip(results, labels)):
        y0 = top + c * th
        for i, line in enumerate(label.split("  ")):
            draw.text((8, y0 + 24 + 18 * i), line, font=small, fill=colour)
        for j, t in enumerate(sheet_times):
            f = min(int(round(t * HZ)), len(result["pos"]) - 1)
            draw_panel(draw, label_w + j * tw + 6, y0 + 22, s_scale, tank, spacing, result["pos"][f], rgbs[c][f],
                       obstacles_at(scenario, f / HZ))
            if f < int(round(t * HZ)):
                draw.text((label_w + j * tw + 10, y0 + 26), f"(held: ends {f / HZ:g} s)", font=small,
                          fill=(239, 83, 80))
    sheet.save(out_dir / f"{name}_sheet.png", optimize=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--control", default="", help="optional matched-control checkpoint (a fifth cell, K5+J1)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--scenes", default=",".join(SCENES))
    parser.add_argument("--reference", default="exact", choices=["exact", "jacobi300"])
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--count", type=int, default=1800)
    parser.add_argument("--k-water", type=float, default=500.0)
    parser.add_argument("--sheet-times", default="0.5,2,4,8")
    parser.add_argument("--cells", default="ref,candK5,candK3,baseK5,ctrlK5", help="cells to simulate when not cached")
    parser.add_argument("--no-render", action="store_true", help="simulate and cache only (parallel workers)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    out_dir, cache = Path(args.out), Path(args.cache)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    names = args.scenes.split(",")
    wanted = args.cells.split(",")
    scenes = energy_bench.energy_scenes(names, args.count, args.k_water)
    candidate, baseline = load_network(args.weights, device), load_network(args.baseline, device)
    for network in (candidate, baseline):
        energy_bench.apply_variant(network, "plain")
    cand_name = Path(args.weights).parent.name
    base_name = Path(args.baseline).stem
    reference = (None, 0, 0, "exact (reference)  L-BFGS to tolerance") if args.reference == "exact" else \
        (JacobiOnly(), 0, 300, "reference: Jacobi-300  (exact too slow on laptop)")
    cells = [("ref", *reference, COLORS["ref"]),
             ("candK5", candidate, 5, 1, f"{cand_name}  K5+J1", COLORS["learned"]),
             ("candK3", candidate, 3, 1, f"{cand_name}  K3+J1", COLORS["jacobi"]),
             ("baseK5", baseline, 5, 1, f"{base_name}  K5+J1 (old baseline)", COLORS["pbf"])]
    if args.control:
        control = load_network(args.control, device)
        energy_bench.apply_variant(control, "plain")
        cells.append(("ctrlK5", control, 5, 1, f"{Path(args.control).parent.name}  K5+J1 (matched control)",
                      (186, 104, 200)))
    metrics_path = out_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for name in names:
        item = scenes[name]
        scenario = item if isinstance(item, scenarios.Scenario) else None
        scene = scenario.scene if scenario else item
        results, labels, scene_metrics = [], [], {}
        for tag, network, k, jacobi, label, colour in cells:
            suffix = f"_{args.reference}" if tag == "ref" else ""
            path = cache / f"{name}_{args.seconds:g}s_{tag}{suffix}.npz"
            if path.exists():
                result = dict(np.load(path))
            elif tag in wanted:
                result = record(network, scene, k, jacobi, args.seconds, scenario, device)
                np.savez(path, **result)
                print(json.dumps({"scene": name, "cell": tag, "saved": str(path),
                                  "wall_s_per_frame": round(float(result["wall_s_per_frame"]), 3)}), flush=True)
            else:
                continue
            if args.no_render:
                continue
            entry = {"label": label, "bench": json.loads(str(result["row"])),
                     "wall_s_per_frame": round(float(result["wall_s_per_frame"]), 4),
                     **motion_metrics(name, result["pos"], result["comp"])}
            print(json.dumps({"scene": name, "cell": tag, **{key: value for key, value in entry.items()
                                                              if key not in ("gauge_mid", "u_d")}}), flush=True)
            scene_metrics[tag] = entry
            results.append(result)
            labels.append((label, colour))
        if args.no_render or len(results) < len(cells):
            continue
        render(name, scene, scenario, results, labels, args.seconds, out_dir,
               [float(t) for t in args.sheet_times.split(",")])
        metrics[name] = scene_metrics
        metrics_path.write_text(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
