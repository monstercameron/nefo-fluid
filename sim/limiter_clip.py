"""2x2 comparison clip of the energy limiter: exact reference vs one learned checkpoint plain / limiter / limiter+damping.

Each cell is simulated by energy_bench.run itself (so the step, the limiter, the damping and the prepare_step call are
exactly the benchmark's); energy_bench.mechanical is wrapped to record every state it is called on (the start and
every step). Frames are drawn with render_clip.draw_tank, coloured by compression. 60 Hz sim, one frame per step,
played at 60 fps (real time).

The exact cell costs ~38 s per 60 Hz step on a fleet GPU, too slow for the laptop; --exact-cache plays the cached
exact rollout instead (sweep.reference_result's npz: same scene, same seed-0 start, same exact step). Its E is rebuilt
from the positions (implicit Euler: v = (x_new - x_old) / dt, v = 0 at the start); after the cache ends the last frame
is held and labelled.

Usage: python limiter_clip.py --scene dambreak --seconds 6 --output ../clips/limiter-compare.mp4
       [--weights ../runs/fleet/c3-2lvl/weights.pt] [--k 3] [--cache DIR] [--sheet out.jpg] [--exact-cache NPZ]
"""

import argparse
import json
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import energy_bench
from bench import isolated_fraction, load_network
from render_clip import BOLD, COLORS, FONT, draw_tank

HZ = energy_bench.HZ
TITLES = {"dambreak": "Dam break", "drop": "Block dropped onto a pool"}


def cells(name, k):
    """(label, colour, uses network, damp, limit); the first cell is always the exact solver."""
    return [
        ("exact (reference)   L-BFGS to convergence", COLORS["ref"], False, 1.0, False),
        (f"{name}  K={k}  plain", COLORS["learned"], True, 1.0, False),
        (f"{name}  K={k}  limiter", COLORS["jacobi"], True, 1.0, True),
        (f"{name}  K={k}  limiter + damping 0.99", COLORS["pbf"], True, 0.99, True),
    ]


def record(network, scene, k, seconds, damp, limit, device):
    frames = {"pos": [], "comp": [], "spray": [], "height": [], "energy": []}
    original = energy_bench.mechanical

    def recording_mechanical(ep):
        e = original(ep)
        frames["pos"].append(ep.x.cpu().numpy().astype(np.float32))
        frames["comp"].append(ep.state_compression().cpu().numpy().astype(np.float16))
        frames["spray"].append(float(isolated_fraction(ep)))
        frames["height"].append(float(ep.x[:, 1].mean()))
        frames["energy"].append(e)
        return e

    energy_bench.mechanical = recording_mechanical
    try:
        summary = energy_bench.run(network, scene, k, seconds, 0, damp, limit, device)
    finally:
        energy_bench.mechanical = original
    out = {key: np.asarray(value) for key, value in frames.items()}
    out["summary"] = np.asarray(json.dumps(summary))
    return out


def from_exact_cache(path):
    d = np.load(path, allow_pickle=True)
    pos = d["positions"].astype(np.float32)
    v = np.concatenate([np.zeros_like(pos[:1]), np.diff(pos, axis=0) * HZ])
    energy = 0.5 * np.square(v).sum(2).mean(1) + energy_bench.G * pos[:, :, 1].mean(1)
    return {"pos": pos, "comp": d["compression"], "spray": d["isolated_fraction"], "height": d["mean_height"],
            "energy": energy, "summary": np.asarray(json.dumps({"source": str(path)})),
            "end_note": np.asarray(f"exact cache ends at t = {(len(pos) - 1) / HZ:.2f} s (last frame held)")}


def render(scene_name, scene, results, labels, seconds, output, sheet):
    tank, spacing, world_h = scene.tank_width, scene.spacing, 1.1
    pw = 640
    scale = (pw - 20) / tank
    ph = int(world_h * scale) + 50
    header = 40
    width, height = 2 * pw, 2 * ph + header
    width, height = width + width % 2, height + height % 2
    radius = max(1.0, 0.62 * spacing * scale)
    font, bold = ImageFont.truetype(FONT, 15), ImageFont.truetype(BOLD, 16)
    n = results[0]["pos"].shape[1]
    title = f"{TITLES[scene_name]}, {n:,} particles, {HZ} Hz sim, real time: does the energy limiter kill real motion?"
    frames = int(round(seconds * HZ)) + 1
    sheet_times = [0.25 * (i + 1) for i in range(24)]
    sheet_frames = {int(round(t * HZ)) for t in sheet_times}
    tiles = []
    writer = imageio.get_writer(output, fps=HZ, codec="libx264", quality=8, macro_block_size=2)
    for f in range(frames):
        image = Image.new("RGB", (width, height), (13, 17, 23))
        draw = ImageDraw.Draw(image)
        draw.text((14, 10), title, font=bold, fill=(216, 222, 230))
        t = f / HZ
        for c, (result, (label, colour)) in enumerate(zip(results, labels)):
            ox, oy = (c % 2) * pw + 10, header + (c // 2) * ph + 46
            last = len(result["pos"]) - 1
            g = min(f, last)
            draw_tank(draw, ox, oy, tank, world_h, scale, radius, result["pos"][g], result["comp"][g].astype(np.float32))
            draw.text((ox, oy - 40), label, font=bold, fill=colour)
            status = (f"t = {t:4.2f} s   spray {100 * result['spray'][g]:4.1f}%   "
                      f"mean height {result['height'][g]:.3f} m   E {result['energy'][g]:.3f} J/kg")
            held = f > last
            if held:
                status = str(result["end_note"]) if "end_note" in result else f"DIVERGED at t = {last / HZ:.2f} s (frozen)"
            draw.text((ox, oy - 20), status, font=font, fill=(239, 83, 80) if held else (139, 150, 165))
        writer.append_data(np.asarray(image))
        if f in sheet_frames:
            tiles.append(image.resize((width // 2, height // 2), Image.LANCZOS))
    writer.close()
    if sheet and tiles:
        tw, th = tiles[0].size
        contact = Image.new("RGB", (4 * tw, 6 * th), (0, 0, 0))
        for i, tile in enumerate(tiles):
            contact.paste(tile, ((i % 4) * tw, (i // 4) * th))
        contact.save(sheet, quality=88)
    return {"clip": output, "frames": frames, "size": [width, height], "sheet": sheet}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="dambreak", choices=["dambreak", "drop"])
    parser.add_argument("--weights", default="../runs/fleet/c3-2lvl/weights.pt")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sheet", default="")
    parser.add_argument("--cache", default="", help="directory for per-cell recordings (reused if present)")
    parser.add_argument("--exact-cache", default="", help="cached exact rollout npz for the first cell")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scene = energy_bench.energy_scenes()[args.scene]
    name = args.weights.rstrip("/").split("/")[-2]
    network = load_network(args.weights, device)
    results, labels = [], []
    for c, (label, colour, learned, damp, limit) in enumerate(cells(name, args.k)):
        path = Path(args.cache) / f"{args.scene}_{args.seconds:g}s_cell{c}.npz" if args.cache else None
        if c == 0 and args.exact_cache:
            result = from_exact_cache(args.exact_cache)
            start = energy_bench.Episode(scene, device, generator=torch.Generator().manual_seed(0)).x.cpu().numpy()
            assert np.allclose(start, result["pos"][0], atol=1e-6), "exact cache has a different start state"
            label = f"exact (reference, cached {(len(result['pos']) - 1) / HZ:.0f} s)   L-BFGS to convergence"
        elif path and path.exists():
            result = dict(np.load(path))
        else:
            start = time.perf_counter()
            result = record(network if learned else None, scene, args.k, args.seconds, damp, limit, device)
            print(json.dumps({"cell": label, "sim_seconds": round(time.perf_counter() - start, 1)}), flush=True)
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(path, **result)
        final = {"spray_pct": round(100 * float(result["spray"][-1]), 2), "height": round(float(result["height"][-1]), 4),
                 "E": round(float(result["energy"][-1]), 4)}
        print(json.dumps({"cell": label, "final": final, "bench": json.loads(str(result["summary"]))}), flush=True)
        results.append(result)
        labels.append((label, colour))
    print(json.dumps(render(args.scene, scene, results, labels, args.seconds, args.output, args.sheet)), flush=True)


if __name__ == "__main__":
    main()
