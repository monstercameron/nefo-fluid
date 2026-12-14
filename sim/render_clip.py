"""Render exported rollouts (viewer/data/<scene>) to an MP4: one panel per method, coloured by compression."""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
COLORS = {"learned": (79, 195, 247), "ref": (129, 199, 132), "jacobi": (255, 183, 77), "pbf": (239, 83, 80)}


def method_color(method_id):
    if method_id.startswith("learned"):
        return COLORS["ref"] if method_id.endswith("100") else COLORS["learned"]
    return COLORS["jacobi"] if method_id.startswith("jacobi") else COLORS["pbf"]


def particle_colors(c, value_range=0.02):
    t = np.clip(c / value_range, -1, 1)[:, None]
    rest = np.array([219, 237, 255])
    sparse = np.array([41, 120, 217])
    squeezed = np.array([242, 56, 51])
    return np.where(t < 0, rest + (sparse - rest) * -t, rest + (squeezed - rest) * t).astype(np.uint8)


def draw_tank(draw, ox, oy, tank, world_h, scale, radius, pos, comp):
    """One panel as main() draws it: tank walls from (ox, oy) down to the floor, particles coloured by compression."""
    floor = oy + world_h * scale
    draw.line([(ox, oy), (ox, floor), (ox + tank * scale, floor), (ox + tank * scale, oy)], fill=(85, 96, 110), width=2)
    for x, y, c in zip(ox + pos[:, 0] * scale, floor - pos[:, 1] * scale, particle_colors(comp)):
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=tuple(c))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="../viewer/data/dambreak")
    parser.add_argument("--output", required=True)
    parser.add_argument("--title", default="")
    parser.add_argument("--panel-width", type=int, default=640)
    args = parser.parse_args()

    data = Path(args.data)
    meta = json.loads((data / "meta.json").read_text())
    n, frames = meta["scene"]["particles"], meta["frames"]
    tank, spacing, dt = meta["scene"]["tank_width"], meta["scene"]["spacing"], meta["scene"]["dt"]
    methods = meta["methods"]
    world_h = 1.1
    pw = args.panel_width
    scale = (pw - 20) / tank
    ph = int(world_h * scale) + 50
    cols = 2 if len(methods) > 1 else 1
    rows = (len(methods) + cols - 1) // cols
    header = 40 if args.title else 0
    width, height = cols * pw, rows * ph + header
    width, height = width + width % 2, height + height % 2
    radius = max(1.0, 0.62 * spacing * scale)
    font, bold = ImageFont.truetype(FONT, 15), ImageFont.truetype(BOLD, 16)

    series = []
    for m in methods:
        pos = np.fromfile(data / f"{m['id']}.pos.f32", dtype=np.float32).reshape(frames, n, 2)
        comp = np.fromfile(data / f"{m['id']}.c.f16", dtype=np.float16).reshape(frames, n).astype(np.float32)
        series.append((m, pos, comp))

    writer = imageio.get_writer(args.output, fps=round(1 / (meta["record_every"] * dt)), codec="libx264",
                                quality=8, macro_block_size=2)
    for f in range(frames):
        image = Image.new("RGB", (width, height), (13, 17, 23))
        draw = ImageDraw.Draw(image)
        if args.title:
            draw.text((14, 10), args.title, font=bold, fill=(216, 222, 230))
        t = f * meta["record_every"] * dt
        for k, (m, pos, comp) in enumerate(series):
            ox, oy = (k % cols) * pw + 10, header + (k // cols) * ph + 46
            floor = oy + world_h * scale
            draw.line([(ox, oy), (ox, floor), (ox + tank * scale, floor), (ox + tank * scale, oy)], fill=(85, 96, 110), width=2)
            colors = particle_colors(comp[f])
            px = ox + pos[f, :, 0] * scale
            py = floor - pos[f, :, 1] * scale
            for x, y, c in zip(px, py, colors):
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=tuple(c))
            step = min(f * meta["record_every"], len(m["mean_compression"]) - 1)
            draw.text((ox, oy - 40), m["label"], font=bold, fill=method_color(m["id"]))
            status = f"t = {t:4.2f} s   density error {100 * m['mean_compression'][step]:.3f}%"
            failed = m.get("diverged_at") is not None and t >= m["diverged_at"]
            if failed:
                status = f"DIVERGED at t = {m['diverged_at']:.2f} s (frozen)"
            draw.text((ox, oy - 20), status, font=font, fill=(239, 83, 80) if failed else (139, 150, 165))
        writer.append_data(np.asarray(image))
    writer.close()
    print(json.dumps({"clip": args.output, "frames": frames, "size": [width, height]}))


if __name__ == "__main__":
    main()
