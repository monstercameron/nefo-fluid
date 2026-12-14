"""Minimal PIL plots (the venv has no matplotlib): particle scatter coloured by a value, overlaid histograms and
line charts. Colours: a red/blue diverging scale for signed values (red = injects energy)."""

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    FONT = ImageFont.truetype("DejaVuSans.ttf", 14)
    SMALL = ImageFont.truetype("DejaVuSans.ttf", 11)
except OSError:
    FONT = SMALL = ImageFont.load_default()

SERIES = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (148, 103, 189), (255, 127, 14), (23, 190, 207)]


def diverging(t):
    """t in [-1, 1] -> RGB: blue (-1), light grey (0), red (+1)."""
    t = max(-1.0, min(1.0, t))
    grey = np.array([225, 225, 225])
    end = np.array([178, 24, 43]) if t > 0 else np.array([33, 102, 172])
    return tuple(int(v) for v in grey + abs(t) * (end - grey))


def scatter(path, panels, tank_width, height, title, scale_label):
    """panels: list of (subtitle, x (N,2) array, value (N,) array, scale). Colour = sign(v) * |v|/scale, clipped."""
    px_per_m, pad, top = 700, 40, 34
    w = int(tank_width * px_per_m) + 2 * pad
    ph = int(height * px_per_m) + top + 20
    img = Image.new("RGB", (w, ph * len(panels) + 60), "white")
    draw = ImageDraw.Draw(img)
    draw.text((pad, 8), title, fill="black", font=FONT)
    for p, (subtitle, x, value, scale) in enumerate(panels):
        y0 = 40 + p * ph
        draw.text((pad, y0), subtitle, fill="black", font=SMALL)
        base = y0 + top + int(height * px_per_m)
        draw.rectangle((pad, y0 + top, pad + int(tank_width * px_per_m), base), outline=(120, 120, 120))
        order = np.argsort(np.abs(value))
        for i in order:
            cx, cy = pad + x[i, 0] * px_per_m, base - x[i, 1] * px_per_m
            c = diverging(float(value[i]) / scale)
            draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=c)
    # colour bar
    yb = img.height - 22
    for k in range(200):
        draw.line((pad + k, yb, pad + k, yb + 10), fill=diverging(k / 100 - 1))
    draw.text((pad + 210, yb - 2), scale_label, fill="black", font=SMALL)
    img.save(path)


def _axes(draw, box, xr, yr, xlabel, ylabel, logx=False):
    x0, y0, x1, y1 = box
    draw.rectangle(box, outline="black")
    for k in range(5):
        fx = xr[0] + (xr[1] - xr[0]) * k / 4
        X = x0 + (x1 - x0) * k / 4
        label = f"{10 ** fx:.0e}" if logx else f"{fx:.3g}"
        draw.text((X - 15, y1 + 4), label, fill="black", font=SMALL)
        fy = yr[0] + (yr[1] - yr[0]) * k / 4
        Y = y1 - (y1 - y0) * k / 4
        draw.text((4, Y - 6), f"{fy:.3g}", fill="black", font=SMALL)
    draw.text(((x0 + x1) // 2 - 60, y1 + 20), xlabel, fill="black", font=SMALL)
    draw.text((4, y0 - 18), ylabel, fill="black", font=SMALL)


def histograms(path, title, series, bins, xlabel, logx=False, vlines=()):
    """series: list of (label, values). Overlaid normalized step histograms on shared bins (log10 if logx)."""
    w, h = 760, 420
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    draw.text((60, 6), title, fill="black", font=FONT)
    box = (60, 50, w - 20, h - 50)
    edges = np.asarray(bins, dtype=float)
    counts = []
    for _, v in series:
        v = np.asarray(v, dtype=float)
        v = np.log10(np.maximum(v, 1e-30)) if logx else v
        c, _ = np.histogram(np.clip(v, edges[0], edges[-1]), edges)
        counts.append(c / max(c.sum(), 1))
    top = max(float(c.max()) for c in counts) * 1.1
    _axes(draw, box, (edges[0], edges[-1]), (0, top), xlabel, "fraction", logx)

    def X(v):
        return box[0] + (box[2] - box[0]) * (v - edges[0]) / (edges[-1] - edges[0])

    def Y(v):
        return box[3] - (box[3] - box[1]) * v / top

    for s, ((label, _), c) in enumerate(zip(series, counts)):
        color = SERIES[s % len(SERIES)]
        points = []
        for k, value in enumerate(c):
            points += [(X(edges[k]), Y(value)), (X(edges[k + 1]), Y(value))]
        draw.line(points, fill=color, width=2)
        draw.text((box[2] - 300, box[1] + 6 + 16 * s), label, fill=color, font=SMALL)
    for v, label in vlines:
        draw.line((X(v), box[1], X(v), box[3]), fill=(90, 90, 90))
        draw.text((X(v) + 3, box[1] + 2), label, fill=(90, 90, 90), font=SMALL)
    img.save(path)


def lines(path, title, series, xlabel, ylabel, xr=None, yr=None):
    """series: list of (label, xs, ys)."""
    w, h = 760, 420
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    draw.text((60, 6), title, fill="black", font=FONT)
    box = (60, 50, w - 20, h - 50)
    allx = np.concatenate([np.asarray(s[1], float) for s in series])
    ally = np.concatenate([np.asarray(s[2], float) for s in series])
    xr = xr or (float(allx.min()), float(allx.max()))
    yr = yr or (float(ally.min()), float(ally.max()) + 1e-12)
    _axes(draw, box, xr, yr, xlabel, ylabel)
    for s, (label, xs, ys) in enumerate(series):
        color = SERIES[s % len(SERIES)]
        pts = [(box[0] + (box[2] - box[0]) * (a - xr[0]) / (xr[1] - xr[0]),
                box[3] - (box[3] - box[1]) * (min(max(b, yr[0]), yr[1]) - yr[0]) / (yr[1] - yr[0]))
               for a, b in zip(xs, ys) if math.isfinite(b)]
        if len(pts) > 1:
            draw.line(pts, fill=color, width=2)
        draw.text((box[0] + 10, box[1] + 6 + 16 * s), label, fill=color, font=SMALL)
    img.save(path)
