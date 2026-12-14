"""Generate the paper's figures (SVG) and data tables (HTML) from results/. Standard library only.

    python docs/scripts/make_figures.py

Writes docs/figures/*.svg and fills every <!-- FIG:name --> ... <!-- /FIG:name --> and
<!-- TABLE:name --> ... <!-- /TABLE:name --> block of docs/index.html in place, so the paper's numbers are always the
ones in results/. Text outside those markers is never touched.
"""

import csv
import html
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
DOCS = ROOT / "docs"
FIGS = DOCS / "figures"

# Reference palette (dataviz skill, light mode), categorical slots in fixed order; ink for the exact reference.
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FONT = "Inter, 'Helvetica Neue', Arial, sans-serif"


def load_csv(name):
    with open(RES / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_json(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def esc(s):
    return html.escape(str(s), quote=True)


# ------------------------------------------------------------------------------------------------ SVG plotting
class Plot:
    def __init__(self, width=640, height=360, left=64, right=150, top=24, bottom=52, x=(0, 1), y=(0, 1),
                 xlog=False, ylog=False, title=""):
        self.w, self.h, self.l, self.r, self.t, self.b = width, height, left, right, top, bottom
        self.x0, self.x1 = x
        self.y0, self.y1 = y
        self.xlog, self.ylog = xlog, ylog
        self.parts = []
        self.title = title

    def sx(self, v):
        a, b, v = (math.log10(self.x0), math.log10(self.x1), math.log10(v)) if self.xlog else (self.x0, self.x1, v)
        return self.l + (v - a) / (b - a) * (self.w - self.l - self.r)

    def sy(self, v):
        a, b, v = (math.log10(self.y0), math.log10(self.y1), math.log10(v)) if self.ylog else (self.y0, self.y1, v)
        return self.h - self.b - (v - a) / (b - a) * (self.h - self.t - self.b)

    def text(self, x, y, s, size=11, anchor="start", color=INK2, weight="normal", rotate=None):
        tr = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate else ""
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{color}" '
                          f'font-weight="{weight}"{tr}>{esc(s)}</text>')

    def axes(self, xticks, yticks, xlabel, ylabel, xfmt=str, yfmt=str):
        for v in yticks:
            y = self.sy(v)
            self.parts.append(f'<line x1="{self.l}" x2="{self.w - self.r}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
            self.text(self.l - 6, y + 4, yfmt(v), anchor="end")
        for v in xticks:
            x = self.sx(v)
            self.parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{self.h - self.b}" y2="{self.h - self.b + 4}" stroke="{INK2}" stroke-width="1"/>')
            self.text(x, self.h - self.b + 17, xfmt(v), anchor="middle")
        self.parts.append(f'<line x1="{self.l}" x2="{self.w - self.r}" y1="{self.h - self.b}" y2="{self.h - self.b}" stroke="{INK2}" stroke-width="1"/>')
        self.text((self.l + self.w - self.r) / 2, self.h - 12, xlabel, anchor="middle", color=INK)
        self.text(16, (self.t + self.h - self.b) / 2, ylabel, anchor="middle", color=INK, rotate=-90)

    def hline(self, v, label, color=INK2, dash="5 4"):
        y = self.sy(v)
        self.parts.append(f'<line x1="{self.l}" x2="{self.w - self.r}" y1="{y:.1f}" y2="{y:.1f}" stroke="{color}" '
                          f'stroke-width="1.5" stroke-dasharray="{dash}"/>')
        self.text(self.w - self.r + 6, y + 4, label, color=INK2)

    def line(self, xs, ys, color, label=None, dash=None, marker=True, tips=None, end_label_dy=0):
        pts = [(self.sx(x), self.sy(y)) for x, y in zip(xs, ys) if y is not None]
        d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"{dash_attr}/>')
        if marker:
            for i, (x, y) in enumerate(pts):
                tip = f"<title>{esc(tips[i])}</title>" if tips else ""
                self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}" stroke="#fff" stroke-width="2">{tip}</circle>')
        if label:
            x, y = pts[-1]
            self.text(x + 8, y + 4 + end_label_dy, label, color=INK, size=11)

    def point(self, x, y, color, tip, label=None, dx=7, dy=4, anchor="start", r=5):
        px, py = self.sx(x), self.sy(y)
        self.parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{color}" stroke="#fff" stroke-width="2">'
                          f'<title>{esc(tip)}</title></circle>')
        if label:
            self.text(px + dx, py + dy, label, color=INK, size=10.5, anchor=anchor)

    def legend(self, items, x=None, y=None, dots=False):
        x = self.w - self.r + 12 if x is None else x
        y = self.t + 6 if y is None else y
        for i, (color, label, dash) in enumerate(items):
            yy = y + i * 18
            da = f' stroke-dasharray="{dash}"' if dash else ""
            if dots:
                self.parts.append(f'<circle cx="{x + 9}" cy="{yy}" r="5" fill="{color}"/>')
            else:
                self.parts.append(f'<line x1="{x}" x2="{x + 18}" y1="{yy}" y2="{yy}" stroke="{color}" stroke-width="2.5"{da}/>')
            self.text(x + 24, yy + 4, label, color=INK)

    def svg(self, desc):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" role="img" '
                f'aria-label="{esc(desc)}" font-family="{FONT}" style="max-width:100%;height:auto">'
                f'<title>{esc(desc)}</title><rect width="100%" height="100%" fill="#ffffff"/>'
                + "".join(self.parts) + "</svg>")


# ------------------------------------------------------------------------------------------------ figures
def raw(name):
    return json.loads((RES / "raw" / name).read_text(encoding="utf-8"))


def fig_frame_time():
    ptx = raw("engine__bench_results_3lvl.json")
    nat = raw("webgpu__bench_results.json")["rows"]
    brw = raw("webgpu__bench_results_browser.json")["rows"]
    p = Plot(x=(1500, 120000), y=(0.2, 200), xlog=True, ylog=True, right=170)
    p.axes([1800, 10000, 50000, 100000], [0.25, 1, 2, 4, 10, 25, 100], "particles (log scale)",
           "ms per 60 Hz frame, K = 5 (log)", xfmt=lambda v: f"{v // 1000}K" if v >= 10000 else "1.8K",
           yfmt=lambda v: f"{v:g}")
    p.hline(4, "4 ms budget", color=INK, dash="6 3")
    p.hline(2, "2 ms stretch", color=INK2, dash="2 3")
    for rows, color, label, key in ((brw, S3, "WGSL, Chrome/Dawn", "ms_per_step"),
                                    (nat, S2, "WGSL, wgpu/Vulkan", "ms_per_step")):
        xs = [r["particles"] for r in rows]
        ys = [r[key]["5"] for r in rows]
        p.line(xs, ys, color, label, tips=[f"{label}: {x} particles, {y:.2f} ms (min of 9)" for x, y in zip(xs, ys)],
               end_label_dy=-6 if "Chrome" in label else 8)
    xs = [r["particles"] for r in ptx]
    ys = [r["engine_ms_per_step"]["5"] for r in ptx]
    p.line(xs, ys, S1, "PTX + CUDA graph", tips=[f"PTX 3-level: {x} particles, {y:.2f} ms (min of 9)" for x, y in zip(xs, ys)])
    return p.svg("Frame time per 60 Hz step versus particle count for the three inference engines, K = 5")


def series():
    return load_json("timeseries_dambreak_60hz.json")["series"]


def fig_timeseries(metric, ylabel, ymax, settled=None):
    s = series()
    t = [i / 60 for i in range(121)]
    p = Plot(x=(0, 2), y=(0, ymax), right=160)
    yt = [round(ymax * i / 5, 3) for i in range(6)]
    p.axes([0, 0.5, 1, 1.5, 2], yt, "simulated time (s)", ylabel,
           xfmt=lambda v: f"{v:g}", yfmt=(lambda v: f"{100 * v:.0f}%") if metric == "isolated" else (lambda v: f"{v:.2f}"))
    if settled:
        p.hline(settled, "settled 0.10 m", color=INK2, dash="2 3")
    items = [("v7-60hz-3lvl:L3_60hz", S2, "learned K = 3"), ("v7-60hz-3lvl:L5_60hz", S4, "learned K = 5"),
             ("v7-60hz-3lvl:L6_60hz", S3, "learned K = 6"), ("v7-60hz-3lvl:L10_60hz", S1, "learned K = 10")]
    for key, color, label in items:
        p.line(t, s[key][metric], color, marker=False)
    p.line(t, s["exact2:reference_60hz"][metric], INK, marker=False, dash="6 3")
    p.legend([(c, l, None) for _, c, l in items] + [(INK, "exact solve", "6 3")])
    return p.svg(f"{ylabel} over time, dam break at 60 Hz, learned optimizer at K = 3, 5, 6, 10 and the exact solve")


def rollout_rows():
    return load_csv("rollouts_dambreak.csv")


def fig_k_per_frame():
    rows = rollout_rows()
    ref = load_json("exact_reference_60hz.json")
    v7 = [r for r in rows if r["model"] == "v7-60hz-3lvl"]
    one = sorted([r for r in v7 if r["hz"] == "60"], key=lambda r: float(r["iters_per_60hz_frame"]))
    sub = sorted([r for r in v7 if r["hz"] == "120"], key=lambda r: float(r["iters_per_60hz_frame"]))
    p = Plot(x=(2, 12), y=(0, 0.3), right=170)
    p.axes([2, 4, 6, 8, 10, 12], [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3], "learned iterations per 60 Hz frame",
           "isolated fraction, last second", yfmt=lambda v: f"{100 * v:.0f}%")
    p.hline(ref["isolated_last_s"], "exact solve, 60 Hz", color=INK, dash="6 3")
    xs = [float(r["iters_per_60hz_frame"]) for r in one]
    ys = [float(r["isolated_last_s"]) for r in one]
    p.line(xs, ys, S1, "one 60 Hz step, K iters", tips=[f"{r['config']}: {100 * float(r['isolated_last_s']):.1f}%, "
                                                         f"height {r['final_mean_height_m']} m" for r in one], end_label_dy=10)
    xs = [float(r["iters_per_60hz_frame"]) for r in sub]
    ys = [float(r["isolated_last_s"]) for r in sub]
    p.line(xs, ys, S2, "2 x 120 Hz substeps", tips=[f"{r['config']} (2 substeps): {100 * float(r['isolated_last_s']):.1f}%, "
                                                     f"height {r['final_mean_height_m']} m" for r in sub], end_label_dy=-4)
    return p.svg("Isolated fraction versus learned iterations per 60 Hz frame for v7-60hz-3lvl, single steps and substeps")


GROUP = {"1": (S1, "batch 1 (soft walls)"), "2": (S2, "batch 2 (soft walls)"), "3": (S3, "batch 3 (physical walls)")}
SHORT = {"v8-budget123": "budgets 1/2/3", "v8-30-60hz": "30-60 Hz", "v8-flat": "flat (no coarse levels)",
         "v8-unweighted": "unweighted", "v8-h1024": "horizons 1024", "v8-lr1e-3": "LR 1e-3", "v8-lr1e-4": "LR 1e-4*",
         "c3-2lvl": "c3-2lvl", "c3-2lvl-ft200": "c3-2lvl-ft200", "v7-60hz-3lvl": "v7-60hz-3lvl",
         "v6-game": "v6-game", "v6-game-cheap": "v6-game-cheap", "v6-curriculum": "v6-curriculum", "v7-scale": "v7-scale"}
LABELED = {"v8-flat", "v8-budget123", "v8-30-60hz", "v7-60hz-3lvl", "v6-game", "v8-unweighted", "c3-2lvl"}
LABEL_AT = {"v7-60hz-3lvl": ("end", -8, -6), "c3-2lvl": ("start", 8, 12), "v8-flat": ("end", -8, 4)}  # anchor, dx, dy


def fig_ablation_scatter():
    rows = [r for r in rollout_rows() if r["config"] == "L5_60hz" and r["batch"] in GROUP]
    ref = load_json("exact_reference_60hz.json")
    p = Plot(x=(0.1, 0.4), y=(0, 0.3), right=190, height=380)
    p.axes([0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4], [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
           "final mean height after 2 s (m); settled pool = 0.10", "isolated fraction, last second (K = 5)",
           xfmt=lambda v: f"{v:.2f}", yfmt=lambda v: f"{100 * v:.0f}%")
    for r in rows:
        color, _ = GROUP[r["batch"]]
        x, y = float(r["final_mean_height_m"]), float(r["isolated_last_s"])
        front = r["front_arrival_s"] or "never"
        tip = (f"{r['model']} (batch {r['batch']}, {r['train_walls']} walls): isolated {100 * y:.1f}%, height {x:.3f} m, "
               f"front {front} s, wall mass {float(r['wall_mass_after_1s']) * 100:.1f}%")
        label = SHORT.get(r["model"], r["model"]) if r["model"] in LABELED else None
        anchor, dx, dy = LABEL_AT.get(r["model"], ("start", 8, 4))
        p.point(x, y, color, tip, label, dx=dx, dy=dy, anchor=anchor)
    p.point(ref["final_mean_height_m"], ref["isolated_last_s"], INK, "exact solve, 60 Hz", "exact solve", dx=-9, dy=-6,
            anchor="end", r=6)
    p.legend([(c, l, None) for c, l in GROUP.values()] + [(INK, "exact solve", None)], dots=True)
    return p.svg("Isolated fraction versus final mean height at 60 Hz, K = 5, for every evaluated checkpoint")


ENERGY_MODELS = ["c3-2lvl", "e4-tw4", "e4-tw16", "e4-b3", "e4-b35-tw8", "e4-long", "e4-long-tw8", "e4-60-tw8"]


def energy_rows():
    out = {}
    for r in load_csv("energy_bench.csv"):
        if r["xsph"] != "0.0" or r["limit"] != "False" or r["damp"] != "1.0":
            continue
        key = (r["model"].removesuffix(".pt"), r["scene"], int(r["K"]), int(r["jacobi"]))
        out.setdefault(key, []).append(r)
    return out


def fig_energy():
    rows = energy_rows()
    W, H, L, R, T, B = 700, 330, 108, 20, 40, 48
    panel_w = (W - L - R - 40) / 2
    parts = [f'<rect width="100%" height="100%" fill="#ffffff"/>']

    def t(x, y, s, size=11, anchor="start", color=INK2, weight="normal"):
        parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}">{esc(s)}</text>')

    band = (H - T - B) / len(ENERGY_MODELS)
    for k, m in enumerate(ENERGY_MODELS):
        t(L - 8, T + band * (k + 0.5) + 4, m, anchor="end", color=INK)
    for panel, (scene, metric, xmax, title, fmt) in enumerate((
            ("pool", "agitation", 1.4, "pool at rest: agitation (RMS speed, m/s)", lambda v: f"{v:.1f}"),
            ("dambreak", "spray_pct", 12, "dam break: spray (% isolated, last 3 s)", lambda v: f"{v:.0f}"))):
        x0 = L + panel * (panel_w + 40)
        t(x0, T - 18, title, color=INK, weight="600")
        for i in range(5):
            v = xmax * i / 4
            x = x0 + v / xmax * panel_w
            parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{H - B}" stroke="{GRID}"/>')
            t(x, H - B + 16, fmt(v), anchor="middle")
        for k, m in enumerate(ENERGY_MODELS):
            for j, (jac, color) in enumerate(((0, S1), (1, S2))):
                rr = rows.get((m, scene, 5, jac))
                if not rr:
                    continue
                r = rr[0]
                v = float(r[metric])
                y = T + band * k + 4 + j * (band - 8) / 2
                hgt = (band - 8) / 2 - 2
                wbar = max(v / xmax * panel_w, 1)
                tip = (f"{m}, {scene}, K=5, {'+1 Jacobi' if jac else 'no finish'}: injected {r['injected']} J/kg, "
                       f"rise {r['rise_pct']}% of steps, agitation {r['agitation']} m/s, spray {r['spray_pct']}%")
                parts.append(f'<rect x="{x0:.1f}" y="{y:.1f}" width="{wbar:.1f}" height="{hgt:.1f}" rx="2" fill="{color}"><title>{esc(tip)}</title></rect>')
        parts.append(f'<line x1="{x0:.1f}" x2="{x0:.1f}" y1="{T}" y2="{H - B}" stroke="{INK2}"/>')
    ly = H - 14
    for i, (color, label) in enumerate(((S1, "K = 5, learned only"), (S2, "K = 5 + 1 Jacobi finish"))):
        x = L + i * 200
        parts.append(f'<rect x="{x}" y="{ly - 9}" width="14" height="10" rx="2" fill="{color}"/>')
        t(x + 20, ly, label, color=INK)
    desc = "Energy benchmark, 10 s at 60 Hz, K = 5, with and without one Jacobi finish iteration, per checkpoint"
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(desc)}" '
            f'font-family="{FONT}" style="max-width:100%;height:auto"><title>{esc(desc)}</title>' + "".join(parts) + "</svg>")


def fig_breakdown():
    nat = {r["particles"]: r for r in raw("webgpu__bench_results.json")["rows"]}
    stages = ["neighbours", "encode", "block_fine", "post_block", "post_pre"]
    n = 100128
    a, b = nat[n]["ptx_breakdown_ms"], nat[n]["breakdown_ms"]  # PTX breakdown measured in the same session
    rest_a = sum(v for k, v in a.items() if k not in stages and k not in ("begin_step", "finish_step"))
    rest_b = sum(v for k, v in b.items() if k not in stages and k not in ("begin_step", "finish_step"))
    labels = stages + ["all other stages"]
    va = [a[s] for s in stages] + [rest_a]
    vb = [b[s] for s in stages] + [rest_b]
    W, H, L, R, T, B = 640, 300, 130, 30, 24, 52
    xmax = 8.0
    parts = ['<rect width="100%" height="100%" fill="#ffffff"/>']

    def t(x, y, s, size=11, anchor="start", color=INK2):
        parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{color}">{esc(s)}</text>')

    pw = W - L - R
    for i in range(5):
        v = xmax * i / 4
        x = L + v / xmax * pw
        parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{H - B}" stroke="{GRID}"/>')
        t(x, H - B + 16, f"{v:g}", anchor="middle")
    t(L + pw / 2, H - B + 34, "ms per learned iteration, 100K particles (min of 9; shared GPU)", anchor="middle", color=INK)
    band = (H - T - B) / len(labels)
    for k, (lab, x1, x2) in enumerate(zip(labels, va, vb)):
        t(L - 8, T + band * (k + 0.5) + 4, lab, anchor="end", color=INK)
        for j, (v, color, eng) in enumerate(((x1, S1, "PTX"), (x2, S2, "WGSL native"))):
            y = T + band * k + 3 + j * (band - 6) / 2
            parts.append(f'<rect x="{L}" y="{y:.1f}" width="{max(v / xmax * pw, 1):.1f}" height="{(band - 6) / 2 - 2:.1f}" rx="2" '
                         f'fill="{color}"><title>{esc(f"{eng}, {lab}: {v:.3f} ms")}</title></rect>')
    parts.append(f'<line x1="{L}" x2="{L}" y1="{T}" y2="{H - B}" stroke="{INK2}"/>')
    for i, (color, label) in enumerate(((S1, "PTX (tensor-core mma.sync)"), (S2, "WGSL on Vulkan (fp32 FMA)"))):
        x = L + 40 + i * 230
        parts.append(f'<rect x="{x}" y="{H - 13}" width="14" height="10" rx="2" fill="{color}"/>')
        t(x + 20, H - 4, label, color=INK)
    desc = "Per-stage cost of one learned iteration at 100K particles, PTX versus WGSL, same checkpoint"
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(desc)}" '
            f'font-family="{FONT}" style="max-width:100%;height:auto"><title>{esc(desc)}</title>' + "".join(parts) + "</svg>")


def fig_training():
    curves = load_json("training_curves.json")
    p = Plot(x=(0, 30000), y=(0, 0.8), right=160)
    p.axes([0, 10000, 20000, 30000], [0, 0.2, 0.4, 0.6, 0.8], "training step", "mean relative energy decrease per update",
           xfmt=lambda v: f"{v // 1000}k", yfmt=lambda v: f"{v:.1f}")
    items = [("v7-60hz-3lvl", S1, "v7-60hz-3lvl (budgets 3/5/8)"), ("v8-budget123", S2, "v8-budget123 (budgets 1/2/3)"),
             ("v8-flat", S3, "v8-flat (no coarse levels)"), ("c3-2lvl", S4, "c3-2lvl (physical walls)")]
    for key, color, _ in items:
        c = curves[key]
        p.line(c["step"], c["mean_relative_decrease"], color, marker=False)
    p.legend([(c, l.split(" (")[0], None) for _, c, l in items])
    return p.svg("Training curves: mean relative energy decrease per learned update")


FIGURES = {
    "frame_time": fig_frame_time,
    "isolated_time": lambda: fig_timeseries("isolated", "isolated fraction", 0.25),
    "height_time": lambda: fig_timeseries("mean_height", "mean height (m)", 0.4, settled=0.10),
    "k_per_frame": fig_k_per_frame,
    "ablation_scatter": fig_ablation_scatter,
    "energy": fig_energy,
    "breakdown": fig_breakdown,
    "training": fig_training,
}


# ------------------------------------------------------------------------------------------------ tables
def pct(v, digits=1):
    return "" if v in ("", None) else f"{100 * float(v):.{digits}f}%"


def num(v, digits=3):
    return "&ndash;" if v in ("", None) else f"{float(v):.{digits}f}"


def table(header, rows, cls="data"):
    out = [f'<table class="{cls}"><thead><tr>' + "".join(f"<th>{h}</th>" for h in header) + "</tr></thead><tbody>"]
    for r in rows:
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def t_scoreboard():
    p3 = {r["particles"]: r for r in raw("engine__bench_results_3lvl.json")}
    p2 = {r["particles"]: r for r in raw("engine__bench_results.json")}
    rows = []
    for n in sorted(p3):
        cells = [f"{n:,}"]
        for src in (p3, p2):
            for k in ("5", "6", "10"):
                mn, md = src[n]["engine_ms_per_step"][k], src[n]["engine_ms_per_step_median"][k]
                ok = mn <= 4.0
                cells.append(f'<span class="{"ok" if ok else "over"}">{mn:.2f}</span> / {md:.2f} '
                             f'<span class="pct">({100 * mn / 4:.0f}%)</span>')
        rows.append(cells)
    return table(["particles", "3-level K=5", "3-level K=6", "3-level K=10", "2-level K=5", "2-level K=6", "2-level K=10"], rows)


def t_wgsl():
    nat = {r["particles"]: r for r in raw("webgpu__bench_results.json")["rows"]}
    brw = {r["particles"]: r for r in raw("webgpu__bench_results_browser.json")["rows"]}
    ptx = {r["particles"]: r for r in raw("webgpu__bench_results_ptx_now.json")}
    rows = []
    for n in sorted(nat):
        for k in ("3", "5", "10"):
            a, b, c = ptx[n]["engine_ms_per_step"][k], nat[n]["ms_per_step"][k], brw[n]["ms_per_step"][k]
            rows.append([f"{n:,}", k, f"{a:.2f}", f"{b:.2f} ({100 * b / 4:.0f}%)", f"{c:.2f} ({100 * c / 4:.0f}%)", f"{b / a:.1f}x"])
    return table(["particles", "K", "PTX (same session)", "WGSL native, Vulkan", "WGSL browser, Dawn", "native / PTX"], rows)


def rollout_table(rows, show_model=True, show_hz=True):
    header = (["model"] if show_model else []) + ["config"] + (["walls"] if show_model else []) + \
             ["isolated", "p99 comp.", "peak comp.", "final h (m)", "wall mass", "front (s)", "diverged"]
    body = []
    for r in rows:
        front = r["front_arrival_s"] or "never"
        cells = ([f'<code>{esc(r["model"])}</code>'] if show_model else []) + [esc(r["config"])] + \
                ([esc(r["train_walls"])] if show_model else []) + \
                [pct(r["isolated_last_s"]), pct(r["p99_compression_last_s"], 2), pct(r["peak_compression"]),
                 num(r["final_mean_height_m"]),
                 pct(r["wall_mass_after_1s"]) + ("<sup>R</sup>" if r["wall_metric"] == "right wall only" else ""),
                 esc(front), esc(r["diverged_at_s"] or "&ndash;")]
        body.append(cells)
    return table(header, body).replace("&amp;ndash;", "&ndash;")


def t_sweep(source):
    rows = [r for r in rollout_rows() if r["source"] == f"runs/{source}/summary.json"]
    return rollout_table(rows, show_model=False)


def t_batch1():
    names = ["v7-60hz-3lvl", "v7-scale", "v6-game", "v6-game-cheap", "v6-curriculum"]
    rows = [r for r in rollout_rows() if r["model"] in names and r["hz"] == "60" and r["config"] in ("L3_60hz", "L5_60hz")
            and "substep" not in r["source"]]
    rows.sort(key=lambda r: (names.index(r["model"]), r["config"]))
    return rollout_table(rows)


def t_ablation():
    order = ["c3-2lvl", "c3-2lvl-ft200", "v8-budget123", "v8-30-60hz", "v8-h1024", "v8-lr1e-3", "v8-lr1e-4",
             "v8-unweighted", "v8-flat"]
    rows = [r for r in rollout_rows() if r["model"] in order and r["source"].startswith("runs/bench60/")]
    rows.sort(key=lambda r: (order.index(r["model"]), r["config"]))
    return rollout_table(rows)


def t_kframe():
    ref = load_json("exact_reference_60hz.json")
    rows = [r for r in rollout_rows() if r["model"] == "v7-60hz-3lvl"]
    rows.sort(key=lambda r: (float(r["iters_per_60hz_frame"]), r["hz"]))
    body = [["exact solve (60 Hz, to tolerance)", "&ndash;", pct(ref["isolated_last_s"]), num(ref["final_mean_height_m"]),
             pct(ref["wall_mass_after_1s"]), str(ref["front_arrival_s"])]]
    for r in rows:
        steps = "1 x 60 Hz" if r["hz"] == "60" else "2 x 120 Hz"
        body.append([f"{steps}, K = {r['learned_iters']}", f"{float(r['iters_per_60hz_frame']):g}", pct(r["isolated_last_s"]),
                     num(r["final_mean_height_m"]), pct(r["wall_mass_after_1s"]), r["front_arrival_s"] or "never"])
    return table(["schedule", "iterations / frame", "isolated", "final h (m)", "wall mass", "front (s)"], body)


def t_energy():
    rows = energy_rows()
    body = []
    for m in ENERGY_MODELS:
        for jac in (0, 1):
            cells = [f"<code>{m}</code>", "+1 Jacobi" if jac else "&ndash;"]
            for scene in ("dambreak", "pool", "drop"):
                rr = rows.get((m, scene, 5, jac))
                if rr:
                    r = rr[0]
                    cells += [num(r["injected"], 2), num(r["agitation"], 2), f'{float(r["spray_pct"]):.1f}%']
                else:
                    cells += ["n/a"] * 3
            body.append(cells)
    header = ["model", "finish"] + [f"{s} {q}" for s in ("dam", "pool", "drop") for q in ("inj.", "agit.", "spray")]
    return table(header, body)


def t_energy_k():
    rows = energy_rows()
    body = []
    for k in (3, 5, 10):
        for jac in (0, 1, 2):
            cells = [str(k), str(jac)]
            for scene in ("dambreak", "pool", "drop"):
                rr = rows.get(("c3-2lvl", scene, k, jac))
                if rr:
                    vals = "; ".join(f'{float(r["injected"]):.2f} / {float(r["agitation"]):.2f} / {float(r["spray_pct"]):.1f}%' for r in rr)
                    cells.append(vals)
                else:
                    cells.append("n/a")
            body.append(cells)
    return table(["K", "Jacobi", "dam break: inj. / agit. / spray", "pool at rest", "drop"], body)


def t_runs():
    body = []
    for r in load_csv("training_runs.csv"):
        if r["run"].startswith("local/") and not r["parameters"]:
            continue
        body.append([f'<code>{esc(r["run"])}</code>', r["batch"], r["train_walls"], "yes" if r["finished"] == "1" else ("" if r["finished"] == "" else "no"),
                     f'{int(r["last_step"]):,}', r["parameters"] and f'{int(r["parameters"]):,}', r["width"],
                     r["levels"] or "&ndash;", r["budgets"], r["hz_range"], r["max_horizon"], r["lr"], r["max_particles"],
                     r["seed"], r["terminal_weight"], "ft" if r["fine_tune"] == "1" else "", r["steps_per_s"],
                     r["mean_rel_decrease_last5"]])
    return table(["run", "batch", "walls", "done", "steps", "params", "width", "levels", "budgets", "Hz", "max horizon",
                  "LR", "max N", "seed", "tw", "init", "steps/s", "rel. decrease"], body, cls="data small")


def t_ref():
    ref = load_json("exact_reference_60hz.json")
    return table(["metric", "value"], [
        ["isolated fraction, last second", pct(ref["isolated_last_s"])],
        ["final mean height", f'{ref["final_mean_height_m"]} m'],
        ["peak compression (incl. / excl. jittered frame 0)", f'{pct(ref["peak_compression"])} / {pct(ref["peak_compression_excluding_frame0"])}'],
        ["wall mass after 1 s", pct(ref["wall_mass_after_1s"])],
        ["front arrival", f'{ref["front_arrival_s"]} s'],
        ["wall time per step (RTX 5090, PyTorch)", f'{ref["ms_per_step"] / 1000:.1f} s'],
    ])


TABLES = {"scoreboard": t_scoreboard, "wgsl": t_wgsl, "sweep1": lambda: t_sweep("sweep-v5-10k"),
          "sweep2_v5": lambda: t_sweep("sweep2-v5-020000"), "sweep2_ms": lambda: t_sweep("sweep2-v5-ms-010000"),
          "batch1": t_batch1, "ablation": t_ablation, "kframe": t_kframe, "energy": t_energy,
          "energy_k": t_energy_k, "runs": t_runs, "ref": t_ref}


def fill(text, kind, name, content):
    pattern = re.compile(rf"(<!-- {kind}:{name} -->)(.*?)(<!-- /{kind}:{name} -->)", re.S)
    if not pattern.search(text):
        return text, False
    return pattern.sub(lambda m: m.group(1) + "\n" + content + "\n" + m.group(3), text), True


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    index = DOCS / "index.html"
    text = index.read_text(encoding="utf-8") if index.exists() else ""
    for name, make in FIGURES.items():
        svg = make()
        (FIGS / f"{name}.svg").write_text(svg + "\n", encoding="utf-8", newline="\n")
        text, ok = fill(text, "FIG", name, svg)
        print(f"figure {name}{'' if ok else ' (no marker in index.html)'}")
    for name, make in TABLES.items():
        text, ok = fill(text, "TABLE", name, make())
        print(f"table {name}{'' if ok else ' (no marker in index.html)'}")
    if text:
        index.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
