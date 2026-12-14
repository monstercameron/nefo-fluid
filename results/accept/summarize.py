"""Tables of the accept/stiffness fleet runs (runs/fleet/acc-*.jsonl, stf-*.jsonl) -> results/accept/tables.md."""
import json

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FLEET = ROOT / "runs" / "fleet"


LIVE = Path(__file__).parent / "raw"   # copies fetched from the boxes (runs/debug/accept/fetch_acc.sh) while jobs ran


def rows(prefix):
    """Rows of every <prefix>*.jsonl; per file name the longer of the synced and the live copy."""
    files = {}
    for folder in (FLEET, LIVE):
        for path in folder.glob(f"{prefix}*.jsonl"):
            lines = [line for line in path.read_text().splitlines() if line.strip()]
            if len(lines) > len(files.get(path.name, [])):
                files[path.name] = lines
    return [json.loads(line) for name in sorted(files) for line in files[name]]


def paddle_amplitude(r):
    """Amplitude (m) of the mass depth at x = 0.8 m at the paddle frequency (period 1.2 s) over 2-6 s: the coherent
    wave that reached mid-tank, separated from boiling noise (wave_depth_series_0.8 is sampled every 0.1 s)."""
    series = r.get("wave_depth_series_0.8")
    if not series:
        return None
    d = np.array(series) - np.mean(series)
    t = 2.0 + 0.1 * np.arange(len(d))
    return float(2 * abs((d * np.exp(-2j * np.pi * t / 1.2)).sum()) / len(d))


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def table(items, columns):
    head = "| " + " | ".join(c for c, _ in columns) + " |\n|" + "---|" * len(columns) + "\n"
    return head + "".join("| " + " | ".join(fmt(get(r)) for _, get in columns) + " |\n" for r in items)


def key(name):
    return lambda r: r.get(name)


def main():
    parts = []
    acc = rows("acc-k")
    common = [("K", key("K")), ("J", key("J")), ("mode", key("mode")), ("agit", key("agitation")),
              ("pos agit", key("pos_agitation")), ("spray%", key("spray_pct")), ("H exc", key("h_excess")),
              ("H inj", key("h_injected")), ("rej", key("rejected")), ("fallback", key("fallback")),
              ("loc fb", key("local_fallback")), ("rm rep", key("removed_repair")), ("rm glob", key("removed_global")),
              ("rm loc", key("removed_local")), ("rm lim+damp", lambda r: None if r.get("removed_limit") is None
                                                  else r["removed_limit"] + r["removed_damp"]),
              ("ms solve", key("ms_solve")), ("ms acc", key("ms_accept_mean"))]
    dam = [("front 0.5 max", key("front_max_05")), ("ref", key("ref_front_max_05")), ("p95 0.5", key("front_p95_05")),
           ("ref p95", key("ref_front_p95_05")), ("p95 1.0", key("front_p95_10")), ("ref p95 1.0", key("ref_front_p95_10")),
           ("front_s", key("front_s")), ("ref", key("front_ref_s")), ("KE err", key("ke_err"))]
    for scene in ("dambreak", "pool", "drop"):
        items = sorted((r for r in acc if r["scene"] == scene), key=lambda r: (r["K"], r["J"]))
        parts.append(f"## {scene}\n\n" + table(items, common + (dam if scene == "dambreak" else [])))
    for name, title in (("acc-wave", "wave tank + acceptance (5000 particles)"), ("acc-time10k", "10K timing")):
        items = rows(name)
        parts.append(f"## {title}\n\n" + table(items, common + [
            ("depth std 0.8", key("wave_std_0.8")), ("p2p 0.8", key("wave_p2p_0.8")), ("p2p 0.35", key("wave_p2p_0.35")),
            ("bulk top", key("wave_level")), ("mass depth", key("wave_mass_depth")), ("inflation", key("wave_inflation")),
            ("paddle amp 0.8", paddle_amplitude), ("n", key("n"))]))
    stf = rows("stf-")
    stiff = [("model", key("model")), ("K", key("K")), ("J", key("J")), ("ratio", key("ratio")),
             ("r_eff 60Hz", key("ratio_eff")), ("c_s m/s", key("c_s")), ("hydro C 0.25m", key("hydro_c_025m")),
             ("agit", key("agitation")), ("pos agit", key("pos_agitation")), ("spray%", key("spray_pct")),
             ("comp max", key("comp_peak_max")), ("comp p99", key("comp_peak_p99")), ("H inj", key("h_injected")),
             ("ms solve", key("ms_solve")), ("diverged", key("diverged"))]
    for scene in ("pool", "dambreak", "pool_small", "dam_small"):
        items = sorted((r for r in stf if r["scene"] == scene and r["model"] != "exact64"),
                       key=lambda r: (r["model"], r["K"], -r["ratio"]))
        extra = [("resid newton max", key("resid_newton_max")), ("resid rel max", key("resid_rel_max"))] \
            if scene.endswith("small") else []
        parts.append(f"## stiffness: {scene}\n\n" + table(items, stiff + extra))
    waves = sorted((r for r in stf + rows("wave-b35") if r["scene"] == "wave_tank" and "wave_inflation" in r),
                   key=lambda r: (r["model"], r["K"], -r["ratio"]))   # rows without wave_inflation: old spray-hit probe
    parts.append("## stiffness: wave tank (5000 particles, 2-6 s)\n\n" + table(waves, stiff + [
        ("depth std 0.8", key("wave_std_0.8")), ("p2p 0.8", key("wave_p2p_0.8")), ("std 0.35", key("wave_std_0.35")),
        ("p2p 0.35", key("wave_p2p_0.35")), ("bulk top", key("wave_level")), ("mass depth", key("wave_mass_depth")),
        ("inflation", key("wave_inflation")), ("paddle amp 0.8", paddle_amplitude)]))
    e64 = sorted((r for r in stf if r["model"] == "exact64"), key=lambda r: (r["scene"], -r["ratio"]))
    parts.append("## float64 exact control\n\n" + table(e64, [
        ("scene", key("scene")), ("ratio", key("ratio")), ("r_eff", key("ratio_eff")), ("agit", key("agitation")),
        ("comp max", key("comp_peak_max")), ("H inj", key("h_injected")), ("resid max", key("resid_max")),
        ("resid median", key("resid_median")), ("unconverged", key("unconverged_steps")), ("iters mean", key("iters_mean")),
        ("clamp max (s)", key("clamp_max_spacings")), ("dH rise steps", key("dH_rise_steps")),
        ("dH rise sum", key("dH_rise_sum")), ("r.dx on rises", key("r_dx_on_rises")),
        ("-B_U on rises", key("minus_B_U_on_rises")), ("identity err", key("identity_err_max"))]))
    (Path(__file__).parent / "tables.md").write_text("\n".join(parts), newline="\n")
    print("\n".join(parts))


if __name__ == "__main__":
    main()
