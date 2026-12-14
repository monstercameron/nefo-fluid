"""Print the static oracle decomposition tables (V_l coherent / J_l disordered velocity error, m/s) per scene."""
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "results" / "forensics"
for scene in sys.argv[1:] or ["pool", "u_tube", "wave_tank"]:
    path = OUT / f"oracle_{scene}.json"
    if not path.exists():
        continue
    d = json.loads(path.read_text())
    st = d.get("static")
    if not st:
        continue
    print(f"== {scene}: n={d['n']} freeze={d['freeze_s']}s reference residual {st['reference']['residual_rms']:.3g} m/s^2 "
          f"({st['reference']['seconds']} s); base agitation to freeze {d['base_to_freeze']['agitation_last_0.5s']:.3f}")
    print(f"{'solver':10}{'|e|/dt':>8}{'r_rms':>9}{'W/part':>9} " + " ".join(f"{'V'+l:>7}{'J'+l:>7}" for l in
                                                                       ("1s", "2s", "4s", "8s", "16s", "32s")))
    for k, v in st.items():
        if k == "reference":
            continue
        print(f"{k:10}{v['velocity_error_rms']:8.3f}{v['r_rms']:9.1f}{v['W_res_per_particle']:9.4f} " + " ".join(
            f"{v[l]['V']:7.3f}{v[l]['J']:7.3f}" for l in ("1s", "2s", "4s", "8s", "16s", "32s")))
