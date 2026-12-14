"""Print converged_steps rows (from the log while running, or converged_steps.json)."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "results" / "forensics"
for line in (OUT / "log_converged.txt").read_text().splitlines():
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    print(r["label"], "n", r["n"], "r64", round(r["reference_residual_rms64"], 4), "gn", r["gn_steps"], "s", r["seconds"])
    for k in ("exact", "learned_K5J1"):
        print("  ", k, {a: round(b, 5) for a, b in r[k].items()})
