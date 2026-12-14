"""Converged classical reference (Astra: separate model error from optimizer error): L-BFGS to near
convergence every step on the same energy. If this also climbs the walls, the energy is at fault."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from bench import SCENES, rollout
from fluid import build_pairs, packed_clamp_box, pair_weights
from solver import lbfgs_solve
from sweep import scene_at


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hz", type=int, default=120)
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--seconds", type=float, default=1.5)
    parser.add_argument("--jitter", type=float, default=0.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    from dataclasses import replace
    scene = replace(scene_at(SCENES["dambreak"], args.hz), jitter=args.jitter)

    def step(ep):
        ep.pairs = build_pairs(ep.candidate, ep.params.h + 3 * ep.params.spacing)   # wide: L-BFGS cannot refresh
        ep.pair_weight = pair_weights(ep.x, ep.pairs, ep.params.h)
        _, _, x = lbfgs_solve(ep, args.iterations, history_size=30)
        ep.candidate = packed_clamp_box(x, ep.node_fields())
        ep.finish_step()

    record_every = 2 if args.hz == 120 else 4
    result = rollout(scene, torch.device("cuda"), step, int(args.seconds * args.hz), record_every)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    name = f"lbfgs{args.iterations}"
    result["positions"].tofile(out / f"{name}.pos.f32")
    result["compression"].tofile(out / f"{name}.c.f16")
    meta = {"scene": {"name": "dambreak", "tank_width": scene.tank_width, "spacing": scene.spacing, "h": scene.h,
                      "dt": scene.dt, "stiffness_ratio": scene.stiffness_ratio,
                      "particles": int(result["positions"].shape[1])},
            "record_every": record_every, "frames": int(result["positions"].shape[0]), "convergence": [],
            "methods": [{"id": name, "label": f"L-BFGS {args.iterations} it/step (near-converged reference), {args.hz} Hz",
                         "ms_per_step": result["ms_per_step"], "diverged_at": result["diverged_at"],
                         "mean_compression": result["mean_compression"], "max_compression": result["max_compression"]}]}
    (out / "meta.json").write_text(json.dumps(meta))
    print(json.dumps({"diverged_at": result["diverged_at"], "final_mean_height": result["mean_height"][-1],
                      "isolated_last": float(np.mean(result["isolated_fraction"][-args.hz // 2:])),
                      "peak_compression": max(result["max_compression"]), "ms_per_step": result["ms_per_step"]}))


if __name__ == "__main__":
    main()
