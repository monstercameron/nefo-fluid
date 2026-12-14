"""Browser vs native cross-check, native half: run a few steps on wgpu (Vulkan) from a fixed state and write
testdata/ (state, scene, native positions after every step). index.html?xcheck=1 runs the same steps in the browser
(Dawn / D3D12) from the same state and reports the per-step difference.

Usage (Windows): ~/.venvs/nefo-wgpu/Scripts/python.exe xcheck_native.py [--particles 1800 --iterations 5 --steps 10]
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from native import WgpuFluid, initial_state, scene_for  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="v5-ms-20k")
    parser.add_argument("--particles", type=int, default=1800)
    parser.add_argument("--hz", type=float, default=60)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--backend", default="Vulkan")
    parser.add_argument("--no-subgroups", action="store_true")
    args = parser.parse_args()
    out = HERE / "testdata"
    out.mkdir(exist_ok=True)
    scene = scene_for(args.particles, args.hz)
    x0, v0 = initial_state(scene)
    eng = WgpuFluid(HERE / "weights" / f"{args.weights}.json", scene, backend=args.backend,
                    subgroups=False if args.no_subgroups else None)
    eng.load_state(x0, v0)
    xs = []
    for _ in range(args.steps):
        eng.step(args.iterations)
        xs.append(eng.positions())
    x0.astype("<f4").tofile(out / "xcheck_x0.bin")
    v0.astype("<f4").tofile(out / "xcheck_v0.bin")
    np.stack(xs).astype("<f4").tofile(out / "xcheck_native.bin")
    meta = {"weights": args.weights, "scene": scene, "iterations": args.iterations, "steps": args.steps,
            "particles": eng.n, "native": eng.features}
    (out / "xcheck.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
