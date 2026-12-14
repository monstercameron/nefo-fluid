"""Export a LearnedOptimizer checkpoint (locked shape: width 96, depth 1, weighted, levels 4,16[,64], 1 coarse round)
to the WebGPU engine's weight layout: one little-endian float32 binary + a JSON layout file.

Layout (all offsets in vec2 = 2-float units; every tensor starts on an even float):
- nn.Linear weights (out, in) are stored transposed, [in][out] row-major ("T"), so a GNN tile thread that owns output
  columns reads one coalesced vec2 per k; the two 2-output heads (direction_head.2, scale_head.2) stay [out][in].
- biases and LayerNorm parameters as is.
- blocks: 0 fine (blocks.0), 1..3 coarse levels (levels.L.blocks.0), 4 post.

The JSON also carries the physics constants the hosts need and cannot recompute without torch (WALL_FILL, the
lattice-calibrated wall-fill polynomial from sim/fluid.py).

Usage (WSL): ~/.venvs/nefo/bin/python export.py [--weights ../runs/v5-ms/weights_020000.pt --name v5-ms-20k]
             (no arguments: export the three checkpoints of the brief)
"""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sim"))

from fluid import KERNEL_RADIUS, MAX_MOVE, WALL_FILL  # noqa: E402

DEFAULTS = [
    ("v5-ms-20k", "runs/v5-ms/weights_020000.pt"),
    ("v6-game", "runs/fleet/v6-game/weights.pt"),
    ("v7-60hz-3lvl", "runs/fleet/v7-60hz-3lvl/weights.pt"),
]


def export(path, name, out_dir):
    checkpoint = torch.load(path, map_location="cpu")
    config, sd = checkpoint["config"], checkpoint["network"]
    levels = list(config["level_factors"])
    assert config["width"] == 96 and config["depth"] == 1 and config["weighted"] and config["coarse_rounds"] == 1, config
    assert levels[:2] == [4.0, 16.0] and len(levels) in (2, 3), levels
    chunks, tensors = [], {}
    cursor = 0

    def put(key, tensor, layout):
        nonlocal cursor
        a = tensor.detach().float().numpy()
        if layout == "T":
            a = a.T
        shape = list(a.shape)
        a = np.ascontiguousarray(a, dtype="<f4").ravel()
        if len(a) % 2:
            a = np.concatenate([a, np.zeros(1, "<f4")])
        tensors[key] = {"offset": cursor // 2, "shape": shape, "layout": layout}
        chunks.append(a)
        cursor += len(a)

    def lin(key, prefix, layout="T"):
        put(key, sd[prefix + ".weight"], layout)
        put(key + "b", sd[prefix + ".bias"], "vec")

    lin("e1", "input_encoder.0")
    lin("e2", "input_encoder.2")
    put("onw", sd["output_norm.weight"], "vec")
    put("onb", sd["output_norm.bias"], "vec")
    lin("d1", "direction_head.0")
    lin("d2", "direction_head.2", "rows")
    lin("s1", "scale_head.0")
    lin("s2", "scale_head.2", "rows")
    prefixes = {0: "blocks.0."} | {1 + L: f"levels.{L}.blocks.0." for L in range(len(levels))} | {4: "post."}
    for b, pre in prefixes.items():
        put(f"blk{b}_n1g", sd[pre + "norm1.weight"], "vec")
        put(f"blk{b}_n1b", sd[pre + "norm1.bias"], "vec")
        put(f"blk{b}_n2g", sd[pre + "norm2.weight"], "vec")
        put(f"blk{b}_n2b", sd[pre + "norm2.bias"], "vec")
        put(f"blk{b}_Wp", sd[pre + "projection.weight"], "T")
        put(f"blk{b}_pb", sd[pre + "projection.bias"], "vec")
        put(f"blk{b}_W1", sd[pre + "mlp.0.weight"], "T")
        put(f"blk{b}_b1", sd[pre + "mlp.0.bias"], "vec")
        put(f"blk{b}_W2", sd[pre + "mlp.2.weight"], "T")
        put(f"blk{b}_b2", sd[pre + "mlp.2.bias"], "vec")
    for L in range(len(levels)):
        put(f"lev{L}_back", sd[f"levels.{L}.back.weight"], "T")
        put(f"lev{L}_backb", sd[f"levels.{L}.back.bias"], "vec")
    data = np.concatenate(chunks).astype("<f4")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.bin").write_bytes(data.tobytes())
    layout = {
        "name": name, "source": Path(os.path.relpath(Path(path).resolve(), HERE.parent)).as_posix(), "step": int(checkpoint.get("step", -1)),
        "config": config, "floats": int(len(data)), "tensors": tensors,
        "physics": {"wall_fill": [float(c) for c in WALL_FILL], "kernel_radius": KERNEL_RADIUS, "max_move": MAX_MOVE,
                    "gravity": 9.81},
    }
    (out_dir / f"{name}.json").write_text(json.dumps(layout, indent=1))
    print(json.dumps({"name": name, "floats": int(len(data)), "levels": levels}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights")
    parser.add_argument("--name")
    parser.add_argument("--out", default=str(HERE / "weights"))
    args = parser.parse_args()
    jobs = [(args.name or Path(args.weights).stem, args.weights)] if args.weights else \
        [(n, str(HERE.parent / p)) for n, p in DEFAULTS]
    for name, path in jobs:
        export(path, name, Path(args.out))


if __name__ == "__main__":
    main()
