"""Build the exact-solver reference cache (runs/reference-cache/exact_*.npz) used as the first cell of every clip.
Heavy: run it on a rented GPU, not the laptop."""
import argparse
import torch
from bench import SCENES
from sweep import reference_result, scene_at


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hz", default="60,120,200")
    parser.add_argument("--seconds", type=float, default=2.0)
    args = parser.parse_args()
    for hz in map(int, args.hz.split(",")):
        record_every = {200: 4, 120: 2, 60: 1}[hz]
        result = reference_result(scene_at(SCENES["dambreak"], hz), hz, int(round(args.seconds * hz)), record_every)
        print(hz, "Hz: ms/step", round(float(result["ms_per_step"]), 1), "final mean height",
              round(float(result["mean_height"][-1]), 3), "isolated last s",
              round(float(sum(result["isolated_fraction"][-hz:]) / len(result["isolated_fraction"][-hz:])), 4), flush=True)


if __name__ == "__main__":
    main()
