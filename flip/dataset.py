"""Training / benchmark set: pressure systems dumped from the live tank, with exact solutions.

    python flip/dataset.py [--dumps runs/debug/flip/dumps] [--out runs/debug/flip/data] [--tol 1e-8]

States come from flip/dump_driver.js generate() (rest, slosh 1 and 3 cm, pokes, splashes, dropped ball / crate /
stone, everything at once with a 4 cm slosh; at 20K / 35K / 50K particles and the 2x grids 160K / 400K). Each dump
is one real substep's system. Per grid this writes <out>/n<N>.pt: the stacked per-cell inputs (cell type, column
height, volume fraction, rhs, warm start = the previous substep's q), the tank's own answer (40 SOR sweeps from the
dumped WGSL run), and the exact solution (float64 Jacobi-PCG to ||r|| / ||b|| < tol), plus the grid metadata.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import poisson as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", default="runs/debug/flip/dumps")
    ap.add_argument("--out", default="runs/debug/flip/data")
    ap.add_argument("--tol", type=float, default=1e-8)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    groups = defaultdict(list)
    for p in sorted(Path(a.dumps).glob("n*.json")):
        groups[p.stem.split("_")[0]].append(p)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for tag, paths in groups.items():
        rows = defaultdict(list)
        meta = None
        for p in paths:
            D = P.load_dump(p)
            g = D["grid"]
            G = P.split_g(D["G_rhs"], g)
            sysd = P.build_system(g, G["ctype"], G["colh"], G["frac"], G["vel"])
            q_ex, its, rel = P.pcg_reference(sysd.to(dev), G["q"].to(dev), tol=a.tol)
            if rel >= a.tol:
                print(f"  {p.stem}: PCG stopped at rel {rel:.2e}")
            rows["ctype"].append(G["ctype"].to(torch.int8))
            for k in ("colh", "frac", "rhs"):
                rows[k].append(G[k])
            rows["q_warm"].append(G["q"])
            rows["q_sor"].append(D[f"q_sor{g.iterations}"].reshape(g.shape))
            rows["q_exact"].append(q_ex.cpu())
            rows["pcg_iters"].append(torch.tensor(its))
            rows["family"].append(D["meta"].get("family", ""))
            meta = {k: v for k, v in D["meta"].items() if k not in ("arrays", "name", "family")}
        out = {k: (v if k == "family" else torch.stack(v)) for k, v in rows.items()}
        out["meta"] = meta
        out["names"] = [p.stem for p in paths]
        torch.save(out, Path(a.out) / f"{tag}.pt")
        print(f"{tag}: {len(paths)} systems, grid {meta['nx']}x{meta['ny']}x{meta['nz']}, liquid cells "
              f"{int((out['ctype'] == 1).sum(dim=(1, 2, 3)).float().mean())}, PCG iters (warm) "
              f"{int(out['pcg_iters'].float().mean())}")


def load(path, dev="cpu"):
    """The systems of one grid file as poisson.System objects with their warm start, SOR-40 and exact q."""
    d = torch.load(path, weights_only=False)
    g = P.Grid.from_meta(d["meta"])
    out = []
    for i in range(len(d["names"])):
        ctype = d["ctype"][i].float()
        # the rhs is stored, so the face velocities are not needed: rebuild the rows and put the rhs back
        sysd = P.build_system(g, ctype, d["colh"][i], d["frac"][i], [torch.zeros(g.fshape(a)) for a in range(3)])
        sysd.rhs = d["rhs"][i]
        out.append({"sys": sysd.to(dev), "q_warm": d["q_warm"][i].to(dev), "q_sor": d["q_sor"][i].to(dev),
                    "q_exact": d["q_exact"][i].to(dev), "family": d["family"][i], "name": d["names"][i]})
    return g, out


if __name__ == "__main__":
    main()
