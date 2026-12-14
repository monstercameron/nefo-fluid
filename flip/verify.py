"""Check the torch port (flip/poisson.py) against systems dumped from the live WGSL tank (flip/dump_driver.js).

    python flip/verify.py runs/debug/flip/dumps/verify_*.json

Per dump: cell types and column heights rebuilt from the P2G output and the solids (k_columns), the prepared face
velocities (k_face_prep), the rhs (k_rhs), SOR after 1 / 5 / 40 sweeps from the dumped warm start (k_sor), the
residual statistics (k_resid) and the projected velocities (k_project).
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import poisson as P  # noqa: E402


def rel(a, b):
    return float((a - b).abs().max() / b.abs().max().clamp(min=1e-30))


def main(paths):
    for path in paths:
        D = P.load_dump(path)
        g = D["grid"]
        G = P.split_g(D["G_rhs"], g)
        S = P.Solids(D["F_rhs"])
        ct, colh = P.columns(g, G["frac"], S)
        ct_bad = int((ct != G["ctype"]).sum())
        vel, ftype = P.face_prep(g, G["vel0"], G["ctype"], S)
        dvel = max(float((v - w).abs().max()) for v, w in zip(vel, G["vel"]))
        ft_bad = sum(int((f != w).sum()) for f, w in zip(ftype, G["ftype"]))
        sysd = P.build_system(g, G["ctype"], G["colh"], G["frac"], G["vel"])
        rhs_rel = rel(sysd.rhs, G["rhs"])
        sysr = P.build_system(g, ct, colh, G["frac"], vel)
        rhs_rb = rel(sysr.rhs, G["rhs"])
        q0 = G["q"]
        out = [f"{Path(path).stem}: {g.nx}x{g.ny}x{g.nz} liq {int(sysd.liquid.sum())} bodies {len(S.active)} "
               f"slap {float(S.slap_c[3]) > 0}",
               f"  columns: ctype mismatches {ct_bad}, colh max diff {float((colh - G['colh']).abs().max()):.2e} m",
               f"  face prep: max |du| {dvel:.2e} m/s, ftype mismatches {ft_bad}",
               f"  rhs: rel max diff {rhs_rel:.2e} (from dumped types), {rhs_rb:.2e} (fully rebuilt)"]
        q, done = q0.clone(), 0
        for s in (1, 5, g.iterations):
            q = P.sor(sysd, q, s - done, g.omega)
            done = s
            ref = D[f"q_sor{s}"].reshape(g.shape)
            out.append(f"  SOR {s:2d}: rel max |q - q_wgsl| {rel(q, ref):.2e}")
        st = P.resid_stats(sysd, D[f"q_sor{g.iterations}"].reshape(g.shape))
        stq = P.resid_stats(sysd, q)
        F = D["F_res"]
        out.append(f"  residual of the WGSL q: max {st['res_max']:.4e} rms {st['res_rms']:.4e} rhs_max "
                   f"{st['rhs_max']:.4e} liq {st['liq']}")
        out.append(f"  residual of the torch q: max {stq['res_max']:.4e} rms {stq['res_rms']:.4e}")
        out.append(f"  WGSL k_resid:             max {float(F[P.EX_RES_MAX]):.4e} rms {float(F[P.EX_RES_RMS]):.4e} "
                   f"rhs_max {float(F[P.EX_RHS_MAX]):.4e} liq {int(F[P.EX_LIQ])}")
        vp = P.project(sysd, G["vel"], G["ftype"], D[f"q_sor{g.iterations}"].reshape(g.shape))
        vw = P.split_faces(D["vel_proj"], g)
        dproj = max(float(((a - b) * (f == P.F_LIQ)).abs().max()) for a, b, f in zip(vp, vw, G["ftype"]))
        div = P.divergence(g, vp)
        r = P.residual(sysd, D[f"q_sor{g.iterations}"].reshape(g.shape))
        # after projection div u = rhs - r + (div u - rhs): the residual plus the volume-correction target
        cons = float(((div - (P.divergence(g, G["vel"]) - G["rhs"]) - r) * sysd.liquid).abs().max())
        out.append(f"  project: max |du - du_wgsl| {dproj:.2e} m/s; |div u_new - (div u - rhs) - r| max {cons:.2e} "
                   f"(projection consistent with the rows)")
        print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1:])
