# nefo-fluid: continuation notes and next steps

Written 2026-12-14 at the end of a research block, so the next block can start cold. History lives in
[`DEVLOG.md`](DEVLOG.md); the paper's [update section](docs/index.html#update-2026-12-14) has the same results in
prose.

## Where things stand

| Track | State | Verdict |
|---|---|---|
| **3D fish tank, classical MAC-grid FLIP/APIC** (`webgpu/tank3d_flip.*`, `webgpu/shaders/flip3d.wgsl`) | Live on Pages. Passes almost every gate the peers agreed, at 20K and 50K. | Ship it as the demo. The 2 cm slosh τ at 20K is borderline (38.9 s against a 40 s floor). |
| **2D classical PBF** (`webgpu/pbf_audit.js`, `engine/pbf.cu`) | Skin bug fixed; passes the 2D gates. | The baseline any learned model must beat. |
| **3D PBF tank** (`webgpu/tank3d.*`) | Elastic floor of 40–55 Pa; τ 5–6 s. | Not tunable to target; superseded by FLIP. |
| **Learned optimizer, best: `ffC-full-nbhd`** (force features + neighbourhood gate) | Calm pool on 2 of 3 seeds; over-damped; runs on the PTX engine. | First quality gate crossed; not robust, not faster than PBF. |
| **Learned λ warm start for PBF** (`sim/lam_*.py`) | Step 0 says no-go. 5K killed (≤ 12% headroom); 10K open (46% headroom) but the oracle fails the pool. | Stop, unless the one deciding run below passes. |
| **Learned pressure solve for FLIP** (`flip/`) | Torch port exact; baselines measured at 20K; draft design. | No room at shipping grids (0.26 ms per solve). Only worth it at 2×+ grids, against multigrid-preconditioned CG. |

## What works, so build on it

- **Engine support:** `engine/engine.py` and `engine/kernels.cu` run force-feature, neighbourhood-gated checkpoints,
  and `engine/check.py --k-water` validates them.
- **Viewers** (`viewer3d/server.py`, `pool3d/server.py`) apply each checkpoint's `train_config.k_water`. The viewer has
  a calm `pool` scene.
- **Fleet:** `fleet/controller2.sh` destroys idle boxes now; the `queue_len` bug is fixed.
  - **Known flaw:** it rents up to `WANT` boxes whenever the queue is non-empty, even when live boxes have free slots.
    Run it with `WANT` = the number of boxes you actually need, or fix the rent condition to count free slots first.
- **FLIP dump pipeline** (`flip/dump_driver.js`, `flip/dump_server.py`, `flip/verify.py`) and the headless harness
  (`webgpu/scratch/flip/cdp.mjs`, `harness.js`; scratch, not committed) give exact WGSL-state checks.

## Next steps, ranked

1. **Clean timings of the learned model on the engine.** Use an idle GPU, with no viewer or pool running.
   - Measure `ffC-full-nbhd` and `ffB-basic-nbhd` at K = 3 / 5 + J1 and 1.8K / 5K / 10K / 50K / 100K, with a min and
     median of 9 runs.
   - The current numbers (1.1 ms at 1.8K, 5–18 ms at 10K) came from a shared GPU and are not trustworthy.
2. **Seed robustness.** Find why seed 1203 of `ffC-full-nbhd` churns (0.28 m/s) while seeds 317 and 911 are calm.
   - Evaluate `ffB-basic-nbhd-s3` and `ffA-plain-nbhd-s3`; they were queued but never ran.
   - Do this before any new recipe: a result that holds on 2 of 3 seeds is not a result.
3. **Over-damping.**
   - Measure the U-tube period and decay, and the first crest of the wave tank, against an exact reference: the exact
     solver at 1.8K, K = 500, which is calm on obstacle-free scenes.
   - If over-damping is confirmed, try a dissipation-matched loss term or a lower gate strength (`--residual-gate` 2–3).
4. **Head-to-head with PBF at equal milliseconds.** Same scenes, same particle counts, with the gates from
   `webgpu/PBF_AUDIT.md`. This is the north-star comparison; until the learned model wins it somewhere, it is a research
   result, not a product.
5. **Scale is the opening** (owner direction): larger bodies of water, 100K–1M particles.
   - Measure how PBF's iterations-to-pass grow with N and depth.
   - A learned step or warm start only pays where iterations dominate.
   - Also run the one deciding λ job: CG Λ\* + P_2h + 2 polish at 10K (`lam0-star2-10k` / `lam0-p2h2-10k`, about $1).
     Then decide whether the λ line continues at large N only.
6. **The 3D pool from slices** (`pool3d/`): batch all slices into one engine call, as one CUDA graph, with pairs never
   crossing slices.
   - Target: 16 slices × about 1,100 particles in 4–6 ms.
   - Today it runs at about half real time. The owner judged its look "mid", so treat it as a demo, not a deliverable.
7. **A real 3D learned model,** only if 1–4 succeed in 2D. That means a 3D energy, 3D training, and the PTX/WGSL engines
   in 3D. The owner's goal is the learned model in the 3D fish tank; this is the honest path to it.
8. **FLIP tank polish:**
   - the τ at 20K / 2 cm;
   - the late period drift at 50K;
   - optional secondary visual spray (2–4K droplets);
   - finish the learned-Poisson benchmark rows (35K, 50K, 400K, network timing in `flip/learned.py --time`) before any
     spend.

## Process rules that held up

- **Peer review:** both peers (Gemini, Astra) review every design before spend and every result after. Replies go in
  `review/`.
- **Visual check:** inspect every candidate on all scenarios before calling it better.
- **First cell of every clip:** the exact solver.
- **The laptop only does inference.** Training goes to the rented fleet. Keep within the spend cap; this block ended
  at $34.79 of $48.
- **Public repo:** run the privacy scan before every push.

## Where the open evidence lives

| Evidence | Location |
|---|---|
| Learned-model results | `runs/fleet/*/energy.jsonl` (gitignored; numbers copied into `DEVLOG.md` and the paper) |
| Candidate gallery, partial | `results/candidates/ffC-full-nbhd/verdict.md` and contact sheets |
| λ Step 0 | `results/lambda_init/step0-frontier.md` |
| FLIP learned-Poisson draft | `review/flip-learned-poisson-design.md` |
| Peer rounds 7–12 | `review/*round*.md` |
