# Round 7 synthesis: Gemini 4 Neon (high) and GPT-6.3 Astra (high), 2026-12-14
Full replies: review/gemini-round7.md and review/astra-round7.md.

## Agreed
1. **Classical PBF is the production fish-tank solver now.** The fish tank must not wait on the learned research.
2. **The learned research changes question.** It becomes: can a small learned part make a classical solver faster or
   better? Both rank (b) first: a tiny learned pressure/λ initialiser or relaxation inside PBF/DFSPH.
   - It runs once per substep, has width 16–48, outputs a scalar, and acts through J^T λ. That keeps it curl-free and
     momentum-conserving, and leaves a fixed point at rest.
   - Ranking of the other options:
     - (c) a classical step plus a constrained residual: second;
     - (a) the primal optimizer plus coarse correction: a limited close-out of about $3–5;
     - (d) a direct surrogate: rejected.
   - Astra:
     - Compare it against the cheapest classical configuration that passes the gate, not against 4×6.
     - Always report: the network disabled, a deterministic warm start, and the cheap classical step alone.
     - Note that PBF's λ is incremental, so naively reusing the last λ is a poor warm start.
3. **force-features: the idea is sound, but fix it before spending.**
   - Add local compliance: q = −g/(D·s) and log(D·dt²/m).
   - Add the diagonal shares per term, and the dimensionless groups G = g·dt²/s and R = k·dt²/s².
   - Use asinh(C/0.01) and a wall-aware free surface.
   - Add the density rate Ċ.
   - Add cheap directional moments accumulated in the pair pass (no edge MLPs).
   - Give the coarse cells mass-weighted, solid-aware pooling plus C⁺.
   - Split the terms in a single fused pass: 2–3 extra autograd passes cost throughput and cause fp32 cancellation.
   - Pair it with a fixed-point head.
   - Astra's three-run ablation: plain / force-features / force + compliance + Ċ.
4. **Training throughput.** Both list:
   - remove host syncs (`unique`, `nonzero`, `.tolist()`, gradient-health readback);
   - use static scene buckets so CUDA graphs and `torch.compile` work;
   - use bigger packed batches;
   - Gemini: BF16 on the GNN, and MPS with 6–8 jobs per GPU.
   - Astra: measure aggregate particle-iterations per dollar for 1, 2 and 4 jobs per GPU.
5. **PBF has real flaws to fix before scaling it up or going 3D:**
   - the neighbour list is built once per substep with zero skin;
   - maxn = 64 truncates silently and asymmetrically;
   - wall/obstacle projection order, single pass;
   - no obstacle-velocity contact condition;
   - only four obstacles;
   - compression grows with N at a fixed 4×6;
   - the fp32 clock.
6. **The PBF comparison is fair as a production comparison, not as a controlled one.** PBF benefits from:
   - 4 substeps (a 16× smaller gravity step);
   - XSPH at 240 Hz (γ ≈ 3/s);
   - s_corr repulsion, which `packed_energy` lacks;
   - softer water (about 50×).

   Astra's inference-only control: rerun the learned checkpoints at 1×K5, 2×K2 and 4×K1, each + J1, at the same frame.
7. **The 3D fish tank needs genuine 3D,** not coupled 2D slices.
   - In 3D at h = 2.6s there are about 80 neighbours, so maxn = 64 would truncate the interior.
   - Use h ≈ 2.0–2.1s, or neighbour capacity 128–160 with overflow diagnostics.
   - Target 20–50K particles, with 27-cell scans and a 3D wall fill.
   - Measure display p95 as well as sim time.
   - Astra: first drive the existing 2.5D viewer with PBF, then 3D in parallel.

## Visual acceptance for the aquarium (both, merged)
- Untouched for 10 s: a mirror-flat surface with still optics; caustics must not dance on calm water.
- Gentle and strong pokes: circular 3D ripples that reflect off all 4 panes and settle.
- Floating ball or crate: displacement, bobbing and wake.
- Sinking stone: splash, bottom contact.
- Camera orbit: real depth, no flat curtains.
- Meniscus and the glass–water contact; refraction kinks at the waterline; Fresnel.
- Foam only on impacts, gone within about 1.5 s.
- No inflation or drift over a long run.
- Display at 60 fps.
- The owner's full scenario release gate is retained.

## Decision (coordinator)
1. **Now, with no fleet spend:**
   - (i) PBF→2.5D viewer: the agent is already running;
   - (ii) a new genuine 3D PBF fish tank in WGSL, with the neighbour and overflow fixes built in;
   - (iii) PBF audit: neighbour skin and overflow, the XSPH × s_corr factorial, and the substep/iteration frontier.
2. **Fleet, once the fixes land:**
   - the force-feature 3-run ablation;
   - the r6a close-out (k-water + mode-prob);
   - the learned-checkpoint substep control.
3. **The learned λ-initialiser** is designed after the PBF frontier gives the cheapest passing configuration. Its design
   goes to both peers before any spend.
