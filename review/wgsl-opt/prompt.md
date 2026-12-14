You are optimizing a WGSL compute-shader inference engine for a learned 2D fluid solver. The goal is real-time
fluid for games: a 4 ms GPU budget per 60 Hz frame. You have full access to this project folder
(nefo-fluid). Work hard and get the shaders as fast as possible without breaking correctness.

## Where things are
- `webgpu/WEBGPU_LOG.md`: design, kernels, dispatch list, check and bench tables, bottlenecks. Read it first.
- `webgpu/shaders/fluid.wgsl` (all kernels, ~1100 lines), `webgpu/shaders/rowsum_sg.wgsl`, `rowsum_wg.wgsl`.
- `webgpu/native.py` (wgpu-py host, Vulkan), `webgpu/fluid.js` (browser host). They share the dispatch list and
  parse the `Params` struct from the WGSL.
- `webgpu/check.py` (correctness vs the PyTorch reference via WSL `ref.py`) and `webgpu/bench.py` (native bench).
- The CUDA/PTX engine it was ported from: `engine/kernels.cu`, `engine/engine.py`, `engine/ENGINE_LOG.md`. It is
  2.5-5.5x faster because its MLP uses tensor cores. Read only; do not edit `engine/`.

## The problem
At 10K particles K=5 one step costs 11-15 ms (PTX: about 2.5-3.3 ms). The two MLP kernels, `block_fine` and
`post_block`, are 80-90% of each iteration and run 4-7x slower than the PTX versions. Dispatch overhead is
negligible.

## Ideas, yours to beat
1. Vulkan cooperative-matrix on the native path (the adapter advertises it). Keep a portable fallback for the
   browser.
2. Re-tile the MLPs: 8x6 register tiles, fp16 workgroup tiles, fewer reloads of weights, f16 math (`shader-f16` is
   available on both Chrome/Dawn and Vulkan) where accuracy allows.
3. Fusion: recompute h0 inside block_fine; fold post_pre into post_block; two-level reduction for `scale`.
4. Anything else: layout (SoA/AoS, packing), neighbour-list format, occupancy, workgroup sizes, subgroup matmul.

## Rules
- Work in place in `webgpu/`. Before you start, copy the current verified version to `webgpu/baseline/` (shaders,
  native.py, fluid.js) so we can always compare and roll back.
- Correctness gate: `check.py` must still PASS for every configuration in `webgpu/check_results/`, with the
  tolerances unchanged.
  - Run: `%USERPROFILE%\.venvs\nefo-wgpu\Scripts\python.exe webgpu\check.py`. It calls WSL for the reference.
  - If f16 math needs a looser tolerance, stop and report the error numbers instead of loosening the check.
- Benchmark with `%USERPROFILE%\.venvs\nefo-wgpu\Scripts\python.exe webgpu\bench.py`. Report ms per step for 1.8K,
  10K, 50K and 100K particles at K=3/5/10, before and after, as "% of the 4 ms budget".
  - The GPU is shared with other jobs. Use best-of-N and rerun the baseline in the same session.
- Keep the browser host working (`fluid.js` must run the same shaders). If a change is native-only (for example
  cooperative matrix), keep a portable path and say which path each number is for.
- This laptop does inference only: no training. Do not touch `engine/`, `sim/`, `fleet/`, `runs/fleet/`,
  `viewer3d/` or `pool3d/`. Ports 8791, 8796 and 8797 belong to others.
- Append what you tried and measured to `webgpu/WEBGPU_LOG.md` under a new section "Gemini optimization pass".
  Include failures.

## Reply with
- The before/after table.
- What made the difference.
- What you tried that did not help.
- The check verdict.
- What is left.
