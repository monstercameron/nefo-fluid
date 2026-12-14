# Third-party notices

nefo-fluid is MIT-licensed (see `LICENSE`). It includes or depends on the following third-party work.

## NeDO: Neural Deformable Optimizer (Apache License 2.0)

- Source: https://github.com/zhojyu/nedo (commit `8124a20`, cloned 2026-12-13)
- Authors: Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin and Anka He Chen
- Licence: Apache License 2.0; the full text is in [`licenses/NeDO-Apache-2.0.txt`](licenses/NeDO-Apache-2.0.txt).
- What was used: the learned-optimizer design and training recipe, ported from NeDO's code to 2D particle fluids. This
  covers the network structure, the segment normalisation, log-scale clamping, the adaptive initial guess and the
  solver step structure. The files that contain adapted portions carry a header saying so: `sim/optimizer.py`,
  `sim/solver.py`, `sim/train.py` and `sim/fluid.py`. All of them were modified. Code that runs in the PTX and WGSL
  engines (`engine/`, `webgpu/`) re-implements this design.
- Paper: Zhou, Zhou, Cao, Macklin, Chen. *Neural Deformable Optimizer.* 2026. https://zhoujingyu.com/nedo.pdf

## Loaded at runtime from a CDN (not redistributed)

- **three.js** (MIT, the three.js authors), used by `viewer/`, `viewer3d/` and `pool3d/`: https://github.com/mrdoob/three.js
- **KaTeX** (MIT, Khan Academy and contributors), used to render the maths in `docs/index.html`: https://github.com/KaTeX/KaTeX

## Tools

- Code written with **Claude Code** (Anthropic; Claude Opus 5.5 and its subagents) under human direction.
- Peer review by **Gemini 4 Neon** (Google) and **GPT-6.3 Astra** (OpenAI) through the T3 Code app. Their replies
  are archived in `review/`.
- Training ran on rented NVIDIA RTX 5090s from Vast.ai.
