# viewer3d: the learned fluid, live in 3D

Start (WSL venv `~/.venvs/nefo`, needs `websockets`): `bash viewer3d/start.sh`. From Git Bash, use `MSYS_NO_PATHCONV=1 wsl bash /mnt/c/<path-to>/nefo-fluid/viewer3d/start.sh`. Then open http://localhost:8796 (add `?webgl` to force the WebGL2 backend).
`server.py` steps 1-4 tanks on the GPU at 60 Hz sim time and streams the particles over a WebSocket on the same port. Each tank has:
- a stepper: the PTX engine, PyTorch (the slow path for shapes the engine can't run), or the exact L-BFGS reference (`sim/exact.py`, which takes minutes per step);
- a checkpoint from `runs/` and `runs/fleet/` (*Refresh models* rescans; a weight change is a hot swap, not a reset);
- a K value.
The page (`index.html` + `main.js`, three.js WebGPU) draws a screen-space liquid surface by default:
- sphere depth plus thickness, then bilateral smoothing, normals, refraction, Beer-Lambert absorption, Fresnel and foam;
- a *particles* view is also available.
Drag the water to push it, or click to splash; this happens in every tank at the same spot.
*Items* (`objects.js`, server side `bodies2d.py`): pick a ball, stone, crate or log and click a tank to drop it (into that tank or all tanks); it floats, sinks and tumbles with the fluid, two-way coupled. *Clear items* or Reset removes them. *Lockstep* holds all tanks on the same sim tick.
The HUD shows render fps and GPU ms. Each tank's label shows its model, step ms, % of the 4 ms budget, spray % (isolated particles) and mean height.
