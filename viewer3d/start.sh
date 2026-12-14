#!/bin/bash
# Start the live 3D viewer server (WSL, ~/.venvs/nefo). Then open http://localhost:8796
# From Windows Git Bash: MSYS_NO_PATHCONV=1 wsl bash /mnt/c/<path-to>/nefo-fluid/viewer3d/start.sh
cd "$(dirname "$0")" || exit 1
exec ~/.venvs/nefo/bin/python -u server.py "$@"
