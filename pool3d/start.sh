#!/bin/bash
# Start the pool3d server (WSL, ~/.venvs/nefo). Then open http://localhost:8797 (add ?webgl to force WebGL2).
# A test instance on its own port and settings file: NEFO_POOL_PORT=8803 NEFO_POOL_STATE=/tmp/pool-test.json start.sh
# From Windows Git Bash: MSYS_NO_PATHCONV=1 wsl bash /mnt/c/<path-to>/nefo-fluid/pool3d/start.sh
cd "$(dirname "$0")" || exit 1
exec ~/.venvs/nefo/bin/python -u server.py "$@"
