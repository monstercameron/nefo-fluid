#!/bin/bash
# Patch prototypes in parallel (one process per patch, pool + dam break, 10 s each), CPU, 2 threads each.
cd "$(dirname "$0")/.."
for p in "$@"; do
  FORENSICS_CPU=1 FORENSICS_THREADS=1 /root/.venvs/nefo/bin/python -u forensics/patch_bench.py --model e5-b3-long --patches "$p" --scenes pool,dam > "../results/forensics/log_patch_$p.txt" 2>&1 &
done
wait
echo patches-done
