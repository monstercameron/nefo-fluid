#!/bin/bash
# Causal oracle rollouts for one scene: "base,exact", "coarse" and "fine" (l = 4s) in parallel, 2 CPU threads each.
cd "$(dirname "$0")/.."
scene="$1"
for modes in base,exact coarse fine; do
  FORENSICS_CPU=1 FORENSICS_THREADS=1 /root/.venvs/nefo/bin/python -u forensics/oracle.py --scene "$scene" --phase rollout --modes "$modes" > "../results/forensics/log_oracle_${scene}_rollout_${modes/,/-}.txt" 2>&1 &
done
wait
echo "$scene rollouts done"
