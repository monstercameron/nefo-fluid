#!/bin/bash
# Launch the static oracle decomposition for the three scenes in parallel (CPU, 3 threads each) and wait.
cd "$(dirname "$0")/.."
for s in pool u_tube wave_tank; do
  FORENSICS_CPU=1 FORENSICS_THREADS=3 /root/.venvs/nefo/bin/python -u forensics/oracle.py --scene "$s" --phase "${1:-static}" ${2:+--modes "$2"} > "../results/forensics/log_oracle_${s}_${1:-static}.txt" 2>&1 &
done
wait
echo all-done
