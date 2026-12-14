#!/bin/bash
# All three scenes' causal oracle rollouts in parallel (9 single-thread processes).
here="$(dirname "$0")"
bash "$here/run_oracle_rollouts.sh" u_tube &
bash "$here/run_oracle_rollouts.sh" pool &
bash "$here/run_oracle_rollouts.sh" wave_tank &
wait
