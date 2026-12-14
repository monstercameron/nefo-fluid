# Runs on the box: run_job.sh <name> <shell command run from ~/nefo/sim>. Marks ~/nefo/runs/<name>.DONE or .FAILED.
name=$1; shift
cd ~/nefo/sim && mkdir -p ../runs
if bash -c "$*" > ../runs/$name.log 2>&1; then touch ../runs/$name.DONE; else touch ../runs/$name.FAILED; fi
