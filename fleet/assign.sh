# assign.sh <label> <name> <command>: start one queued job on a ready box (detached).
. "$(dirname "$0")/common.sh"
label=$1; name=$2; shift 2; cmd="$*"
read -r _ id ip port dph status start < <(grep "^$label " $F/endpoints.txt)
q=$(printf '%q' "$cmd")
box_ssh $ip $port "cd ~/nefo || exit 1; setsid nohup bash remote/run_job.sh $name $q > /dev/null 2>&1 < /dev/null &" < /dev/null \
  && { echo "$label $name $(date -u +%FT%TZ)" >> $F/state/assigned.txt; log "assigned $name -> $label"; }
