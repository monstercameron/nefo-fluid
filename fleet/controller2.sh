# Queue controller (one per fleet). Every 60 s: spend cap; set up new boxes; keep SLOTS jobs per box from queue.txt
# ("name|command", run in ~/nefo/sim); replace boxes stuck loading or failing setup while work remains; final pull and
# destroy a box when it is idle and the queue is empty; pull every 10 min. Touch $F/STOP to exit (boxes untouched).
. "$(dirname "$0")/common.sh"
SLOTS=${SLOTS:-2}; WANT=${WANT:-4}
start_credit=$(cat $F/credit_start.txt); tick=0
queue_len() { local n; n=$(grep -cv '^\s*\(#\|$\)' $F/queue.txt 2>/dev/null); echo ${n:-0}; }   # grep -c prints 0 and exits 1 on no match
pop_job() { local line; line=$(grep -v '^\s*\(#\|$\)' $F/queue.txt | head -n1); [ -z "$line" ] && return 1
  grep -vxF "$line" $F/queue.txt > $F/queue.tmp; mv $F/queue.tmp $F/queue.txt; echo "$line"; }
while true; do
  [ -f $F/STOP ] && { log "controller2: STOP file, exiting (boxes untouched)"; exit 0; }
  bash $F/endpoints.sh > /dev/null
  credit=$($V show user --raw 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin)['credit'])" 2>/dev/null)
  spent=$(python3 -c "print(round($start_credit-${credit:-$start_credit}, 3))")
  live=$(wc -l < $F/endpoints.txt); ql=$(queue_len)
  if python3 -c "import sys; sys.exit(0 if $spent >= $CAP else 1)"; then
    log "controller2: spend \$$spent reached cap \$$CAP: final pull and destroy all"; bash $F/pull.sh; bash $F/destroy.sh --all; exit 0
  fi
  now=$(date +%s); summary=""
  while read -r label id ip port dph status start; do
    key=$F/state/$label-$id
    if [ "$status" != running ] || [ "$port" = - ]; then
      if [ $((now - start)) -gt 1200 ] && [ "$ql" -gt 0 ]; then log "controller2: $label stuck '$status' 20 min, replacing"; bash $F/destroy.sh $label < /dev/null; fi
      summary="$summary $label:$status"; continue
    fi
    if [ ! -f $key.ready ]; then
      if [ -f $key.fail ] && [ $(wc -l < $key.fail) -ge 2 ]; then log "controller2: $label failed setup twice, replacing"; bash $F/destroy.sh $label < /dev/null
      elif [ ! -f $key.lock ]; then touch $key.lock; bash $F/setup.sh $label < /dev/null & fi
      summary="$summary $label:setup"; continue
    fi
    running=$(box_ssh $ip $port 'pgrep -fc "[r]emote/run_job.sh"; true' < /dev/null 2>/dev/null)
    [[ "$running" =~ ^[0-9]+$ ]] || { summary="$summary $label:unreachable"; continue; }
    while [ "$running" -lt "$SLOTS" ] && job=$(pop_job); do
      bash $F/assign.sh $label "${job%%|*}" "${job#*|}" < /dev/null; running=$((running+1)); sleep 2
    done
    if [ "$running" -eq 0 ] && [ "$(queue_len)" -eq 0 ]; then
      bash $F/pull.sh < /dev/null; log "controller2: $label idle and queue empty, destroying"; bash $F/destroy.sh $label < /dev/null
    fi
    summary="$summary $label:$running"
  done < $F/endpoints.txt
  ql=$(queue_len)
  if [ "$ql" -gt 0 ] && [ "$live" -lt "$WANT" ]; then bash $F/rent.sh $WANT > /dev/null; fi
  echo "$(date -u +%FT%TZ) spent=\$$spent cap=\$$CAP credit=${credit:-?} queue=$ql boxes:$summary" > $F/status.txt
  [ "$live" -eq 0 ] && [ "$ql" -eq 0 ] && [ $tick -gt 0 ] && { bash $F/pull.sh; log "controller2: done, no boxes, queue empty (spent \$$spent)"; exit 0; }
  [ $((tick % 10)) -eq 0 ] && bash $F/pull.sh
  tick=$((tick+1)); sleep 60
done
