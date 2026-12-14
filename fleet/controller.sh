# One controller per fleet (run in background). Every 60 s: spend check against CAP, pull every 10 min, destroy a box
# once all its jobs are DONE/FAILED (after a final pull), destroy everything at the cap. Touch $F/STOP to exit.
. "$(dirname "$0")/common.sh"
start_credit=$(cat $F/credit_start.txt)
tick=0
while true; do
  [ -f $F/STOP ] && { log "controller: STOP file, exiting (boxes untouched)"; exit 0; }
  bash $F/endpoints.sh > /dev/null
  credit=$($V show user --raw 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin)['credit'])" 2>/dev/null)
  est=$(python3 -c "
import time
t=time.time(); s=0.0
for l in open('$F/endpoints.txt'):
    f=l.split(); s+=float(f[4])*max(0,t-int(f[6]))/3600 if int(f[6]) else 0
print(round(s,3))")
  spent=$(python3 -c "print(round(max($start_credit-${credit:-$start_credit}, $est), 3))")
  live=$(wc -l < $F/endpoints.txt)
  echo "$(date -u +%FT%TZ) live=$live credit=${credit:-?} spent=\$$spent (live-box est \$$est) cap=\$$CAP" > $F/status.txt
  if python3 -c "import sys; sys.exit(0 if $spent >= $CAP else 1)"; then
    log "controller: spend \$$spent reached cap \$$CAP: final pull and destroy all"
    bash $F/pull.sh; bash $F/destroy.sh --all; exit 0
  fi
  [ $live -eq 0 ] && [ $tick -gt 0 ] && { log "controller: no boxes left, exiting (spent \$$spent)"; exit 0; }
  if [ $((tick % 10)) -eq 0 ]; then bash $F/pull.sh; fi
  for b in $(cut -d" " -f1 $F/endpoints.txt | sed "s/^$PREFIX//"); do
    names=$(grep -v '^#' $F/jobs.txt | awk -F'|' -v b=$b '$1==b {print $2}')
    finished=1
    for n in $names; do [ -f $P/runs/fleet/$n.DONE ] || [ -f $P/runs/fleet/$n.FAILED ] || finished=0; done
    if [ $finished -eq 1 ] && [ -n "$names" ]; then
      bash $F/pull.sh; log "controller: box $b finished ($names)"; bash $F/destroy.sh ${PREFIX}$b
    fi
  done
  tick=$((tick+1)); sleep 60
done
