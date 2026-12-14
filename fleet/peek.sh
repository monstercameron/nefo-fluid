# Latest training line (step, seconds) of every job on every running box.
. "$(dirname "$0")/common.sh"
while read -r label id ip port dph status start; do
  [ "$status" = running ] && [ "$port" != - ] || continue
  box_ssh $ip $port 'cd ~/nefo/runs 2>/dev/null && for f in *.log; do [ -f "$f" ] || continue; l=$(grep "\"step\"" $f | tail -n1); echo "'$label' ${f%.log} $(echo $l | python3 -c "import json,sys; r=json.loads(sys.stdin.read() or \"{}\"); print(r.get(\"step\"), r.get(\"seconds\"), round(r.get(\"step\",0)/max(r.get(\"seconds\",1),1),2), \"steps/s\") if r else print(\"starting\")")"; done; ls *.DONE *.FAILED 2>/dev/null; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader' < /dev/null
done < $F/endpoints.txt
