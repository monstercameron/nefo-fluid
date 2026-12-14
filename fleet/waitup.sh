# Poll until all our boxes are running with an SSH port that answers (max ~15 min).
. "$(dirname "$0")/common.sh"
for t in $(seq 1 60); do
  bash $F/endpoints.sh > /dev/null
  total=$(wc -l < $F/endpoints.txt); ok=0
  while read -r label id ip port dph status start; do
    [ "$status" = running ] && [ "$port" != - ] && box_ssh $ip $port true < /dev/null 2>/dev/null && ok=$((ok+1))
  done < $F/endpoints.txt
  echo "$(date -u +%T) $ok/$total up"
  [ $total -gt 0 ] && [ $ok -eq $total ] && exit 0
  sleep 15
done
echo "NOT ALL UP"; exit 1
