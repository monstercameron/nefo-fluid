# push_code.sh <file>...: copy changed sim files to every ready box (~/nefo/sim) and rebuild the package.
. "$(dirname "$0")/common.sh"
bash $F/package.sh > /dev/null
while read -r label id ip port dph status start; do
  [ -f $F/state/$label-$id.ready ] || continue
  scp $SSH_OPTS -P $port "$@" root@$ip:~/nefo/sim/ > /dev/null 2>&1 < /dev/null && log "pushed $* to $label" || log "push to $label FAILED"
done < $F/endpoints.txt
