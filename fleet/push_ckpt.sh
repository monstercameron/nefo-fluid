# push_ckpt.sh <file>...: copy checkpoints/caches to every ready box (~/nefo/runs/ckpt).
. "$(dirname "$0")/common.sh"
while read -r label id ip port dph status start; do
  [ -f $F/state/$label-$id.ready ] || continue
  box_ssh $ip $port "mkdir -p ~/nefo/runs/ckpt" < /dev/null && scp $SSH_OPTS -P $port "$@" root@$ip:~/nefo/runs/ckpt/ > /dev/null 2>&1 < /dev/null && log "pushed ckpt $* to $label" || log "ckpt push to $label FAILED"
done < $F/endpoints.txt
