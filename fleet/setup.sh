# setup.sh <label>: upload code and bootstrap one box; marks state/<label>-<id>.ready or counts a failure.
. "$(dirname "$0")/common.sh"
read -r label id ip port dph status start < <(grep "^$1 " $F/endpoints.txt)
[ -z "$ip" ] && exit 1
key=$F/state/$label-$id
if scp $SSH_OPTS -P $port $F/nefo-code.tgz root@$ip:~/nefo-code.tgz > /dev/null 2>&1 \
   && box_ssh $ip $port 'bash -s' < $F/remote/bootstrap.sh > $F/bootstrap-$label.log 2>&1 \
   && grep -q BOOTSTRAP_OK $F/bootstrap-$label.log; then
  touch $key.ready; log "setup ok: $label ($ip:$port) $(grep -E '^torch|upgraded' $F/bootstrap-$label.log | tail -1)"
else
  echo x >> $key.fail; log "setup FAILED: $label ($(wc -l < $key.fail) times)"
fi
rm -f $key.lock
