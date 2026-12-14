# launch.sh <box number>: upload code, bootstrap, start that box's jobs from jobs.txt (detached on the box).
. "$(dirname "$0")/common.sh"
b=$1; read -r label id ip port dph status start < <(grep "^${PREFIX}$b " $F/endpoints.txt)
[ -z "$ip" ] && { log "launch $b: no endpoint"; exit 1; }
scp $SSH_OPTS -P $port $F/nefo-code.tgz root@$ip:~/nefo-code.tgz > /dev/null || { log "launch $b: upload failed"; exit 1; }
box_ssh $ip $port 'bash -s' < $F/remote/bootstrap.sh > $F/bootstrap-$b.log 2>&1
grep -q BOOTSTRAP_OK $F/bootstrap-$b.log || { log "launch $b: bootstrap failed (see bootstrap-$b.log)"; exit 1; }
grep -v '^#' $F/jobs.txt | while IFS='|' read -r box name cmd; do
  [ "$box" = "$b" ] || continue
  q=$(printf '%q' "$cmd")
  box_ssh $ip $port "cd ~/nefo || exit 1; setsid nohup bash remote/run_job.sh $name $q > /dev/null 2>&1 < /dev/null &" < /dev/null
  log "launched $name on $label ($ip:$port)"
done
