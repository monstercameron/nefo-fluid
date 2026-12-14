# Pull every box's ~/nefo/runs into runs/fleet/ (logs, markers, checkpoints).
. "$(dirname "$0")/common.sh"
mkdir -p $P/runs/fleet
while read -r label id ip port dph status start; do
  [ "$status" = running ] && [ "$port" != - ] || continue
  rsync -a --timeout=120 -e "ssh $SSH_OPTS -p $port" --exclude 'v5-ms-*-init.pt' root@$ip:nefo/runs/ $P/runs/fleet/ < /dev/null 2>> $F/pull-errors.log || log "pull from $label failed"
done < $F/endpoints.txt
