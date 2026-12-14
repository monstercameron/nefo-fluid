# destroy.sh <label>|--all : destroy our labelled boxes only, one numeric id at a time.
. "$(dirname "$0")/common.sh"
bash $F/endpoints.sh > /dev/null
while read -r label id ip port dph status start; do
  case "$label" in ${PREFIX}*) ;; *) continue;; esac
  [ "$1" = --all ] || [ "$1" = "$label" ] || continue
  [[ "$id" =~ ^[0-9]+$ ]] || { log "REFUSED destroy: bad id '$id'"; continue; }
  $V destroy instance $id -y > /dev/null 2>&1 && log "destroyed $label id=$id" || log "destroy $label id=$id FAILED"
done < $F/endpoints.txt
