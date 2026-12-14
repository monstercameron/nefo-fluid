. "$(dirname "$0")/common.sh"
for b in "$@"; do bash $F/destroy.sh ${PREFIX}$b; done
sleep 5; bash $F/rent.sh 4; bash $F/endpoints.sh
