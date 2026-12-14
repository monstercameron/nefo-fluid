# Rent N (default 4) RTX 5090 boxes labelled nefo-fleet-1..N. Refuses if any of ours already exist.
. "$(dirname "$0")/common.sh"
# rent.sh <total wanted> : tops the fleet up to that many boxes, labels continue after the highest existing one.
N=${1:-4}
bash $F/endpoints.sh > /dev/null
have=$(wc -l < $F/endpoints.txt)
[ $have -ge $N ] && { echo "already $have boxes"; exit 0; }
$V search offers 'gpu_name=RTX_5090 num_gpus=1 reliability>0.985 verified=true rentable=true direct_port_count>=1 disk_space>=40 inet_down>=300 cpu_cores_effective>=16' -o dph_total --raw > /tmp/nefo_offers.json
python3 -c "
import json; o=json.load(open('/tmp/nefo_offers.json'))[:$N*3]
print('\n'.join(f\"{x['id']} {x['dph_total']:.3f}\" for x in o))" > /tmp/nefo_offer_ids.txt
free_labels() { for k in $(seq 1 $N); do grep -q "^${PREFIX}$k " $F/endpoints.txt || echo $k; done; }
labels=($(free_labels)); n=0
while read -r id price; do
  [ $n -ge ${#labels[@]} ] && break
  grep -q " $id " $F/endpoints.txt && continue
  i=${labels[$n]}
  r=$($V create instance $id --image pytorch/pytorch:latest --disk 40 --ssh --direct --label ${PREFIX}$i --raw 2>&1 < /dev/null)
  if echo "$r" | grep -q '"success": *true'; then log "rented ${PREFIX}$i offer=$id \$$price/h"; n=$((n+1)); else log "offer $id failed: $(echo $r | cut -c1-150)"; fi
done < /tmp/nefo_offer_ids.txt
[ $n -lt ${#labels[@]} ] && log "WARNING: only $n of ${#labels[@]} rented"
