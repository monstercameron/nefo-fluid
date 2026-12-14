# Writes $F/endpoints.txt: "label id ip port dph status start_unix" for our labelled boxes.
. "$(dirname "$0")/common.sh"
timeout 120 $V show instances --raw > /tmp/nefo_inst.json 2>/dev/null || { echo "vastai failed"; exit 1; }
python3 - "$PREFIX" "$F/endpoints.txt" <<'PY'
import json, sys
prefix, out = sys.argv[1], sys.argv[2]
rows = []
for x in json.load(open('/tmp/nefo_inst.json')):
    label = x.get('label') or ''
    if not label.startswith(prefix):
        continue
    p = (x.get('ports') or {}).get('22/tcp')
    port = p[0]['HostPort'] if p else '-'
    rows.append(f"{label} {x['id']} {x.get('public_ipaddr') or '-'} {port} {x.get('dph_total', 0):.4f} {x.get('actual_status')} {int(x.get('start_date') or 0)}")
rows.sort()
open(out, 'w').write("\n".join(rows) + ("\n" if rows else ""))
print("\n".join(rows) if rows else "no boxes")
PY
