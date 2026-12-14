# Builds $F/nefo-code.tgz: sim/*.py, fleet/remote/*.sh, and the init checkpoint.
. "$(dirname "$0")/common.sh"
cd $P && mkdir -p /tmp/nefo-pkg/runs && rm -rf /tmp/nefo-pkg/* && mkdir -p /tmp/nefo-pkg/runs /tmp/nefo-pkg/sim /tmp/nefo-pkg/remote
cp sim/*.py /tmp/nefo-pkg/sim/ && cp fleet/remote/*.sh /tmp/nefo-pkg/remote/ && cp runs/v5-ms-10k-init.pt runs/v5-ms-20k-init.pt /tmp/nefo-pkg/runs/ && cp -r runs/ckpt /tmp/nefo-pkg/runs/
tar czf $F/nefo-code.tgz -C /tmp/nefo-pkg sim remote runs && ls -la $F/nefo-code.tgz | awk '{print $5, $9}'
