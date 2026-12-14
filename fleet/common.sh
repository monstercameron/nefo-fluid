# Shared settings for the nefo-fluid Vast.ai fleet (run from WSL). No secrets here: the Vast API key lives in the
# vastai CLI config and the SSH key stays on this machine. Machine-specific paths go in fleet/local.sh (untracked):
#   V=/path/to/vastai   SSH_KEY=/path/to/private_key
P=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
V=${VASTAI:-vastai}
SSH_KEY=${NEFO_SSH_KEY:-$HOME/.ssh/id_ed25519}
[ -f "$P/fleet/local.sh" ] && . "$P/fleet/local.sh"
F=$P/fleet
PREFIX=nefo-fleet-
CAP=${CAP:-48}            # destroy everything when estimated spend reaches this (owner's hard stop is $50)
SSH_OPTS="-i $SSH_KEY -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=15 -o ServerAliveInterval=30 -o LogLevel=ERROR"
box_ssh() { local ip=$1 port=$2; shift 2; ssh $SSH_OPTS -p "$port" "root@$ip" "$@"; }
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $F/fleet.log; }
