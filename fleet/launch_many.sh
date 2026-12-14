for b in "$@"; do bash "$(dirname "$0")/launch.sh" $b & done; wait
