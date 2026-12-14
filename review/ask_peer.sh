#!/usr/bin/env bash
# Ask a peer model through T3 Code (default Gemini 4 Neon high; set PROVIDER, MODEL, OPTION for others) and save the reply.
# Usage: review/ask_gemini.sh <prompt-file> <reply-file> "<thread title>"
set -u
prompt="$1"; reply="$2"; title="$3"
project="${T3_PROJECT_ID:-$(cat "$(dirname "$0")/.t3_project" 2>/dev/null)}"   # T3 project id: env var, or one line in review/.t3_project (gitignored)
[ -n "$project" ] || { echo "set T3_PROJECT_ID or write it to review/.t3_project" >&2; exit 1; }
t3() { cmd //c "%USERPROFILE%\\.t3\\bin\\t3.cmd" "$@" 2>&1; }
thread=$(t3 thread start --title "$title" --provider "${PROVIDER:-antigravity}" --model "${MODEL:-gemini-4-neon}" \
         --option "${OPTION:-thought_level=high}" "$project" - < "$prompt" | grep -o 'mcp:[0-9a-f-]*' | head -1)
echo "thread $thread"
for _ in $(seq 1 "${POLLS:-120}"); do
  state=$(t3 thread show "$thread" | sed -n 2p)
  case "$state" in *running*|*starting*) sleep 30;; *) break;; esac
done
t3 thread show "$thread" | awk '/^\[assistant\]/{p=1} p' > "$reply"
echo "$reply: $(wc -c < "$reply") bytes, $state"
