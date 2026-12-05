#!/bin/zsh
set -eu
editor_dir="${0:A:h}"
paper="${1:-$editor_dir/../paper}"
paper="${paper:A}"
server="$editor_dir/server.py"
base="http://127.0.0.1:8765"
if curl -fsS "$base/api/paper" 2>/dev/null | /usr/bin/grep -Fq "$paper"; then
    open "$base/" || echo "Open $base/ in your browser."
    exit 0
fi
(
    for attempt in {1..60}; do
        if curl -fsS "$base/api/paper" 2>/dev/null | /usr/bin/grep -Fq "$paper"; then
            open "$base/" 2>/dev/null || true
            break
        fi
        sleep 0.25
    done
) &
echo "Your paper editor is at $base/. Keep this window open while editing."
exec /usr/bin/python3 "$server" --paper "$paper" --port 8765
