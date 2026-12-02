#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

if command -v pnpm >/dev/null 2>&1; then
  pnpm install --frozen-lockfile
else
  corepack pnpm install --frozen-lockfile
fi
uv sync --locked --project backend

# Give each service and its reload workers their own process group.
set -m
backend_pid=''
frontend_pid=''
cleanup() {
  trap - EXIT INT TERM HUP
  for pid in "$frontend_pid" "$backend_pid"; do
    if [[ -n "$pid" ]]; then
      kill -TERM -- "-$pid" 2>/dev/null || true
    fi
  done
  wait || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

(cd backend && exec .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload --reload-dir app) &
backend_pid=$!
(cd frontend && exec node node_modules/vite/bin/vite.js) &
frontend_pid=$!

echo 'Studio  http://127.0.0.1:5173'
echo 'Health  http://127.0.0.1:8000/api/health'
echo 'Press Ctrl+C to stop both services.'
while kill -0 "$backend_pid" 2>/dev/null && kill -0 "$frontend_pid" 2>/dev/null; do
  sleep 0.25
done
echo 'A service stopped. See its output above.' >&2
exit 1
