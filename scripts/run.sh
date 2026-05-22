#!/usr/bin/env bash
# Convenience launcher: starts the FastAPI backend on :8000
# and the Vite dev server on :5173, then opens the browser. Both processes
# stop together on Ctrl-C.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND="$ROOT/backend"
FRONTEND="$ROOT/frontend"
URL="http://localhost:5173"

if [ ! -d "$BACKEND/.venv" ]; then
  echo "Backend venv missing — run:"
  echo "  cd $BACKEND && python3.12 -m venv .venv && .venv/bin/pip install -e ."
  exit 1
fi

if [ ! -d "$FRONTEND/node_modules" ]; then
  echo "Frontend deps missing — run:"
  echo "  cd $FRONTEND && npm install"
  exit 1
fi

cleanup() {
  echo
  echo "Stopping…"
  kill 0
}
trap cleanup INT TERM

echo "Backend  → http://localhost:8000  (docs at /docs)"
echo "Frontend → $URL"
echo

(
  cd "$BACKEND"
  exec .venv/bin/python -m uvicorn cv_pseudonymiser.main:app --reload --port 8000
) &

(
  cd "$FRONTEND"
  exec npm run dev -- --host 127.0.0.1
) &

# Open the browser once Vite is likely ready (~1 s on a MacBook Air).
sleep 1.5
if command -v open >/dev/null 2>&1; then
  open "$URL"
elif command -v xdg-open >/dev/null 2>&1; then
  xdg-open "$URL"
fi

wait
