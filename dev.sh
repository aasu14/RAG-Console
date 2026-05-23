#!/usr/bin/env bash
# Dev mode: runs the FastAPI server and the Vite dev server side-by-side.
# Press Ctrl+C to stop both.

set -e

cleanup() {
  echo
  echo "Stopping..."
  kill 0
}
trap cleanup EXIT INT TERM

echo "Starting FastAPI on :8000..."
uvicorn server.main:app --reload --port 8000 --host 127.0.0.1 &

cd ui
if [ ! -d node_modules ]; then
  echo "Installing UI deps..."
  npm install
fi
echo "Starting Vite on :5173..."
npm run dev &

wait
