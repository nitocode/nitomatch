#!/usr/bin/env bash
# Starts the API (port 8000) and the web UI (port 5173). Ctrl+C stops both.
set -euo pipefail
cd "$(dirname "$0")"
(cd backend && exec .venv/bin/python -m uvicorn nitobad.api:app --port 8000) &
API=$!
trap 'kill $API 2>/dev/null || true' EXIT INT TERM
echo "NitoMatch: http://localhost:5173 (the server takes a few seconds to be ready: the page notices by itself)"
cd frontend && npm run dev
