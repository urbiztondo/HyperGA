#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# start.sh  –  Launch hybridGA_app
#
# Usage:
#   ./start.sh            # default: port 8000, auto-reload ON
#   ./start.sh 8080       # custom port
#   ./start.sh 8000 prod  # production mode (no reload)
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEBAPP_DIR="$APP_DIR/webapp"
PORT="${1:-8000}"
MODE="${2:-dev}"

cd "$WEBAPP_DIR"

if [[ "$MODE" == "prod" ]]; then
    echo "[start.sh] Starting in PRODUCTION mode on port $PORT (no reload)"
    uvicorn app_web:app --host 0.0.0.0 --port "$PORT"
else
    echo "[start.sh] Starting in DEVELOPMENT mode on port $PORT (auto-reload ON)"
    uvicorn app_web:app --host 0.0.0.0 --port "$PORT" --reload
fi
