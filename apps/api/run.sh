#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT_DIR"
PYTHONPATH="$ROOT_DIR/src:$ROOT_DIR/apps/api" \
  python -m uvicorn app.main:app --app-dir apps/api --host 0.0.0.0 --port "${PORT:-8000}" --reload

