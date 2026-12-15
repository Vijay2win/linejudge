#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKER_DIR="$ROOT_DIR/worker"
REMOTE_HOST="${SPARK_HOST:-vijay@spark}"
REMOTE_DIR="${SPARK_LINEJUDGE_WORKER_DIR:-/home/vijay/linejudge-worker}"

if [[ ! -f "$WORKER_DIR/.env" ]]; then
  echo "Error: $WORKER_DIR/.env not found. Copy worker/.env.example to worker/.env first." >&2
  exit 1
fi

ssh "$REMOTE_HOST" "mkdir -p '$REMOTE_DIR/data'"
rsync -avz --delete \
  --filter='P data/' \
  --exclude '__pycache__/' \
  --exclude 'tests/' \
  --exclude '.env.example' \
  "$WORKER_DIR/" "$REMOTE_HOST:$REMOTE_DIR/"

ssh "$REMOTE_HOST" "chmod 600 '$REMOTE_DIR/.env' && cd '$REMOTE_DIR' && docker compose up -d --build && docker ps --filter name=linejudge-worker"
