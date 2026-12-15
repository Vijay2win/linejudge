#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BRIDGE_DIR="$ROOT_DIR/bridge"
REMOTE_HOST="${SPARK_HOST:-vijay@spark}"
REMOTE_DIR="${SPARK_LINEJUDGE_BRIDGE_DIR:-/home/vijay/linejudge-bridge}"

if [[ ! -f "$BRIDGE_DIR/.env" ]]; then
  echo "Error: $BRIDGE_DIR/.env not found. Copy bridge/.env.example to bridge/.env first." >&2
  exit 1
fi
if [[ ! -f "$BRIDGE_DIR/secrets/service-account.json" ]]; then
  echo "Error: $BRIDGE_DIR/secrets/service-account.json not found." >&2
  exit 1
fi

ssh "$REMOTE_HOST" "mkdir -p '$REMOTE_DIR/secrets' && chmod 700 '$REMOTE_DIR/secrets'"
rsync -avz --delete \
  --filter='P secrets/apns_key.p8' \
  --exclude '__pycache__/' \
  --exclude 'tests/' \
  --exclude '.env.example' \
  "$BRIDGE_DIR/" "$REMOTE_HOST:$REMOTE_DIR/"

ssh "$REMOTE_HOST" "chmod 600 '$REMOTE_DIR/.env' '$REMOTE_DIR/secrets/service-account.json' && if [[ -f '$REMOTE_DIR/secrets/apns_key.p8' ]]; then chmod 600 '$REMOTE_DIR/secrets/apns_key.p8'; fi && cd '$REMOTE_DIR' && docker compose up -d --build && docker ps --filter name=linejudge-bridge"
