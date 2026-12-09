#!/usr/bin/env bash
# Launch the local RTX 6000 Ada batched MKDS server behind a Cloudflare Quick Tunnel.
# Secrets live in ~/.config/mkds-local/env (chmod 600, never committed to git).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${MKDS_LOCAL_ENV:-$HOME/.config/mkds-local/env}"
PYTHON="${MKDS_PYTHON:-$SCRIPT_DIR/../.venv/bin/python}"
CLOUDFLARED="${CLOUDFLARED:-$HOME/.local/bin/cloudflared}"
PORT="${LOCAL_GPU_PORT:-8765}"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "Missing $ENV_FILE (expected LOCAL_GPU_SECRET, KV_REST_API_URL, KV_REST_API_TOKEN)" >&2
  exit 1
fi

set -a
# shellcheck source=/dev/null
source "$ENV_FILE"
set +a

TUNNEL_LOG="$(mktemp /tmp/mkds-cloudflared.XXXXXX.log)"
TUNNEL_PID=""
SERVER_PID=""

cleanup() {
  echo "[run_local_gpu] Stopping..."
  [[ -n "$SERVER_PID" ]] && kill -TERM "$SERVER_PID" 2>/dev/null || true
  [[ -n "$TUNNEL_PID" ]] && kill -TERM "$TUNNEL_PID" 2>/dev/null || true
  [[ -n "$SERVER_PID" ]] && wait "$SERVER_PID" 2>/dev/null || true
  [[ -n "$TUNNEL_PID" ]] && wait "$TUNNEL_PID" 2>/dev/null || true
  rm -f "$TUNNEL_LOG"
}
trap cleanup EXIT INT TERM

echo "[run_local_gpu] Starting Cloudflare tunnel to http://127.0.0.1:${PORT} ..."
"$CLOUDFLARED" tunnel --no-autoupdate --url "http://127.0.0.1:${PORT}" >"$TUNNEL_LOG" 2>&1 &
TUNNEL_PID=$!

TUNNEL_HOST=""
for _ in $(seq 1 40); do
  if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
    echo "[run_local_gpu] cloudflared exited early:" >&2
    cat "$TUNNEL_LOG" >&2
    exit 1
  fi
  TUNNEL_HOST="$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$TUNNEL_LOG" | head -n 1 || true)"
  if [[ -n "$TUNNEL_HOST" ]]; then
    break
  fi
  sleep 0.5
done

if [[ -z "$TUNNEL_HOST" ]]; then
  echo "[run_local_gpu] Timed out waiting for trycloudflare.com URL:" >&2
  cat "$TUNNEL_LOG" >&2
  exit 1
fi

export LOCAL_PUBLIC_WS_URL="${TUNNEL_HOST/https:\/\//wss://}/ws"
export LOCAL_GPU_PORT="$PORT"
echo "[run_local_gpu] Tunnel active: $LOCAL_PUBLIC_WS_URL"

"$PYTHON" -u "$SCRIPT_DIR/local_server.py" &
SERVER_PID=$!
wait "$SERVER_PID"
