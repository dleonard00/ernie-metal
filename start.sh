#!/usr/bin/env bash
# Control script for ERNIE-5.5-Flash-Preview Bare-Metal Metal 4.1 + NAX + DSpark Engine (Move 37 R2).
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

HOST="${HOST:-${ERNIE_HOST:-0.0.0.0}}"
PORT="${PORT:-${ERNIE_PORT:-8122}}"
MAX_CTX="${MAX_CTX:-${ERNIE_MAX_CTX:-20480}}"
MODEL_DIR="${MODEL_DIR:-${ERNIE_MODEL_DIR:-$HOME/models/baidu/ERNIE-5.5-Flash-Preview}}"
MODEL_NAME="${MODEL_NAME:-${ERNIE_MODEL_NAME:-ERNIE-5.5-Flash-Preview}}"
API_KEY="${API_KEY:-${ERNIE_API_KEY:-}}"
NO_DSPARK="${ERNIE_NO_DSPARK:-0}"

usage() {
  cat <<EOF
Usage: $0 {start|stop|restart|status} [options]

Commands:
  start       Start the ernie-metal HTTP server in the background
  stop        Stop the running server
  restart     Stop and start the server
  status      Show server status

Options:
  --model PATH        Path to ERNIE-5.5-Flash-Preview directory (default: \$MODEL_DIR or \$HOME/models/baidu/ERNIE-5.5-Flash-Preview)
  --model-name NAME   Model ID advertised by /v1/models (default: $MODEL_NAME)
  --host ADDR         Bind address (default: $HOST)
  --port PORT         HTTP listen port (default: $PORT)
  --max-ctx N         Maximum KV context length (default: $MAX_CTX)
  --api-key KEY       Optional Bearer / x-api-key authentication token
  --no-dspark         Disable DSpark speculative decoding (pure AR)
  -h, --help          Show this help message

Environment variables:
  MODEL_DIR / ERNIE_MODEL_DIR   Model directory path
  HOST / ERNIE_HOST             Bind address (default: 0.0.0.0)
  PORT / ERNIE_PORT             HTTP listen port (default: 8122)
  MAX_CTX / ERNIE_MAX_CTX       Max context length (default: 20480)
  API_KEY / ERNIE_API_KEY       Optional API key (also read from .env if present)
  ERNIE_NO_DSPARK               Set 1 to disable DSpark speculative decoding
EOF
}

cmd="${1:-start}"
if [[ "$cmd" == "-h" || "$cmd" == "--help" || "$cmd" == "help" ]]; then
  usage
  exit 0
fi
if [[ $# -gt 0 ]]; then
  shift
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model|--model-dir) MODEL_DIR="$2"; shift 2 ;;
    --model-name) MODEL_NAME="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --max-ctx) MAX_CTX="$2"; shift 2 ;;
    --api-key) API_KEY="$2"; shift 2 ;;
    --no-dspark) NO_DSPARK=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/server-${PORT}.log"
PID_FILE="$LOG_DIR/server-${PORT}.pid"
URL="http://127.0.0.1:${PORT}"

url_ready() { curl -sf -m 3 "${URL}/health" >/dev/null 2>&1; }

cmd_start() {
  if url_ready; then echo "ernie-metal already running at ${URL}"; return 0; fi
  if [[ ! -d "$MODEL_DIR" ]]; then
    echo "ERROR: Model directory not found: $MODEL_DIR" >&2
    echo "Set MODEL_DIR or pass --model /path/to/ERNIE-5.5-Flash-Preview" >&2
    return 1
  fi
  if [[ ! -x "$DIR/.venv/bin/python" ]]; then
    echo "Creating .venv with uv..."
    (cd "$DIR" && uv sync)
  fi
  if [[ ! -f "$DIR/build/libernie_metal.dylib" || ! -f "$DIR/build/ernie.metallib" ]]; then
    (cd "$DIR" && make -j8)
  fi
  extra_args=(--model-name "$MODEL_NAME")
  [[ "$NO_DSPARK" == "1" ]] && extra_args+=(--no-dspark)
  MODEL_DIR="$MODEL_DIR" ERNIE_HOST="$HOST" ERNIE_PORT="$PORT" ERNIE_MAX_CTX="$MAX_CTX" API_KEY="$API_KEY" \
    nohup "$DIR/ernie-metal" "${extra_args[@]}" \
    </dev/null >>"$LOG_FILE" 2>&1 &
  echo $! >"$PID_FILE"
  for _ in $(seq 1 120); do
    if url_ready; then echo "ernie-metal ready at ${URL}"; return 0; fi
    sleep 0.5
  done
  echo "ERROR: ernie-metal did not become ready on ${URL}" >&2
  tail -n 40 "$LOG_FILE" >&2 || true
  return 1
}

cmd_stop() {
  if [[ -f "$PID_FILE" ]]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
    rm -f "$PID_FILE"
  fi
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill "$lp" 2>/dev/null || true
  done
  for _ in $(seq 1 20); do
    lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1 || return 0
    sleep 0.5
  done
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill -9 "$lp" 2>/dev/null || true
  done
}

case "$cmd" in
  start) cmd_start ;;
  stop) cmd_stop ;;
  restart) cmd_stop; sleep 2; cmd_start ;;
  status) url_ready && echo "running at ${URL}" || { echo "stopped"; exit 1; } ;;
  *) usage >&2; exit 2 ;;
esac
