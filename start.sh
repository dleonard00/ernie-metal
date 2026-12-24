#!/usr/bin/env bash
# Control script for ERNIE-5.5-Flash-Preview Bare-Metal Metal 4.1 + NAX + DSpark Engine (Move 37 R2).
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
if [[ -f "$DIR/.env" ]]; then set -a; source "$DIR/.env"; set +a; fi
cd "$DIR"
HOST="${ERNIE_HOST:-0.0.0.0}"
PORT="${ERNIE_PORT:-8122}"
LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/server-${PORT}.log"
PID_FILE="$LOG_DIR/server-${PORT}.pid"
URL="http://127.0.0.1:${PORT}"

url_ready() { curl -sf -m 3 "${URL}/health" >/dev/null 2>&1; }

cmd_start() {
  if url_ready; then echo "ernie-metal already running at ${URL}"; return 0; fi
  ERNIE_HOST="$HOST" ERNIE_PORT="$PORT" nohup caffeinate -dims "$DIR/ernie-metal" \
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
    if [[ -n "$pid" ]]; then
      pkill -TERM -P "$pid" 2>/dev/null || true
      kill "$pid" 2>/dev/null || true
    fi
    rm -f "$PID_FILE"
  fi
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    pkill -TERM -P "$lp" 2>/dev/null || true
    kill "$lp" 2>/dev/null || true
  done
  for _ in $(seq 1 20); do
    lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1 || return 0
    sleep 0.5
  done
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    pkill -KILL -P "$lp" 2>/dev/null || true
    kill -9 "$lp" 2>/dev/null || true
  done
}

case "${1:-}" in
  start) cmd_start ;;
  stop) cmd_stop ;;
  restart) cmd_stop; cmd_start ;;
  status) url_ready && echo "running at ${URL}" || { echo "stopped"; exit 1; } ;;
  *) echo "usage: $0 {start|stop|restart|status}" >&2; exit 2 ;;
esac
