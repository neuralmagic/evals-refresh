#!/usr/bin/env bash
# Host-specific glue: set environment paths and GPU allocation here.
set -euo pipefail

VLLM_VENV="${VLLM_VENV:-$HOME/.venvs/vllm}"
INSPECT_VENV="${INSPECT_VENV:-$HOME/.venvs/inspect}"
PORT="${PORT:-8000}"
MODEL="${MODEL:-Qwen/Qwen3.8-27B}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8_per_token_head}"
LOG_TAG="${LOG_TAG:-$(basename "$MODEL")-${KV_CACHE_DTYPE}}"
LOG_DIR="${LOG_DIR:-./logs/$LOG_TAG}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
mkdir -p "$LOG_DIR"

source "$VLLM_VENV/bin/activate"
./serve.sh > "$LOG_DIR/serve.log" 2>&1 &
SERVE_PID=$!
cleanup() {
  kill "$SERVE_PID" 2>/dev/null || true
  wait "$SERVE_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

until curl -sf "http://localhost:${PORT}/health" >/dev/null; do
  if ! kill -0 "$SERVE_PID" 2>/dev/null; then
    cat "$LOG_DIR/serve.log"
    exit 1
  fi
  sleep 10
done

source "$INSPECT_VENV/bin/activate"
MODEL="$MODEL" KV_CACHE_DTYPE="$KV_CACHE_DTYPE" LOG_DIR="$LOG_DIR" ./run_eval.sh "$@" 2>&1 | tee "$LOG_DIR/full.log"
