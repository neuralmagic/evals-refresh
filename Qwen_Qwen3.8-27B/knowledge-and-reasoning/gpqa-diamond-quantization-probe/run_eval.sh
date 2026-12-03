#!/usr/bin/env bash
# One-pass, no-thinking GPQA-Diamond screen for a served Qwen3.8-27B checkpoint.
# Sampling follows generation_config.json: temperature=1.0, top_p=.95, top_k=20.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3.8-27B}"
PORT="${PORT:-8000}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_evals/gpqa_diamond \
  --model "vllm/${MODEL}" \
  --epochs 1 \
  --temperature 1.0 --top-p 0.95 --top-k 20 \
  --max-tokens "${MAX_TOKENS:-8192}" \
  --max-connections "${MAX_CONNECTIONS:-128}" \
  -T cot=false \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
