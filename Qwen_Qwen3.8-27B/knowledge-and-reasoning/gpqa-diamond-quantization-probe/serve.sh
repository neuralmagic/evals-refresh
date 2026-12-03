#!/usr/bin/env bash
# GPQA screening server for quantization candidates.
# vLLM-specific flags follow https://recipes.vllm.ai/Qwen/Qwen3.8-27B
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3.8-27B}"
PORT="${PORT:-8000}"
TP="${TP:-2}"
DP="${DP:-4}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8_per_token_head}"
MODEL_REVISION="${MODEL_REVISION:-}"
if [[ "$MODEL" == "Qwen/Qwen3.8-27B" && -z "$MODEL_REVISION" ]]; then
  MODEL_REVISION="37561816e66b5b9153b1b64c10968c18c1e6f4a0"
fi
MODEL_ARGS=("$MODEL")
if [[ -n "$MODEL_REVISION" ]]; then
  MODEL_ARGS+=(--revision "$MODEL_REVISION")
fi

exec vllm serve "${MODEL_ARGS[@]}" \
  --tensor-parallel-size "$TP" \
  --data-parallel-size "$DP" \
  --max-model-len 262144 \
  --kv-cache-dtype "$KV_CACHE_DTYPE" \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --mm-encoder-tp-mode data \
  --served-model-name "$MODEL" \
  --host 0.0.0.0 --port "$PORT"
