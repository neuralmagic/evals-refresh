#!/usr/bin/env bash
# Serve Qwen/Qwen3.6-35B-A3B with vLLM.
# Flags follow the official vLLM recipe for this model on H100, features text_only + tool_calling
# + reasoning: https://recipes.vllm.ai/Qwen/Qwen3.6-35B-A3B?hardware=h100&features=text_only,tool_calling,reasoning
# The recipe exports VLLM_USE_RUST_FRONTEND=1 and its docker image ships the vllm-rs binary; the pip
# wheel installs no Rust frontend, so this serve runs the Python frontend (the recipe's parsers exist
# on both frontends). --language-model-only is the recipe's text_only feature: it skips the vision
# encoder and multimodal profiling of this multimodal checkpoint. --default-chat-template-kwargs sets
# thinking on explicitly server-side: it is the template's default, this repo sets thinking on both
# sides, and the model has no effort levels (only enable_thinking).
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3.6-35B-A3B}"
MODEL_PATH="${MODEL_PATH:-$MODEL}"   # HF id, or a local copy of the checkpoint
PORT="${PORT:-8000}"
TP="${TP:-2}"   # ~72 GB of bf16 weights; TP=2 puts a replica on each GPU pair
DP="${DP:-4}"   # 4 replicas behind one endpoint -> all 8 GPUs (single-turn task, no cache affinity)

exec vllm serve "$MODEL_PATH" \
  --trust-remote-code \
  --tensor-parallel-size "$TP" \
  --data-parallel-size "$DP" \
  --language-model-only \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": true}' \
  --served-model-name "$MODEL" \
  --host 0.0.0.0 --port "$PORT"
