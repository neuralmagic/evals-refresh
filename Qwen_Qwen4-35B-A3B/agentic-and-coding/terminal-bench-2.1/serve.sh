#!/usr/bin/env bash
# Serve Qwen/Qwen4-35B-A3B (the BF16 base checkpoint) with vLLM.
# Flags follow the official vLLM recipe for this model on H100, variant bf16, features text_only +
# tool_calling + reasoning + spec_decoding:
# https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B?hardware=h100&variant=bf16&features=text_only,tool_calling,reasoning,spec_decoding
# The recipe exports VLLM_USE_RUST_FRONTEND=1 and its docker image ships the vllm-rs binary; the pip
# wheel installs no Rust frontend, so this serve runs the Python frontend (the recipe's qwen4 parsers
# exist on both frontends). --language-model-only is the recipe's text_only feature: it skips the
# vision encoder and multimodal profiling of this multimodal checkpoint. MTP speculative decoding
# (3 draft tokens) is part of the recipe's default feature set. The QSA indexer cache is FP8 and the
# KV cache is the checkpoint's natively-QAT-trained NVFP4, per the recipe.
# One documented departure from the recipe: --max-model-len 262144 instead of the recipe's "auto"
# (the native window is 1,048,576). Hybrid sparse-indexer models' JIT warm-up allocates per window
# size and OOMs near the native window on 80 GB GPUs; 262144 matches this repo's other multi-turn
# agent dirs and keeps per-turn 65536 and Inspect's 90% compaction threshold sane.
# --default-chat-template-kwargs reasoning_effort xhigh: thinking on at the highest of the template's
# levels (xhigh / high / low / off; default high), set server-side; run_eval.sh mirrors it per request.
# TP=8 x DP=1 (the recipe's TP scales to the node): one replica over all 8 GPUs, so every turn of a
# sample hits the same prefix cache. The DP engine's 20B n-gram table (~41 GB BF16) stays in host RAM.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen4-35B-A3B}"
MODEL_PATH="${MODEL_PATH:-$MODEL}"   # HF id, or a local copy of the checkpoint
PORT="${PORT:-8000}"
TP="${TP:-8}"   # one replica over all 8 GPUs: multi-turn agent histories stay on one prefix cache
DP="${DP:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"

exec vllm serve "$MODEL_PATH" \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size "$TP" \
  --data-parallel-size "$DP" \
  --max-model-len "$MAX_MODEL_LEN" \
  --disable-flashinfer-autotune \
  --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --language-model-only \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --default-chat-template-kwargs '{"reasoning_effort": "xhigh"}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --served-model-name "$MODEL" \
  --host 0.0.0.0 --port "$PORT"
