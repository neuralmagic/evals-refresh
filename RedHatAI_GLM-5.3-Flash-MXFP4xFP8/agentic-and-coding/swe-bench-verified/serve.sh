#!/usr/bin/env bash
# Serve RedHatAI/GLM-5.3-Flash-MXFP4xFP8 with vLLM.
# Flags follow the model card's vLLM serving command for 8x H200, which mirrors the base-model
# recipe's single-node Hopper section (the recipes site has no MXFP4xFP8 entry):
# https://recipes.vllm.ai/zai-org/GLM-5.3-Flash
# The checkpoint is mixed MXFP4 (routed experts, W4A8 with per-group dynamic FP8 activations) /
# FP8 (attention projections, dense MLPs, shared experts, MTP layer), compressed-tensors format
# (LLM Compressor), base zai-org/GLM-5.3-Flash. It needs vLLM 0.32+ on Hopper, and on Hopper
# the KV cache must be BF16 (FP8 KV is Blackwell-only for this model). MTP speculative decoding
# with num_speculative_tokens=5 is the card's documented configuration for this setup.
# The tokenizer files and generation_config.json in the served copy are byte-identical to
# zai-org/GLM-5.3-Flash's (verified; see README), so the server's default sampling params
# (temperature 1.0, top_p 0.95) match the base model.
# --max-model-len is capped at 262144: the checkpoint's native 1M window would OOM the
# sparse-indexer JIT warm-up on Hopper (see AGENTS.md section 9). Same cap as this repo's other
# GLM-5.3 dirs.
# The recipe's default frontend is Rust (VLLM_USE_RUST_FRONTEND=1, --tokenizer-mode glm5_next);
# the python frontend is used instead, as in this repo's other GLM-5.3 dirs: current vLLM returns
# reasoning in the OpenAI `reasoning` field, which inspect-ai >= 0.3.273 parses into a separate
# reasoning content part.
# --language-model-only skips the vision tower; every task in this dir is text-only.
set -euo pipefail

MODEL="${MODEL:-RedHatAI/GLM-5.3-Flash-MXFP4xFP8}"
MODEL_PATH="${MODEL_PATH:-$MODEL}"   # HF id, or a local copy of the checkpoint
PORT="${PORT:-8000}"
TP="${TP:-8}"   # one replica across all 8 GPUs: a single coherent prefix cache for multi-turn
DP="${DP:-1}"   # agent histories (vLLM's prefix cache is per replica)

exec vllm serve "$MODEL_PATH" \
  --tensor-parallel-size "$TP" \
  --data-parallel-size "$DP" \
  --max-model-len 262144 \
  --kv-cache-dtype bfloat16 \
  --no-enable-flashinfer-autotune \
  --speculative-config '{"method":"mtp","num_speculative_tokens":5}' \
  --reasoning-parser glm47 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --default-chat-template-kwargs '{"reasoning_effort": "max"}' \
  --language-model-only \
  --served-model-name "$MODEL" \
  --host 0.0.0.0 --port "$PORT"
