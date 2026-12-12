#!/usr/bin/env bash
# Serve RedHatAI/GLM-5.3-Flash-MXFP4xFP8-MoNe-25-Overthink-0.5 with vLLM.
# Same serving configuration as this repo's GLM-5.3-Flash-MXFP4xFP8-MoNe-25 dirs: the MXFP4xFP8
# model card's 8x H200 command (which mirrors the base-model recipe's single-node Hopper section,
# https://recipes.vllm.ai/zai-org/GLM-5.3-Flash — the recipes site has no MXFP4xFP8 entry).
# This checkpoint is MoNe-25 plus the overthinking penalty of arXiv:2606.00206 at lam=0.5: the
# lm_head rows of the paper's 50 hesitation-marker tokens (" wait", " but",
# " Alternatively", ...) are scaled by exp(-0.5), suppressing tokens that re-open reasoning
# branches. Everything else (MoE novices, MXFP4/FP8 quantization, MTP layer) is unchanged from
# the MoNe-25 checkpoint; serving needs no extra machinery. MoNE support (expert substitution)
# is merged into vLLM main as of 2026-12-10 (vllm-project/vllm#68147, merge 9fa34769), which
# also covers the compressed-tensors MXFP4-W4A8 path Hopper selects; the server venv builds
# current main, with no local patches.
# MoNE checkpoints do not support data, expert, prefill-context or sequence parallelism, so
# tensor parallelism is the only way to scale; TP=8 x DP=1 uses all 8 GPUs when available and
# also keeps one coherent prefix cache for multi-turn agent histories. This run used TP=4 x DP=1
# on the 4 free GPUs of a shared host (set in local_orchestrator.sh). On Hopper the KV cache
# must be BF16; MTP speculative decoding with num_speculative_tokens=5 follows the MXFP4xFP8 card.
# The served copy is a faithful copy of the current Hub revision: its generation_config.json
# (temperature 1.0, top_p 0.95, the fix pushed 2026-12-10) and tokenizer files match the base
# model's sampling defaults.
# --max-model-len is capped at 262144: the checkpoint's native 1M window would OOM the
# sparse-indexer JIT warm-up on Hopper (see AGENTS.md section 9). Same cap as this repo's other
# GLM-5.3 dirs.
# The recipe's default frontend is Rust; the python frontend is used instead, as in this repo's
# other GLM-5.3 dirs: current vLLM returns reasoning in the OpenAI `reasoning` field, which
# inspect-ai >= 0.3.273 parses into a separate reasoning content part.
# --language-model-only skips the vision tower; every task in this dir is text-only.
set -euo pipefail

MODEL="${MODEL:-RedHatAI/GLM-5.3-Flash-MXFP4xFP8-MoNe-25-Overthink-0.5}"
MODEL_PATH="${MODEL_PATH:-$MODEL}"   # HF id, or a local copy of the checkpoint
PORT="${PORT:-8000}"
TP="${TP:-8}"   # one replica across all 8 GPUs: MoNE does not support DP, and multi-turn agent
DP="${DP:-1}"   # histories need every turn on one prefix cache (per-replica in vLLM)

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
