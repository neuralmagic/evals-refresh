#!/usr/bin/env bash
# Serve inference-optimization/Zaya1.5-8B-Diffusion-Final-MXFP4xFP8 with vLLM.
# Checkpoint: local HF-cache snapshot /data/kylesayrs/hub/models--inference-optimization--Zaya1.5-8B-Diffusion-Final-MXFP4xFP8/snapshots/34c6fced1be666363965dfa048a9e13561e9016f (pins the revision; its
# generation_config.json / tokenizer_config.json were synced to the base checkpoint on
# 2026-12-08, see the README's protocol note).
# Stack: the Zyphra vLLM fork github.com/Zyphra/vllm-zaya-diffusion, branch prod at c1a8f6a69f
# (upstream vLLM main 34b780fe6, 2026-11-08, + Zaya model native under vllm/models/zaya). The
# fork carries this study's parsers: --reasoning-parser zaya (ZayaParser, a Qwen3-style
# think-block grammar) and --tool-call-parser zaya (the same parser's <zyphra_tool_call> XML
# tool delimiters). The model has no effort levels; the zaya tool parser and auto tool choice
# are on: a model's five task dirs share one identical server, and bfcl sends tools (the
# knowledge tasks send none).
# MXFP4xFP8 is the Hopper variant of the study: MXFP4 (group-32 imatrix_mse) weights with FP8
# dynamic group-128 activations, meant to run on Hopper machines. On SM90 that scheme executes
# as declared: Humming GEMM kernels take the checkpoint-declared FP8 activation schema, and
# Humming outranks Marlin on SM90 in kernel selection precisely so weight-only W4A16 does not
# silently replace the declared activations (the FlashInfer/DeepGEMM W4A8 kernels are
# SM100-only). serve.log must show "Using HummingMxFp4LinearKernel for MXFP4 GEMM" and
# "Using HUMMING Mxfp4 MoE backend" — a fallback warning means the activation scheme silently
# changed and the run does not measure the published checkpoint as declared.
# Plain vLLM defaults at TP=1 on one H100 80GB, plus this repo's thinking rule: the chat
# template's enable_thinking kwarg set true server-side.
# No speculative decoding: the quants ship no tidar draft heads, so all four variants of the
# study run the identical autoregressive path.
set -euo pipefail

MODEL="${MODEL:-inference-optimization/Zaya1.5-8B-Diffusion-Final-MXFP4xFP8}"
MODEL_PATH="${MODEL_PATH:-/data/kylesayrs/hub/models--inference-optimization--Zaya1.5-8B-Diffusion-Final-MXFP4xFP8/snapshots/34c6fced1be666363965dfa048a9e13561e9016f}"
PORT="${PORT:-8020}"
TP="${TP:-1}"
DP="${DP:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"

exec vllm serve "$MODEL_PATH" \
  --tensor-parallel-size "$TP" \
  --data-parallel-size "$DP" \
  --max-model-len "$MAX_MODEL_LEN" \
  --reasoning-parser zaya \
  --enable-auto-tool-choice --tool-call-parser zaya \
  --default-chat-template-kwargs '{"enable_thinking": true}' \
  --served-model-name "$MODEL" \
  --host 0.0.0.0 --port "$PORT"
