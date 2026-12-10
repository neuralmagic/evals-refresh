#!/usr/bin/env bash
# Local glue, specific to one server: venvs, GPUs, serve in background, eval, tear down.
# Treat this as a template and adapt paths/GPUs to your own environment.
# Host: 8x NVIDIA H100 80GB shared with other tenants - check `nvidia-smi` before
# running; GPU 0 is the default (pass CUDA_VISIBLE_DEVICES to override). A model's
# task dirs share one server: while it is up, the other tasks' run_eval.sh can be
# pointed at the same PORT.
# Server venv (/data/kylesayrs/venvs/vllm-zaya-prod): Zyphra vLLM fork
# github.com/Zyphra/vllm-zaya-diffusion branch prod at c1a8f6a69f, editable
# precompiled install (VLLM_USE_PRECOMPILED, nightly wheel of its upstream base
# 34b780fe6, cu130 variant) plus two working-tree fixes the quantized checkpoint
# needs in the fork's Zaya loader (expanded per-expert weight names, quantized CCA
# projection in prepare_weights) - documented in the README and the
# server_requirements.txt header.
# bfcl client venv (/data/kylesayrs/venvs/inspect-zaya-bfcl): inspect-ai
# 0.3.263, inspect-evals at the neuralmagic fork branch
# fix/bfcl-multi-turn-scorer-short-trajectories (f712a94, see README Patches),
# openai 3.14.0, agent-client-protocol 0.12.1 (newer breaks inspect-ai 0.3.263's
# ACP import).

set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PORT="${PORT:-8020}"
export MODEL="${MODEL:-inference-optimization/Zaya1.5-8B-Diffusion-Final-MXFP4xFP8}"
export MODEL_PATH="${MODEL_PATH:-/data/kylesayrs/hub/models--inference-optimization--Zaya1.5-8B-Diffusion-Final-MXFP4xFP8/snapshots/34c6fced1be666363965dfa048a9e13561e9016f}"
# Where the eval client resolves cached HF datasets (this host's default cache).
export HF_HUB_CACHE="${HF_HUB_CACHE:-/data/kylesayrs/hub}"
# First start of a new engine config can exceed vLLM's 600 s default start-up budget.
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}"
mkdir -p logs

source /data/kylesayrs/venvs/vllm-zaya-prod/bin/activate
setsid ./serve.sh > logs/serve.log 2>&1 &
SERVE_PID=$!
# The readiness check also verifies the served model's identity, so a foreign server on this
# shared host's port cannot answer for ours.
until curl -sf "http://localhost:${PORT}/health" >/dev/null && curl -sf "http://localhost:${PORT}/v1/models" | grep -q "${MODEL}"; do
  kill -0 $SERVE_PID 2>/dev/null || { echo "vLLM server exited before becoming healthy, see logs/serve.log" >&2; exit 1; }
  sleep 10
done

source /data/kylesayrs/venvs/inspect-zaya-bfcl/bin/activate
./run_eval.sh "$@"

# vLLM ignores SIGTERM and its workers survive the launcher: kill the whole process group and
# wait until the GPU is actually free, so the GPU cannot be double-allocated.
kill -9 -- -$SERVE_PID 2>/dev/null || kill -9 $SERVE_PID 2>/dev/null
for i in $(seq 60); do
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i ${CUDA_VISIBLE_DEVICES} | tr -d ' ')
  [ "$USED" -lt 100 ] && break
  sleep 5
done
[ "$USED" -lt 100 ] || echo "WARNING: GPU ${CUDA_VISIBLE_DEVICES} still holds ${USED} MiB after teardown" >&2
