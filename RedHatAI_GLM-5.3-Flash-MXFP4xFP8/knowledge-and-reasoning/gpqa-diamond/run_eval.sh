#!/usr/bin/env bash
# GPQA-Diamond on RedHatAI/GLM-5.3-Flash-MXFP4xFP8 against an already-running vLLM server.
# Sampling params come from the base model's (zai-org/GLM-5.3-Flash) generation_config.json
# (temperature 1.0, top_p 0.95); the served copy of the checkpoint carries that exact file
# (the MoNe sibling's original differs and was replaced, see README), so the values sent per
# request are also the server defaults. Neither config sets top_k, min_p, presence_penalty or
# repetition_penalty, so vLLM's defaults apply.
# GLM-5.3-Flash has thinking always on; --reasoning-effort is forwarded by Inspect as the OpenAI
# `reasoning_effort` field and the template resolves it to "max" (the highest of low/high/max, and
# the card's default for benchmark and leaderboard reproduction).
# max_tokens 65536 matches this repo's GLM-5.3-Flash-NVFP4 dirs' single-turn budget; the
# RedHatAI card allows up to 163,840 output tokens on single-turn benchmarks, so a few
# max-effort traces truncate at 65,536 (counted in the README). The served window is 262144.
# -M client_timeout raises Inspect's HTTP timeout (default 600s): long reasoning traces take
# longer than 10 min to generate and would otherwise be cut off and retried from scratch forever.
set -euo pipefail

MODEL="${MODEL:-RedHatAI/GLM-5.3-Flash-MXFP4xFP8}"
PORT="${PORT:-8000}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

# -M lazy_init=false works around inspect-ai 0.3.295's vllm provider: its lazy init defers the API
# constructor, so the retry machinery touches _client_requests before it exists (see Patches).
inspect eval inspect_evals/gpqa_diamond \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 1.0 --top-p 0.95 \
  --reasoning-effort max \
  --max-tokens "${MAX_TOKENS:-65536}" \
  --max-connections "${MAX_CONNECTIONS:-128}" \
  -M client_timeout=7200 \
  -M lazy_init=false \
  --log-dir "$LOG_DIR" \
  "$@"
