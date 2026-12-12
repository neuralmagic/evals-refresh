#!/usr/bin/env bash
# MMLU-Pro on RedHatAI/GLM-5.3-Flash-MXFP4xFP8-MoNe-25-Overthink-0.5 against an already-running vLLM server, 0-shot CoT
# (the package default of inspect_evals/mmlu_pro: fewshot=0, choice() scorer).
# Sampling params come from the checkpoint's own generation_config.json (temperature 1.0, top_p 0.95,
# matching the base model zai-org/GLM-5.3-Flash since the 2026-12-10 fix; see README); the values sent
# per request are also the server defaults. Neither config sets top_k, min_p, presence_penalty or
# repetition_penalty, so vLLM's defaults apply.
# GLM-5.3-Flash has thinking always on; --reasoning-effort is forwarded by Inspect as the OpenAI
# `reasoning_effort` field and the template resolves it to "max" (the highest of low/high/max, and
# the card's default for benchmark and leaderboard reproduction).
# max_tokens 32768 follows this repo's mmlu-pro convention; GLM-5.3-Flash at effort max reasons
# long, so truncations are counted in the README. The served window is 262144.
# Concurrency 192 (per server; 128 on gpqa-diamond, 32 on swe-bench): at 192 in flight the TP=4
# replica's 6.9M-token KV pool runs ~40% full at typical MMLU-Pro lengths; raising it from 128
# lifts throughput because the MoE expert GEMMs amortize weight reads at these batch sizes.
# -M client_timeout raises Inspect's HTTP timeout (default 600s): long reasoning traces take
# longer than 10 min to generate and would otherwise be cut off and retried from scratch forever.
set -euo pipefail

MODEL="${MODEL:-RedHatAI/GLM-5.3-Flash-MXFP4xFP8-MoNe-25-Overthink-0.5}"
PORT="${PORT:-8000}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

# -M lazy_init=false works around inspect-ai 0.3.295's vllm provider: its lazy init defers the API
# constructor, so the retry machinery touches _client_requests before it exists (see Patches).
inspect eval inspect_evals/mmlu_pro \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 1.0 --top-p 0.95 \
  --reasoning-effort max \
  --max-tokens "${MAX_TOKENS:-32768}" \
  --max-connections "${MAX_CONNECTIONS:-192}" \
  -M client_timeout=7200 \
  -M lazy_init=false \
  --log-dir "$LOG_DIR" \
  "$@"
