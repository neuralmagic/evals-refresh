#!/usr/bin/env bash
# ifeval on Qwen/Qwen3.6-35B-A3B against an already-running vLLM server (PORT).
# What this measures: IFEval (google/IFEVal, 541 prompts, revision pinned by inspect_evals 0.20.0),
# plain generate() solver, deterministic instruction-checking scorer (no judge model;
# instruction_following_eval, the josejg fork of Google's checker). 1 epoch (pass@1). The headline
# metric is prompt_level_strict.
# Sampling params come from the checkpoint's generation_config.json (temp 1.0, top_p 0.95, top_k 20).
# Inspect's vllm provider does not forward --top-k; vLLM applies top_k=20 from the checkpoint's
# generation_config.json as the server default (logged at startup), so the effective value is the
# card's. The card recommends presence_penalty=1.5 for thinking mode, but generation_config.json sets
# none, so vLLM's default 0.0 applies (this repo's sampling rule follows generation_config.json).
# Thinking is on: enable_thinking=true is sent per request via --generate-config
# assets/generate_config.json (extra_body.chat_template_kwargs), matching the server default in
# serve.sh. The model has no reasoning-effort levels, so no --reasoning-effort is passed.
# max_tokens 65536 keeps the cap far above the p99 of reasoning lengths so the token-length
# statistics are not censored. -M client_timeout raises Inspect's HTTP timeout (default 600s): long
# reasoning traces take longer than 10 min to generate and would otherwise be cut off and retried
# from scratch.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3.6-35B-A3B}"
PORT="${PORT:-8000}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_evals/ifeval \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 1.0 --top-p 0.95 --top-k 20 \
  --generate-config assets/generate_config.json \
  --max-tokens "${MAX_TOKENS:-65536}" \
  --max-connections "${MAX_CONNECTIONS:-128}" \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
