#!/usr/bin/env bash
# Terminal-Bench 2.1 via the Harbor hub on Qwen/Qwen3.6-35B-A3B against an already-running vLLM server.
#
# What this measures: the 89 tasks of Terminal-Bench 2.1 (Harbor hub package terminal-bench/terminal-bench-2-1,
# pinned to the digest below), solved agentically. Each task runs in its own prebuilt Docker container; the model
# gets bash/python tools through Inspect's ReAct agent and a hidden verifier decides pass/fail.
# The leaderboard uses the Terminus 2 agent; this scaffold is different, so the numbers are not directly comparable
# (see README). The card reports Terminal-Bench 2.0 (51.5, Terminus-2 harness, avg of 5 runs), also not comparable.
#
# Sampling params come from the checkpoint's generation_config.json (temp 1.0, top_p 0.95, top_k 20), the
# thinking-mode values of the model card. The card's min_p=0.0 and repetition_penalty=1.0 are vLLM's defaults and
# no generation_config.json overrides them; the card's presence_penalty=1.5 recommendation is not in
# generation_config.json, so vLLM's default 0.0 applies (this repo's sampling rule follows generation_config.json).
# Inspect's vllm provider does not forward --top-k; vLLM applies top_k=20 from the checkpoint's generation_config.json
# as the server default (logged at startup), so the effective value is the card's.
# Thinking is on: enable_thinking=true is sent per request via --generate-config assets/generate_config.json
# (extra_body.chat_template_kwargs), matching the server default in serve.sh. The model has no reasoning-effort
# levels, so no --reasoning-effort is passed.
# --max-tokens is per turn; 65536 leaves room for several turns inside the 262k context.
# --time-limit caps wall time per sample. Harbor's per-task agent timeouts range from 600 s to 12000 s (most 900 s);
# Inspect only supports one uniform limit, so 7200 s is used for every task, as in the other Terminal-Bench dirs.
# -T override_cpus=0 drops the per-container CPU cap (Harbor: 1 CPU for 83 of 89 tasks), as in the other
# Terminal-Bench dirs of this repo; 0 means no limit. Memory caps are kept (inspect_harbor floors them at 6 GB).
# --max-sandboxes equals --max-connections: Inspect holds one container per in-flight sample. 45, not 89 (all tasks
# at once): 89 concurrent decoding streams share one replica's throughput and push per-sample wall time toward the
# time limit (the Qwen3.8-27B dir saw 52% of samples hit 7200 s at 267 in flight); 45 matches the sibling
# Flash-Next protocol that ran with 0 time-limit hits. This replica's KV pool (~48M tokens at TP=8) is far larger
# than 45 agent histories need, so no prefix-cache thrash is expected.
# -M client_timeout raises Inspect's HTTP timeout (default 600s) for long reasoning turns.
# --fail-on-error 0.1 aborts only if >10% of samples hit infrastructure errors.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3.6-35B-A3B}"
PORT="${PORT:-8000}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_harbor/terminal_bench_2_1 \
  -T ref=sha256:7d7bdc1cbedad549fc1140404bd4dc45e5fd0ea7c4186773687d177ad3a0699a \
  -T override_cpus=0 \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 1.0 --top-p 0.95 --top-k 20 \
  --generate-config assets/generate_config.json \
  --max-tokens "${MAX_TOKENS:-65536}" \
  --max-connections "${MAX_CONNECTIONS:-45}" \
  --max-sandboxes "${MAX_SANDBOXES:-45}" \
  --time-limit "${TIME_LIMIT:-7200}" \
  --fail-on-error 0.1 \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
