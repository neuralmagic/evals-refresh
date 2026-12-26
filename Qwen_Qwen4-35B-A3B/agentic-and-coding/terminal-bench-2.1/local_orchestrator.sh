#!/usr/bin/env bash
# Local glue, specific to one server: venvs, GPUs, serve in background, eval, tear down.
# Treat this as a template and adapt paths/GPUs to your own environment.
# Host: 8x NVIDIA H100 80GB shared with other tenants. All 8 GPUs: 1-7 are chg-reserved for this
# study; GPU 0 carries another user's long manual "dev" reservation whose note invites sharing and
# which sat idle at run time - check `chg status` / `nvidia-smi` before running.
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PORT="${PORT:-8000}"
export MODEL="${MODEL:-Qwen/Qwen4-35B-A3B}"
# Serve from the pinned HF-cache snapshot (revision = Hub main when this dir was created), so a
# Hub-side update cannot change what a run measures.
export MODEL_PATH="${MODEL_PATH:-/mnt/data/kylesayrs/hub/models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8}"
# Where the eval client resolves cached HF datasets (this host's default cache).
export HF_HUB_CACHE="${HF_HUB_CACHE:-/mnt/data/kylesayrs/hub}"
# First start of a new engine config can exceed vLLM's 600 s default start-up budget: torch.compile
# + CUDA-graph capture + FlashInfer JIT, and the engine loads the 20B n-gram table (~41 GB BF16)
# into pinned host RAM from disk.
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
# Rootless Docker daemon (data-root on the big local disk; containerd image store, 512 network
# pools, runc with NoNewKeyring - see local_env_notes.md) started for this study; its socket:
export DOCKER_HOST="${DOCKER_HOST:-unix:///run/user/$(id -u)/docker.sock}"
mkdir -p logs

# vLLM server venv: vllm 0.36.0 (the recipe's minimum; first release serving qwen4_moe).
source /data/kylesayrs/venvs/vllm-0.36/bin/activate
setsid ./serve.sh > logs/serve.log 2>&1 &
SERVE_PID=$!
# The readiness check also verifies the served model's identity, so a foreign server on this
# shared host's port 8000 cannot answer for ours.
until curl -sf "http://localhost:${PORT}/health" >/dev/null && curl -sf "http://localhost:${PORT}/v1/models" | grep -q "\"${MODEL}\""; do
  # give up if the server died during startup (e.g. a GPU was busy), instead of polling forever
  kill -0 $SERVE_PID 2>/dev/null || { echo "vLLM server exited before becoming healthy, see logs/serve.log" >&2; exit 1; }
  sleep 10
done

# Inspect client venv for inspect_harbor tasks: inspect-ai 0.3.273, inspect-harbor 1.0.0,
# openai 3.14.0, agent-client-protocol 0.12.1 (matches the Qwen3.8-Flash-Next terminal-bench dir).
source /data/kylesayrs/venvs/inspect-harbor/bin/activate
./run_eval.sh "$@"

# vLLM ignores SIGTERM and its workers survive the launcher: kill the whole process group and
# wait until the GPUs are actually free, so the reservation cannot be double-allocated.
kill -9 -- -$SERVE_PID 2>/dev/null || kill -9 $SERVE_PID 2>/dev/null
for i in $(seq 60); do
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${CUDA_VISIBLE_DEVICES}" | tr -d ' ' | awk '{s+=$1} END {print s+0}')
  [ "$USED" -lt 100 ] && break
  sleep 5
done
[ "$USED" -lt 100 ] || echo "WARNING: GPUs ${CUDA_VISIBLE_DEVICES} still hold ${USED} MiB after teardown" >&2
