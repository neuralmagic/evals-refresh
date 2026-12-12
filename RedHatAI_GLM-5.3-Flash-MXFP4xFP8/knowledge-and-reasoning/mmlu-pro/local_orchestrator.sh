#!/usr/bin/env bash
# Local glue, specific to one server: venvs, GPUs, serve in background, eval, tear down.
# Treat this as a template and adapt paths/GPUs to your own environment.
# All 8 H200s are held for these evals (chg reserve; check `chg status` before running).
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PORT="${PORT:-8000}"
export MODEL="${MODEL:-RedHatAI/GLM-5.3-Flash-MXFP4xFP8}"
# Local copy of the checkpoint, with tokenizer files and generation_config.json byte-identical to
# zai-org/GLM-5.3-Flash's (see README). Unset MODEL_PATH to serve the hub revision instead.
export MODEL_PATH="${MODEL_PATH:-/home/kylesayrs/models/GLM-5.3-Flash-MXFP4xFP8}"
# The vLLM venv is a build of the MoNE branch vllm-project/vllm#68147 (commit 644a5b1), which
# both models of this pair are served with. The first start of a new engine config (TP=8 here)
# can exceed vLLM's 600 s default start-up budget (torch.compile + CUDA-graph capture +
# flashinfer JIT); the recipe itself exports VLLM_ENGINE_READY_TIMEOUT_S=3600.
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
# Rootless Docker daemon (system daemon's image store sits on a nearly full disk); harmless for
# the text-only tasks, required for swe-bench-verified.
export DOCKER_HOST="${DOCKER_HOST:-unix:///run/user/$UID/docker.sock}"
mkdir -p logs

source /home/kylesayrs/venvs/vllm-mone/bin/activate
setsid ./serve.sh > logs/serve.log 2>&1 &
SERVE_PID=$!
# The readiness check also verifies the served model's identity, so a foreign server on this
# shared host's port 8000 cannot answer for ours.
until curl -sf "http://localhost:${PORT}/health" >/dev/null && curl -sf "http://localhost:${PORT}/v1/models" | grep -q "\"${MODEL}\""; do
  # give up if the server died during startup (e.g. a GPU was busy), instead of polling forever
  kill -0 $SERVE_PID 2>/dev/null || { echo "vLLM server exited before becoming healthy, see logs/serve.log" >&2; exit 1; }
  sleep 10
done

source /home/kylesayrs/venvs/inspect-glm/bin/activate
./run_eval.sh "$@"

# vLLM ignores SIGTERM and its workers survive the launcher: kill the whole process group and
# wait until the GPUs are actually free, so the chg reservation cannot be double-allocated.
kill -9 -- -$SERVE_PID 2>/dev/null || kill -9 $SERVE_PID 2>/dev/null
for i in $(seq 60); do
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${CUDA_VISIBLE_DEVICES}" | awk '{s+=$1} END {print s+0}')
  [ "$USED" -lt 100 ] && break
  sleep 5
done
[ "$USED" -lt 100 ] || echo "WARNING: GPUs ${CUDA_VISIBLE_DEVICES} still hold ${USED} MiB after teardown" >&2
