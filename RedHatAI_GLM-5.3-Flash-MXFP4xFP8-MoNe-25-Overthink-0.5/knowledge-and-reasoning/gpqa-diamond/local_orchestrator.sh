#!/usr/bin/env bash
# Local glue, specific to one server: venvs, GPUs, serve in background, eval, tear down.
# Treat this as a template and adapt paths/GPUs to your own environment.
# These runs share the host with the Zaya1.5 evals (GPUs 0,4,5,6); GPUs 1,2,3,7 are chg-reserved
# for these evals, so the model is served TP=4 on those four GPUs (check `chg status` before running).
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,2,3,7}"
export PORT="${PORT:-8000}"
export MODEL="${MODEL:-RedHatAI/GLM-5.3-Flash-MXFP4xFP8-MoNe-25-Overthink-0.5}"
# Local copy of the checkpoint, a faithful copy of the current Hub revision (weights shared via
# hardlinks with the MoNe-25 copy where byte-identical). Unset MODEL_PATH to serve the Hub id instead.
export MODEL_PATH="${MODEL_PATH:-/home/kylesayrs/models/GLM-5.3-Flash-MXFP4xFP8-MoNe-25-Overthink-0.5}"
# The vLLM venv builds current vLLM main (2026-12-10), which includes MoNE support
# (vllm-project/vllm#68147, merged as 9fa34769) including the Hopper compressed-tensors W4A8 path.
# TP=4 (not the 8-GPU default in serve.sh) because only 4 GPUs are reserved on this shared host.
export TP="${TP:-4}"
# The first start of a new engine config (TP=4 here) can exceed vLLM's 600 s default start-up
# budget (torch.compile + CUDA-graph capture + flashinfer JIT); the recipe itself exports
# VLLM_ENGINE_READY_TIMEOUT_S=3600.
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
# Rootless Docker daemon (system daemon's image store sits on a nearly full disk); harmless for
# the text-only tasks, required for swe-bench-verified.
export DOCKER_HOST="${DOCKER_HOST:-unix:///run/user/$UID/docker.sock}"
mkdir -p logs

source /home/kylesayrs/venvs/vllm-main/bin/activate
setsid ./serve.sh > logs/serve.log 2>&1 &
SERVE_PID=$!
# The readiness check also verifies the served model's identity, so a foreign server on this
# shared host cannot answer for ours: /v1/models must name our model AND the port's listener
# process must be our serve.sh (its /proc/<pid>/cmdline carries MODEL_PATH). Without the
# cmd-line check, a same-named server holding the port would pass /v1/models after our own
# server died on "bind: address already in use" (see AGENTS.md section 9).
listener_pid () { ss -ltnpH "sport = :${PORT}" 2>/dev/null | grep -oE "pid=[0-9]+" | head -1 | cut -d= -f2; }
until curl -sf "http://localhost:${PORT}/health" >/dev/null \
      && curl -sf "http://localhost:${PORT}/v1/models" | grep -q "\"${MODEL}\"" \
      && LPID=$(listener_pid) && [ -n "$LPID" ] \
      && tr '\0' ' ' < "/proc/${LPID}/cmdline" | grep -q "${MODEL_PATH}"; do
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
