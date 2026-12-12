# RedHatAI/GLM-5.3-Flash-MXFP4xFP8 — MMLU-Pro

| | |
|---|---|
| Task | `inspect_evals/mmlu_pro` (12,032 questions, 0-shot, `TIGER-Lab/MMLU-Pro` test) |
| Category | knowledge-and-reasoning (subclass: knowledge-recall) |
| Exec tier | `none` — no Docker, no sandbox, no tools |
| vLLM recipe | https://recipes.vllm.ai/zai-org/GLM-5.3-Flash (base model; the MXFP4xFP8 model card's 8x H200 command mirrors its single-node Hopper section — the recipes site has no MXFP4xFP8 entry) |

0-shot (the package default), thinking on (effort `max`), `choice()` scorer with `ANSWER:
<letter>` parsing. The RedHatAI MXFP4xFP8 card reports MMLU-Pro 87.3 (pass@1, this same
Inspect/ReAct stack, one TP=8 replica with BF16 KV and MTP-5); this run is the same protocol,
one epoch.

Sampling: temperature 1.0, top_p 0.95 from the base model's (`zai-org/GLM-5.3-Flash`)
`generation_config.json`. The MXFP4xFP8 checkpoint's own tokenizer files and
`generation_config.json` are byte-identical to the base model's (verified, sha256), so the
values sent per request are also the server defaults. Neither config sets top_k, min_p,
presence_penalty or repetition_penalty, so vLLM's defaults apply. Thinking is always on;
effort `max`, set server-side via `--default-chat-template-kwargs` and per request via
`--reasoning-effort max`. max_tokens 32768 follows this repo's mmlu-pro convention; the
served window is capped at 262144 (the checkpoint's native 1M window would OOM the
sparse-indexer JIT warm-up on Hopper, AGENTS.md s.9). Python frontend (current vLLM returns
reasoning in the OpenAI `reasoning` field, which inspect-ai >= 0.3.273 parses into a separate
reasoning content part).

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here
  (parallelism, context-length cap, BF16 KV cache on Hopper, MTP speculative decoding,
  reasoning parser, thinking-effort default, text-only mode), taken from the model card's
  serving command (the base recipe's Hopper section).
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here
  (task, epochs, sampling params, reasoning effort, max tokens, concurrency).
- `server_requirements.txt` / `client_requirements.txt` — `uv pip freeze` of the vLLM and
  Inspect venvs that produced the results below, with the host (GPUs, driver, CUDA, Python)
  in the header.
- `local_orchestrator.sh` — runs everything in your local dev environment: activates the
  venvs, sets GPUs (all 8, port 8000, one TP=8 replica), the local checkpoint path, starts
  `serve.sh` in the background, runs `run_eval.sh`, tears down. **This is the only file you
  should modify** to match the environment you run in.

## Run

### Setup (once per host)

```bash
# server: vLLM build of the MoNE branch vllm-project/vllm#68147, commit 644a5b1
# (both models of this pair are served with the same venv; the MoNe-25 sibling needs it,
# the MXFP4xFP8 checkpoint runs on vLLM >= 0.32 as well)
python3.12 -m venv <vllm-venv> && source <vllm-venv>/bin/activate
cd <vllm-checkout-at-644a5b1> && CUDA_HOME=/usr/local/cuda VLLM_USE_PRECOMPILED=1 uv pip install -e .

# client: Inspect + inspect_evals (neuralmagic fork) + openai + swebench 4.1.0
python3.12 -m venv <inspect-venv> && source <inspect-venv>/bin/activate
uv pip install -r client_requirements.txt   # or: uv pip install git+https://github.com/neuralmagic/inspect_evals.git openai "swebench==4.1.0"
```

The checkpoint is served from a local copy (`MODEL_PATH` in `local_orchestrator.sh`) whose
tokenizer files and `generation_config.json` are byte-identical to `zai-org/GLM-5.3-Flash`'s;
unset `MODEL_PATH` to let vLLM fetch `RedHatAI/GLM-5.3-Flash-MXFP4xFP8` from the Hub instead.
The dataset is fetched on first use (nothing gated; anonymous downloads are rate-limited, so
pre-fetch or set `HF_TOKEN`).

### Run the eval

```bash
EPOCHS=1 ./local_orchestrator.sh --limit 5      # smoke test; read the samples first
./local_orchestrator.sh                          # full run
inspect view --log-dir ./logs
```

## Results

With model generation config:

`temperature=1.0, top_p=0.95, max_tokens=32768, max_connections=128, client_timeout=7200, epochs=1, reasoning_effort='max'`

the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy (pass@1, 1 epoch) | 0.871 (10,479 of 12,032) |
| stderr | 0.003 |
| samples | 12,032 (1 epoch) |
| truncated (stop_reason=max_tokens) | 68 |
| unparsed answers | 85 (68 truncated + 17 that answered without a parseable `ANSWER: <letter>`; all counted as failures) |
| sample errors | 0 |

Card (RedHatAI's protocol, this same harness): 87.3 — consistent with this run (0.871).

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 252 | 2,606 | 2,493 |
| median | 219 | 602 | 480 |
| p99 | 658 | 27,096 | 26,894 |
| max | 1,407 | 32,768 | 32,768 |

Reasoning dominates the output (96%); the distribution is heavy-tailed (median 602 vs mean
2,606 output tokens; the p99 trace runs to ~27k of the 32,768 cap). Total run time 4 h 20 min
at 128 concurrent samples.

## Patches for upstream

- vLLM is a build of the MoNE branch [vllm-project/vllm#68147](https://github.com/vllm-project/vllm/pull/68147)
  (commit `644a5b1`), unmodified for this model. The MoNe-25 sibling additionally needed a
  one-line local addition there (see its README).
- inspect-ai 0.3.295's `vllm` provider fails with
  `AttributeError: 'VLLMAPI' object has no attribute '_client_requests'` (its lazy init
  defers the API constructor, but the retry machinery touches that attribute before the first
  generate). `run_eval.sh` works around it with `-M lazy_init=false`.
