# RedHatAI/GLM-5.3-Flash-MXFP4xFP8-MoNe-25 — GPQA-Diamond

| | |
|---|---|
| Task | `inspect_evals/gpqa_diamond` (198 questions, 0-shot, `Idavidrein/gpqa` diamond) |
| Category | knowledge-and-reasoning (subclass: science-reasoning) |
| Exec tier | `none` — no Docker, no sandbox, no tools |
| vLLM recipe | https://recipes.vllm.ai/zai-org/GLM-5.3-Flash (base model; the MXFP4xFP8 model card's 8x H200 command mirrors its single-node Hopper section — the recipes site has no MXFP4xFP8 entry) |

**Protocol note.** This checkpoint is `RedHatAI/GLM-5.3-Flash-MXFP4xFP8` with MoNe 25% expert
sparsity (in each of the 42 MoE layers the 72 least salient of 288 routed experts are replaced
by constant "novice" vectors; the router keeps its full 288-row width). It has no published
card score — the model card predates MoNE inference support. Everything else matches this
repo's GLM-5.3-Flash-MXFP4xFP8 gpqa-diamond dir (same Inspect task, sampling, limits); one
epoch (pass@1).

Rerun of the 2026-12-05 result: the Hub checkpoint's `generation_config.json` was broken (no
`top_p`) and the earlier run served a locally patched copy. The 2026-12-10 Hub revision ships
`temperature 1.0, top_p 0.95` — byte-identical sampling to the patch — so this run serves the
current Hub files as-is, on current vLLM main, which includes MoNE support
(vllm-project/vllm#68147, merged 2026-12-10; no local patch needed, the Hopper W4A8
compressed-tensors path is covered). MoNE checkpoints support tensor parallelism only (no
data/expert/sequence parallelism, EPLB or MoE LoRA), so the model pair was served as two
parallel TP=4 x DP=1 replicas, one per model, on disjoint 4-GPU sets.

Sampling: temperature 1.0, top_p 0.95 from the checkpoint's `generation_config.json` (matches
the base model's). Neither config sets top_k, min_p, presence_penalty or repetition_penalty,
so vLLM's defaults apply. Thinking is always on; effort `max`, set server-side via
`--default-chat-template-kwargs` and per request via `--reasoning-effort max`. max_tokens
65536, served window 262144, python frontend (current vLLM returns reasoning in the OpenAI
`reasoning` field, which inspect-ai >= 0.3.273 parses into a separate reasoning content part).

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here
  (parallelism, context-length cap, BF16 KV cache on Hopper, MTP speculative decoding,
  reasoning parser, thinking-effort default, text-only mode), mirroring the MXFP4xFP8 dir.
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here
  (task, epochs, sampling, reasoning effort, max tokens, concurrency).
- `server_requirements.txt` / `client_requirements.txt` — `uv pip freeze` of the vLLM and
  Inspect venvs that produced the results below, with the host (GPUs, driver, CUDA, Python)
  in the header.
- `local_orchestrator.sh` — runs everything in your local dev environment: activates the
  venvs, sets GPUs, the local checkpoint path, starts `serve.sh` in the background, runs
  `run_eval.sh`, tears down. **This is the only file you should modify** to match the
  environment you run in.

## Run

### Setup (once per host)

```bash
# server: current vLLM main, which includes MoNE expert substitution
# (vllm-project/vllm#68147). No patches are needed any more.
python3.12 -m venv <vllm-venv> && source <vllm-venv>/bin/activate
cd <vllm-checkout at vllm-project/vllm main> && CUDA_HOME=/usr/local/cuda VLLM_USE_PRECOMPILED=1 uv pip install -e .

# client: Inspect + inspect_evals (neuralmagic fork) + openai + swebench 4.1.0
python3.12 -m venv <inspect-venv> && source <inspect-venv>/bin/activate
uv pip install -r client_requirements.txt   # or: uv pip install git+https://github.com/neuralmagic/inspect_evals.git openai "swebench==4.1.0"
```

The checkpoint is served from a local copy that is a faithful mirror of the current Hub
revision (2026-12-10; weights verified against the Hub's LFS sha256s); unset `MODEL_PATH` to
let vLLM fetch `RedHatAI/GLM-5.3-Flash-MXFP4xFP8-MoNe-25` from the Hub instead. The dataset
is fetched on first use (`Idavidrein/gpqa` diamond is gated on accepting its terms; the run
used the host's cached copy and `HF_TOKEN`).

### Run the eval

```bash
EPOCHS=1 ./local_orchestrator.sh --limit 5      # smoke test; read the samples first
./local_orchestrator.sh                          # full run
inspect view --log-dir ./logs
```

## Results

With model generation config:

`temperature=1.0, top_p=0.95, max_tokens=65536, max_connections=128, client_timeout=7200, epochs=1, reasoning_effort='max'`

served TP=4 x DP=1 (one 4-GPU replica, BF16 KV, MTP num_speculative_tokens=5; KV pool
6,950,442 tokens ≈ 26.5x the 262k window), the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy (pass@1, 1 epoch) | 0.374 (74 of 198) |
| stderr | 0.034 |
| samples | 198 (1 epoch) |
| truncated (stop_reason=max_tokens) | 72 |
| unparsed answers | 72 (the truncated samples; counted as failures above) |
| sample errors | 0 |

No card figure to compare against (the model card predates MoNE inference support). For
reference, the unpruned `RedHatAI/GLM-5.3-Flash-MXFP4xFP8` scores 0.894 on the same protocol
(this repo): the 25% novice substitution costs ~50 points on GPQA-Diamond and roughly
quadruples the output length — at effort `max` the pruned model reasons for a median of ~33k
tokens per question and 36% of traces run into the 65,536 cap without producing an answer.

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 269 | 38,142 | 38,068 |
| median | 234 | 32,526 | 32,438 |
| p99 | 800 | 65,536 | 65,536 |
| max | 2,824 | 65,536 | 65,536 |

Output is ~100% reasoning; the distribution is bimodal at the 65,536 cap. The superseded earlier
runs of this protocol (2026-12-05 on the MoNE PR branch at TP=8, and a same-day TP=8 rerun)
scored 0.414 (53 truncations) and 0.434 (50) — this run's 0.374 (72) is within combined noise of
both. Total run time ~48 min at 128 concurrent samples.

## Patches for upstream

- None for vLLM any more: MoNE support (expert substitution, including the
  compressed-tensors MXFP4-W4A8 path Hopper selects) is merged into vLLM main as of 2026-12-10
  (vllm-project/vllm#68147, merge commit 9fa34769). The 2026-12-05 run needed a one-line
  uncommitted `supports_expert_substitution = True` on `CompressedTensorsW4A8Mxfp4MoEMethod`;
  in main the class inherits it from `PackedMxfp4MoEMethod`, so the checkpoint loads with no
  local patch.
- inspect-ai 0.3.295's `vllm` provider fails with
  `AttributeError: 'VLLMAPI' object has no attribute '_client_requests'` (lazy init defers
  the API constructor, but the retry machinery touches that attribute before the first
  generate). `run_eval.sh` works around it with `-M lazy_init=false`.
