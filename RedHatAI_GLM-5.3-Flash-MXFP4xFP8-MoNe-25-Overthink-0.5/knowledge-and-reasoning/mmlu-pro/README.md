# RedHatAI/GLM-5.3-Flash-MXFP4xFP8-MoNe-25-Overthink-0.5 — MMLU-Pro

| | |
|---|---|
| Task | `inspect_evals/mmlu_pro` (12,032 questions, 0-shot, `TIGER-Lab/MMLU-Pro` test) |
| Category | knowledge-and-reasoning (subclass: knowledge-recall) |
| Exec tier | `none` — no Docker, no sandbox, no tools |
| vLLM recipe | https://recipes.vllm.ai/zai-org/GLM-5.3-Flash (base model; the MXFP4xFP8 model card's 8x H200 command mirrors its single-node Hopper section — the recipes site has no MXFP4xFP8 entry) |

**Protocol note.** This checkpoint is `RedHatAI/GLM-5.3-Flash-MXFP4xFP8-MoNe-25` (MoNe 25% expert
sparsity: in each of the 42 MoE layers the 72 least salient of 288 routed experts are replaced by
constant "novice" vectors; the router keeps its full 288-row width) **plus the overthinking
penalty** of "Quantized Reasoning Models Think They Need to Think Longer, but They Do Not"
(arXiv:2606.00206) at strength lam=0.5: the `lm_head` rows of the paper's 50 hesitation-marker
tokens (" wait", " but", " Alternatively", ...; 49 resolve to single GLM tokens) are scaled by
`exp(-0.5)`, suppressing tokens that re-open reasoning branches after a correct intermediate
answer. The penalty is training-free and baked into the weights, so serving needs no extra
machinery. It has no published card score. Everything else matches this repo's
GLM-5.3-Flash-MXFP4xFP8 mmlu-pro dir (same Inspect task, sampling, limits); one epoch (pass@1).
0-shot (the package default), thinking on (effort `max`), `choice()` scorer with `ANSWER: <letter>`
parsing. MoNE checkpoints support tensor parallelism only (no data/expert/sequence parallelism,
EPLB or MoE LoRA — even after the merged vLLM support, vllm-project/vllm#68147), so the model
pair was served as two parallel TP=4 x DP=1 replicas on disjoint 4-GPU sets.

Sampling: temperature 1.0, top_p 0.95 from the checkpoint's `generation_config.json`, which
matches the base model's since the 2026-12-10 Hub fix. Neither config sets top_k, min_p,
presence_penalty or repetition_penalty, so vLLM's defaults apply. max_tokens 32768 follows this
repo's mmlu-pro convention; the served window is 262144. Python frontend (current vLLM returns
reasoning in the OpenAI `reasoning` field, which inspect-ai >= 0.3.273 parses into a separate
reasoning content part).

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here (parallelism,
  context-length cap, BF16 KV cache on Hopper, MTP speculative decoding, reasoning parser,
  thinking-effort default, text-only mode), mirroring the MXFP4xFP8 dir.
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here (task,
  epochs, sampling, reasoning effort, max tokens, concurrency).
- `server_requirements.txt` / `client_requirements.txt` — `uv pip freeze` of the vLLM and Inspect
  venvs that produced the results below, with the host (GPUs, driver, CUDA, Python) in the header.
- `local_orchestrator.sh` — runs everything in your local dev environment: activates the venvs,
  sets GPUs, the local checkpoint path, starts `serve.sh` in the background, runs `run_eval.sh`,
  tears down. **This is the only file you should modify** to match the environment you run in.

## Run

### Setup (once per host)

```bash
# server: current vLLM main, which includes MoNE expert substitution
# (vllm-project/vllm#68147). No patches are needed.
python3.12 -m venv <vllm-venv> && source <vllm-venv>/bin/activate
cd <vllm-checkout at vllm-project/vllm main> && CUDA_HOME=/usr/local/cuda VLLM_USE_PRECOMPILED=1 uv pip install -e .

# client: Inspect + inspect_evals (neuralmagic fork) + openai + swebench 4.1.0
python3.12 -m venv <inspect-venv> && source <inspect-venv>/bin/activate
uv pip install -r client_requirements.txt   # or: uv pip install git+https://github.com/neuralmagic/inspect_evals.git openai "swebench==4.1.0"
```

The checkpoint is served from a local copy that is a faithful mirror of the current Hub revision
(2026-12-10; weight shards verified against the Hub's LFS sha256s; byte-identical files shared
with the MoNe-25 copy); unset `MODEL_PATH` to let vLLM fetch
`RedHatAI/GLM-5.3-Flash-MXFP4xFP8-MoNe-25-Overthink-0.5` from the Hub instead. The dataset is
fetched on first use (nothing gated; anonymous downloads are rate-limited, so pre-fetch or set
`HF_TOKEN`).

### Run the eval

```bash
EPOCHS=1 ./local_orchestrator.sh --limit 5      # smoke test; read the samples first
./local_orchestrator.sh                          # full run
inspect view --log-dir ./logs
```

## Results

With model generation config:

`temperature=1.0, top_p=0.95, max_tokens=32768, max_connections=192, client_timeout=7200, epochs=1, reasoning_effort='max'`

served TP=4 x DP=1 (one 4-GPU replica, BF16 KV, MTP num_speculative_tokens=5; KV pool 6,950,442
tokens ≈ 26.5x the 262k window; concurrency 192 uses ~40% of the pool at typical MMLU-Pro lengths),
the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy (pass@1, 1 epoch) | 0.685 (8,236 of 12,032) |
| stderr | 0.004 |
| samples | 12,032 (1 epoch) |
| truncated (stop_reason=max_tokens) | 1,482 |
| unparsed answers (scored N) | 1,495 (essentially the truncated samples; all counted as failures) |
| sample errors | 0 |

No card figure to compare against. For reference, on the same protocol in this repo the unpruned
`RedHatAI/GLM-5.3-Flash-MXFP4xFP8` scores 0.871 and the MoNe-25 parent (same-day run, same
config) scores 0.681: the overthinking penalty keeps MMLU-Pro accuracy unchanged (within noise,
+0.4 points) while cutting the median output by 33% (2,956 vs 4,440 tokens), the mean by 13%
(8,928 vs 10,305) and cap hits by 18% (1,482 vs 1,808) — on knowledge-recall questions the
penalty mostly removes second-guessing branches, not the first-pass chain.

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 252 | 8,928 | 8,846 |
| median | 219 | 2,956 | 2,856 |
| p99 | 658 | 32,768 | 32,768 |
| max | 1,407 | 32,768 | 32,768 |

Output is ~99% reasoning; the distribution is heavy-tailed and pinned at the 32,768 cap. Total
eval time 9.7 h at 192 concurrent samples (12% faster than the MoNe-25 parent under the same
deployment, matching its smaller token counts).

## Patches for upstream

- None for vLLM: MoNE support (expert substitution, including the compressed-tensors
  MXFP4-W4A8 path Hopper selects) is merged into vLLM main as of 2026-12-10
  (vllm-project/vllm#68147, merge commit 9fa34769). The overthink penalty itself is purely a
  weight-space edit with no runtime requirements.
- inspect-ai 0.3.295's `vllm` provider fails with
  `AttributeError: 'VLLMAPI' object has no attribute '_client_requests'` (lazy init defers the API
  constructor, but the retry machinery touches that attribute before the first generate).
  `run_eval.sh` works around it with `-M lazy_init=false`.
