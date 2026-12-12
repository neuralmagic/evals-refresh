# RedHatAI/GLM-5.3-Flash-MXFP4xFP8-MoNe-25-Overthink-0.5 — GPQA-Diamond

| | |
|---|---|
| Task | `inspect_evals/gpqa_diamond` (198 questions, 0-shot, `Idavidrein/gpqa` diamond) |
| Category | knowledge-and-reasoning (subclass: science-reasoning) |
| Exec tier | `none` — no Docker, no sandbox, no tools |
| vLLM recipe | https://recipes.vllm.ai/zai-org/GLM-5.3-Flash (base model; the MXFP4xFP8 model card's 8x H200 command mirrors its single-node Hopper section — the recipes site has no MXFP4xFP8 entry) |

**Protocol note.** This checkpoint is `RedHatAI/GLM-5.3-Flash-MXFP4xFP8-MoNe-25` (MoNe 25%
expert sparsity: in each of the 42 MoE layers the 72 least salient of 288 routed experts are
replaced by constant "novice" vectors; the router keeps its full 288-row width) **plus the
overthinking penalty** of "Quantized Reasoning Models Think They Need to Think Longer, but
They Do Not" (arXiv:2606.00206) at strength lam=0.5: the `lm_head` rows of the paper's 50
hesitation-marker tokens (" wait", " but", " Alternatively", ...; 49 resolve to single GLM
tokens) are scaled by `exp(-0.5)`, suppressing tokens that re-open reasoning branches after a
correct intermediate answer. The penalty is training-free and baked into the weights, so
serving needs no extra machinery. It has no published card score. Everything else matches
this repo's GLM-5.3-Flash-MXFP4xFP8 gpqa-diamond dir (same Inspect task, sampling, limits);
one epoch (pass@1).

Sampling: temperature 1.0, top_p 0.95 from the checkpoint's `generation_config.json`, which
matches the base model's since the 2026-12-10 Hub fix. Neither config sets top_k, min_p,
presence_penalty or repetition_penalty, so vLLM's defaults apply. Thinking is always on;
effort `max`, set server-side via `--default-chat-template-kwargs` and per request via
`--reasoning-effort max`. max_tokens 65536, served window 262144, python frontend (current
vLLM returns reasoning in the OpenAI `reasoning` field, which inspect-ai >= 0.3.273 parses
into a separate reasoning content part).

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
# (vllm-project/vllm#68147). No patches are needed.
python3.12 -m venv <vllm-venv> && source <vllm-venv>/bin/activate
cd <vllm-checkout at vllm-project/vllm main> && CUDA_HOME=/usr/local/cuda VLLM_USE_PRECOMPILED=1 uv pip install -e .

# client: Inspect + inspect_evals (neuralmagic fork) + openai + swebench 4.1.0
python3.12 -m venv <inspect-venv> && source <inspect-venv>/bin/activate
uv pip install -r client_requirements.txt   # or: uv pip install git+https://github.com/neuralmagic/inspect_evals.git openai "swebench==4.1.0"
```

The checkpoint is served from a local copy that is a faithful mirror of the current Hub
revision (2026-12-10; weight shards verified against the Hub's LFS sha256s; byte-identical
files shared with the MoNe-25 copy); unset `MODEL_PATH` to let vLLM fetch
`RedHatAI/GLM-5.3-Flash-MXFP4xFP8-MoNe-25-Overthink-0.5` from the Hub instead. The dataset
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

served TP=4 x DP=1 (one replica on 4x H200, BF16 KV, MTP num_speculative_tokens=5; KV pool
6,950,442 tokens ≈ 26.5x the 262k window), the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy (pass@1, 1 epoch) | 0.354 (70 of 198) |
| stderr | 0.034 |
| samples | 198 (1 epoch) |
| truncated (stop_reason=max_tokens) | 58 |
| unparsed answers | 58 (the truncated samples; counted as failures above) |
| sample errors | 0 |

No card figure to compare against. For reference, on the same protocol in this repo the
unpruned `RedHatAI/GLM-5.3-Flash-MXFP4xFP8` scores 0.894 and the MoNe-25 parent (same-day run,
same config) scores 0.374: at effort `max` the overthink penalty trims the median GPQA reasoning
trace by ~12% (28,613 vs 32,526 output tokens) and cuts cap hits from 72 to 58 of 198, with
accuracy unchanged within noise (-2 points, ~0.5 sigma).

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 269 | 34,296 | 34,204 |
| median | 234 | 28,613 | 28,441 |
| p99 | 800 | 65,536 | 65,536 |
| max | 2,824 | 65,536 | 65,536 |

Output is ~100% reasoning; the distribution is bimodal at the 65,536 cap. Total run time ~42
min at 128 concurrent samples.

## Patches for upstream

- None for vLLM: MoNE support (expert substitution, including the compressed-tensors
  MXFP4-W4A8 path Hopper selects) is merged into vLLM main as of 2026-12-10
  (vllm-project/vllm#68147, merge commit 9fa34769). The overthink penalty itself is purely a
  weight-space edit, with no runtime requirements.
- inspect-ai 0.3.295's `vllm` provider fails with
  `AttributeError: 'VLLMAPI' object has no attribute '_client_requests'` (lazy init defers
  the API constructor, but the retry machinery touches that attribute before the first
  generate). `run_eval.sh` works around it with `-M lazy_init=false`.
