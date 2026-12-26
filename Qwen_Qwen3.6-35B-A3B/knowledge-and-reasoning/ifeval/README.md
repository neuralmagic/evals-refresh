# Qwen/Qwen3.6-35B-A3B — IFEval

| | |
|---|---|
| Task | `inspect_evals/ifeval` (google/IFEVal, 541 prompts, revision pinned by inspect_evals 0.20.0) |
| Category | knowledge-and-reasoning (subclass: instruction-following) |
| Exec tier | `none` — plain generation, no sandbox |
| vLLM recipe | https://recipes.vllm.ai/Qwen/Qwen3.6-35B-A3B (H100 config, features text_only, tool_calling, reasoning) |

**Protocol note.** The Qwen/Qwen3.6-35B-A3B card reports no IFEval number (its language table covers
MMLU-Pro, GPQA, LiveCodeBench and similar), so there is no card anchor to compare against; the number
below stands alone. The model runs in its default thinking mode (`enable_thinking=true`, the only
switch — no effort levels), sampled from the checkpoint's `generation_config.json`
(temperature 1.0, top_p 0.95, top_k 20; the card's presence_penalty=1.5 recommendation is not in
`generation_config.json`, so vLLM's default 0.0 applies). One epoch (pass@1). Checkpoint: the
original BF16 weights, revision `345d467b` (Hub main at run time, served from the local HF-cache
snapshot). The recipe's Rust frontend (`VLLM_USE_RUST_FRONTEND=1`) is not part of the pip wheel this
serve uses; the Python frontend serves the same parsers.

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here
  (parallelism, `--language-model-only` for the text-only workload, qwen3_coder tool + qwen3
  reasoning parsers, thinking default), taken from the official recipe (H100, features text_only,
  tool_calling, reasoning).
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here
  (epochs, sampling params, thinking per request, max tokens, concurrency).
- `server_requirements.txt` / `client_requirements.txt` — `pip freeze` of the vLLM and Inspect
  venvs that produced the results below, with the host (GPUs, driver, CUDA, Python) in the header.
- `local_orchestrator.sh` — runs everything in your local dev environment: activates the venvs,
  sets GPUs (all 8, TP=2 x DP=4), the pinned checkpoint path and the port, starts `serve.sh` in
  the background, runs `run_eval.sh`, tears down. **This is the only file you should modify** to
  match the environment you run in.
- `assets/generate_config.json` — per-request `extra_body.chat_template_kwargs.enable_thinking=true`,
  merged into every request via `--generate-config` (thinking on, on the request side too).

## Run

### Setup (once per host)

Create a server and a client environment as below. The commands use the paths that
`local_orchestrator.sh` activates; if you keep the environments elsewhere, change the paths there.
`server_requirements.txt` and `client_requirements.txt` are the exact freezes of the environments
that produced the results below (host details in their headers).

```bash
# server: vllm 0.36.0 (the recipe's minimum is 0.17.0)
uv venv /data/kylesayrs/venvs/vllm-0.36 --python 3.12 && source /data/kylesayrs/venvs/vllm-0.36/bin/activate
uv pip install -r server_requirements.txt --torch-backend auto
# client (knowledge tasks): inspect-ai 0.3.263, the neuralmagic inspect_evals fork at its v0.20.0
# release commit, openai 3.14.0, the josejg fork of instruction_following_eval (the ifeval checker),
# agent-client-protocol 0.12.1.
python3.12 -m venv /data/kylesayrs/venvs/inspect-zaya
/data/kylesayrs/venvs/inspect-zaya/bin/pip install "inspect-ai==0.3.263" "openai==3.14.0" \
  "inspect_evals @ git+https://github.com/neuralmagic/inspect_evals@360484a06383f9260279938262d78ed646ddbca1" \
  "instruction_following_eval @ git+https://github.com/josejg/instruction_following_eval@0c495b2f95155e8b10acb919ae283bfb4d5be6e2" \
  "agent-client-protocol==0.12.1"
```

Model weights and datasets are fetched from the Hugging Face Hub on first use into the usual cache
(`HF_HOME` if set); nothing here is gated, and no Docker is needed.

### Run the eval

```bash
./local_orchestrator.sh --limit 5     # smoke test first; read the samples
./local_orchestrator.sh               # full run
inspect view --log-dir ./logs         # browse samples
```

## Results

With model generation config:

`temperature=1.0, top_p=0.95, top_k=20 (server default from generation_config.json; Inspect's vllm provider does not forward top_k), max_tokens=65536, client_timeout=7200, extra_body.chat_template_kwargs.enable_thinking=true, TP=2 DP=4, epochs=1, 128 samples in flight`

the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy (pass@1, headline `prompt_level_strict`; all 541 samples count, errors and unscored are 0) | 0.884 (478 of 541) |
| stderr (binomial) | 0.014 |
| samples | 541 (1 epoch) |
| sample errors | 0 |
| generations truncated at max_tokens | 7 |
| other scorer metrics | prompt_loose_acc 0.911 (493); inst_level_strict 0.917 (765 of 834 instructions); inst_level_loose 0.935 (780 of 834) |

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 57 | 3,750 | 3,343 |
| median | 51 | 2,520 | 2,044 |
| p99 | 111 | 65,536 | — |
| max | 373 | 65,536 | 65,536 |

Reasoning tokens are a subset of output tokens (the reasoning block is generated then the answer).
The output p99 sits exactly at the 65,536 `max_tokens` cap because the 7 truncated generations
(1.3% of samples) pin the top of the distribution; away from those, the median generation is
~2.5k output tokens. A truncated generation cannot satisfy an instruction that constrains the
response's end, so the truncations are the likely cause of those samples' failures.

## Patches for upstream

None.
