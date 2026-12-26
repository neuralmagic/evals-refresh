# Qwen/Qwen4-35B-A3B — IFEval

| | |
|---|---|
| Task | `inspect_evals/ifeval` (google/IFEVal, 541 prompts, revision pinned by inspect_evals 0.20.0) |
| Category | knowledge-and-reasoning (subclass: instruction-following) |
| Exec tier | `none` — plain generation, no sandbox |
| vLLM recipe | https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B (H100 config, variant bf16, features text_only, tool_calling, reasoning, spec_decoding) |

**Protocol note.** The Qwen/Qwen4-35B-A3B card reports no IFEval number, so there is no card anchor to
compare against; the number below stands alone. The model runs in its default thinking mode at the
highest of its `reasoning_effort` levels (`xhigh`; the template default is `high`), sampled from the
checkpoint's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20 — the card's thinking-mode
values; its min_p / presence_penalty / repetition_penalty recommendations are the vLLM defaults). One
epoch (pass@1). Checkpoint: the original BF16 weights, revision `c93e56b8` (Hub main at run time,
served from the local HF-cache snapshot; the 2026-12-07 MTP-module update is included — it changes
generation speed, not output quality, and the MTP draft is verified against the unchanged main model).
Serving follows the recipe including MTP speculative decoding (3 draft tokens) and the natively-QAT-trained
NVFP4 KV cache; `--max-model-len 262144` replaces the recipe's `auto` because the sparse-indexer JIT
warm-up near the native 1M window OOMs 80 GB GPUs (see the comment in `serve.sh`). The recipe's Rust
frontend (`VLLM_USE_RUST_FRONTEND=1`) is not part of the pip wheel this serve uses; the Python frontend
serves the same parsers.

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here
  (parallelism, context cap, NVFP4 KV cache + FP8 indexer cache, MTP speculative decoding,
  `--language-model-only` for the text-only workload, qwen4 tool + reasoning parsers, thinking
  default), taken from the official recipe (H100, variant bf16, features text_only, tool_calling,
  reasoning, spec_decoding).
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here
  (epochs, sampling params, reasoning effort per request, max tokens, concurrency).
- `server_requirements.txt` / `client_requirements.txt` — `pip freeze` of the vLLM and Inspect
  venvs that produced the results below, with the host (GPUs, driver, CUDA, Python) in the header.
- `local_orchestrator.sh` — runs everything in your local dev environment: activates the venvs,
  sets GPUs (all 8, TP=2 x DP=4), the pinned checkpoint path and the port, starts `serve.sh` in
  the background, runs `run_eval.sh`, tears down. **This is the only file you should modify** to
  match the environment you run in.

## Run

### Setup (once per host)

Create a server and a client environment as below. The commands use the paths that
`local_orchestrator.sh` activates; if you keep the environments elsewhere, change the paths there.
`server_requirements.txt` and `client_requirements.txt` are the exact freezes of the environments
that produced the results below (host details in their headers).

```bash
# server: vllm 0.36.0 (the recipe's minimum; the first release serving qwen4_moe)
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
(`HF_HOME` if set); nothing here is gated, and no Docker is needed. The engine holds the checkpoint's
20B n-gram table (~41 GB at BF16) in pinned host RAM — one copy per DP engine.

### Run the eval

```bash
./local_orchestrator.sh --limit 5     # smoke test first; read the samples
./local_orchestrator.sh               # full run
inspect view --log-dir ./logs         # browse samples
```

## Results

With model generation config:

`temperature=1.0, top_p=0.95, top_k=20 (server default from generation_config.json; Inspect's vllm provider does not forward top_k), reasoning_effort=xhigh, max_tokens=65536, client_timeout=7200, TP=2 DP=4, epochs=1, 128 samples in flight`

the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy (pass@1, headline `prompt_level_strict`; all 541 samples count, errors and unscored are 0) | 0.813 (440 of 541) |
| stderr (binomial) | 0.017 |
| samples | 541 (1 epoch) |
| sample errors | 0 |
| generations truncated at max_tokens | 1 |
| other scorer metrics | prompt_loose_acc 0.865 (468); inst_level_strict 0.875 (730 of 834 instructions); inst_level_loose 0.909 (758 of 834) |

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 70 | 2,639 | 1,876 |
| median | 64 | 1,415 | 639 |
| p99 | 124 | 18,763 | — |
| max | 387 | 65,536 | 65,536 |

Reasoning tokens are a subset of output tokens (the reasoning block is generated then the answer).
The single truncated generation (0.2% of samples) pins the output max at the 65,536 `max_tokens` cap;
the p99 sits well below it, so the distribution is essentially uncensored. The card's "more concise
thinking at every effort level" is visible: the median sample reasons for 639 tokens
(Qwen3.6-35B-A3B on the same task: 2,044).

## Patches for upstream

None.
