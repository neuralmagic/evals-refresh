# inference-optimization/Zaya1.5-8B-Diffusion-Final-MXFP4xFP8 — BFCL

| | |
|---|---|
| Task | `inspect_evals/bfcl` (4,981 samples: all V1, V2 and V3 categories of the Berkeley Function-Calling Leaderboard; gorilla repo commit dac44e7 pinned by the client env's fork branch) |
| Category | general-tool-usage (subclass: tool-use) |
| Exec tier | `agent` — no sandbox; native tool calling, multi-turn categories run stateful Python backends in-process |
| vLLM recipe | None — no recipes.vllm.ai entry and no vLLM quick-start exists for any Zaya1.5 checkpoint; served with the Zyphra vLLM fork (github.com/Zyphra/vllm-zaya-diffusion, branch prod at c1a8f6a69f): plain defaults at TP=1 on one H100, 131072 context, the fork's zaya reasoning + tool parsers, thinking default on, zaya tool parser + auto tool choice |

**Protocol note.** No Zaya1.5 card reports benchmark numbers (the staging repo ships no README), so
there is no card anchor to compare against; these runs are the base-vs-quant comparison. MXFP4xFP8 is
the **Hopper variant** of the study — MXFP4 (group-32, `imatrix_mse`, `mxfp4-pack-quantized`) weights
with FP8 **dynamic group-128** activations — and was run as such: served as the checkpoint ships, on
one H100, with the declared FP8 activations actually executing. On SM90 that scheme has kernels: the
Humming GEMM takes the checkpoint-declared FP8 activation schema for the 200 dense attention linears
(`HummingMxFp4LinearKernel`) and for the MoE experts (HUMMING Mxfp4 MoE backend), and this vLLM base
ranks Humming directly ahead of Marlin on SM90 (`prioritize_humming`) precisely so a weight-only
W4A16 path does not silently replace the declared activations; the FlashInfer/DeepGEMM W4A8 kernels
are SM100-only. `serve.log` must show both Humming lines and no activation-fallback warning — the
B200 host of the other three variants cannot serve this checkpoint as declared (no SM100 kernel for
dense MXFP4 + FP8-group-128; that history is in this repo's git log).

Everything else matches the sibling variants: sampling temperature 1.0 / top_p 1.0 (the checkpoint's
`generation_config.json` sets no sampling keys, so vLLM's defaults apply, sent explicitly per
request), thinking on — the chat template's `enable_thinking` kwarg set true server-side and per
request — at the model's only "effort" (it has no levels), 1 epoch, and the task definitions pinned
at inspect_evals 0.20.0 (the bfcl client env installs the neuralmagic fork's scorer-fix branch, the
same branch the sibling runs used). The reasoning and tool parsers are the fork's own
(`--reasoning-parser zaya`, `--tool-call-parser zaya`: ZayaParser, a Qwen3-style think-block grammar
with `<zyphra_tool_call>` XML tool delimiters). No speculative decoding: the quants ship no tidar
draft heads, so all four variants of the study run the identical autoregressive path.

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here
  (parallelism, context length, reasoning parser, thinking default, zaya tool parser + auto tool choice).
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here
  (epochs, sampling params, max tokens, time limit, concurrency).
- `server_requirements.txt` / `client_requirements.txt` — `pip freeze` of the vLLM and Inspect
  venvs that produced the results below; the server file's header also records the two fork
  working-tree fixes this quantized checkpoint needs (see Patches).
- `local_orchestrator.sh` — runs everything in your local dev environment: activates the
  venvs, sets GPUs and TP/DP, starts `serve.sh` in the background, runs `run_eval.sh`, tears down.
  **This is the only file you should modify** to match the environment you run in.
- `assets/generate_config.json` — per-request `extra_body.chat_template_kwargs.enable_thinking=true`,
  merged into every request via `--generate-config` (thinking on, on the request side too).

## Run

### Setup (once per host)

Create a server and a client environment as below. The commands use the paths that
`local_orchestrator.sh` activates; if you keep the environments elsewhere, change the paths there.
`server_requirements.txt` and `client_requirements.txt` are the exact freezes of the environments
that produced the results below (host details in their headers).

```bash
# server: the Zyphra vLLM fork, branch prod at c1a8f6a69f (upstream vLLM main base 34b780fe6 of
# 2026-11-08 + the fork's Zaya model, native under vllm/models/zaya, zaya parsers). The fork's Zaya
# code is Python / Triton / CuTe DSL only, so the compiled kernels come from the upstream vLLM
# nightly wheel of that base commit (VLLM_USE_PRECOMPILED picks the published wheel and build; the
# fork checkout must stay a git checkout for its package data). A cold install takes ~10 min.
git clone -b prod https://github.com/Zyphra/vllm-zaya-diffusion /data/kylesayrs/src/vllm-zaya-diffusion
uv venv /data/kylesayrs/venvs/vllm-zaya-prod --python 3.12
cd /data/kylesayrs/src/vllm-zaya-diffusion
VLLM_USE_PRECOMPILED=1 uv pip install --python /data/kylesayrs/venvs/vllm-zaya-prod/bin/python -e .
# → vllm 0.1.dev25034+gc1a8f6a69.precompiled. Apply the two working-tree fixes of the Patches
# section before serving this quantized checkpoint; the sibling checkpoints don't need them.
```

The client venv for bfcl differs from the knowledge tasks: it installs the neuralmagic/inspect_evals
fork branch with the multi-turn-scorer fix (see Patches for upstream) — `client_requirements.txt` is
its exact freeze:

```bash
python3.12 -m venv /data/kylesayrs/venvs/inspect-zaya-bfcl
/data/kylesayrs/venvs/inspect-zaya-bfcl/bin/pip install \
  "inspect-evals[bfcl] @ git+https://github.com/neuralmagic/inspect_evals@fix/bfcl-multi-turn-scorer-short-trajectories" \
  "inspect-ai==0.3.263" "openai==3.14.0" "agent-client-protocol==0.12.1"
```

The first run clones the gorilla repository at the pinned commit for the data and the multi-turn
backends (needs network). No Docker needed.

### Run the eval

```bash
./local_orchestrator.sh --limit 5     # smoke test first; read the samples
./local_orchestrator.sh               # full run
inspect view --log-dir ./logs         # browse samples
```

## Results

With model generation config:

`temperature=1.0, top_p=1.0, max_tokens=65536 (per turn), time_limit=7200s, client_timeout=7200, extra_body.chat_template_kwargs.enable_thinking=true, TP=1 DP=1, epochs=1, 64 samples in flight`

the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy (pass@1, all 4981 samples count; errors and unscored are 0) | 0.634 (3158 of 4981) |
| stderr (binomial) | 0.007 |
| samples | 4981 (1 epoch) |
| sample errors | 0 |
| generations truncated at max_tokens (final turn) | 5 |
| turns truncated at max_tokens (any turn) | 9 |
| generations / turns ending at the context window (model_length) | 4 / 5 |
| time-limit hits (7200 s) | 0 |
| per category (accuracy, samples) | exec_multiple 0.900 (50); exec_parallel 0.340 (50); exec_parallel_multiple 0.475 (40); exec_simple 0.980 (100); irrelevance 0.667 (240); live_irrelevance 0.644 (884); live_multiple 0.743 (1053); live_parallel 0.375 (16); live_parallel_multiple 0.458 (24); live_relevance 0.813 (16); live_simple 0.744 (258); multi_turn_base 0.715 (200); multi_turn_composite 0.035 (200); multi_turn_long_context 0.650 (200); multi_turn_miss_func 0.485 (200); multi_turn_miss_param 0.565 (200); multiple 0.875 (200); parallel 0.275 (200); parallel_multiple 0.405 (200); simple_java 0.360 (100); simple_javascript 0.280 (50); simple_python 0.898 (400); sql 0.360 (100) |

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 6,196 | 799 | 693 |
| median | 917 | 425 | 341 |
| p99 | 74,108 | 5,790 | 5,264 |
| max | 131,014 | 65,536 | 65,536 |

Reasoning tokens are a subset of output tokens (the reasoning block is generated then the answer).
Input tokens are cumulative over turns (multi-turn categories resend history). BFCL's tools are
in-process simulated backends (no shell, no network, no real filesystem), so there is no
solution-leak vector; the post-run tool-call audit (section 11) found 0 network hits across 19,307
tool calls over 140 distinct functions.

## Patches for upstream

`inspect_evals/bfcl/score/multi_turn_scorer.py` (task version 7, inspect_evals 0.20.0) raises
`ValueError: zip() argument 2 is shorter than argument 1` instead of scoring 0 when a multi-turn
sample ends (time or message limit) with fewer turns than the ground truth has, so such samples
become sample errors excluded from accuracy. Reported as
https://github.com/UKGovernmentBEIS/inspect_evals/issues/2544; the fix (missing turns count as empty,
task version 8-B) is branch `fix/bfcl-multi-turn-scorer-short-trajectories` (commit f712a94) of
https://github.com/neuralmagic/inspect_evals, which this dir's client venv installs from (see
Setup). The branch also needs `agent-client-protocol==0.12.1` pinned: the 1.1.0 it pulls by default
breaks inspect-ai 0.3.263's ACP imports (`No module named 'acp.helpers'`).

Serving this quantized checkpoint needed two defects fixed in the Zyphra vLLM fork checkout
(working-tree changes at /data/kylesayrs/src/vllm-zaya-diffusion, not pushed anywhere yet — both
should be reported to Zyphra/vllm-zaya-diffusion; they are inert for the BF16 base and any
stacked-layout checkpoint):

1. `vllm/models/zaya/nvidia/model.py` — `ZayaForCausalLM.load_weights` handled only the stacked
   expert layout (`experts.{gate_up,down}_proj[.<quant param>]`, what the BF16 base ships); the
   llm-compressor quants export the expanded per-expert layout
   (`experts.<id>.{gate,up,down}_proj[.<quant param>]`, one tensor per expert), which fell through
   to `params[name]` and died with `KeyError: 'model.layers.0.mlp.experts.0.down_proj.weight_packed'`.
   The fix loads those names through the same `w13`/`w2` parameters' MoE weight loaders with the
   expert id taken from the name (exactly what the stacked path's `load_expert` does per expert
   slice). The previous study hit the same class of defect in the older vLLM branch of the B200 host
   (see the sibling dirs' server_requirements.txt headers) — expanded quantized Zaya checkpoints
   have never loaded into a stock vLLM Zaya loader.
2. `vllm/models/zaya/nvidia/cca.py` — `ZayaCCA.prepare_weights` built the delayed-value init
   vector from `self.proj.weight.new_zeros` when the CCA projection has no bias; a quantized
   projection still carries `weight_packed` there (its `weight` materializes only after the quant
   method's weight processing), so the first quantized serve died with
   `AttributeError: 'MergedColumnParallelLinear' object has no attribute 'weight'`. The fix takes
   whichever raw tensor exists — only its device matters for `new_zeros`.
