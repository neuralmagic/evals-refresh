# RedHatAI/GLM-5.3-Flash-MXFP4xFP8-MoNe-25 — MMLU-Pro

| | |
|---|---|
| Task | `inspect_evals/mmlu_pro` (12,032 questions, 0-shot, `TIGER-Lab/MMLU-Pro` test) |
| Category | knowledge-and-reasoning (subclass: knowledge-recall) |
| Exec tier | `none` — no Docker, no sandbox, no tools |
| vLLM recipe | https://recipes.vllm.ai/zai-org/GLM-5.3-Flash (base model; the MXFP4xFP8 model card's 8x H200 command mirrors its single-node Hopper section — the recipes site has no MXFP4xFP8 entry) |

**Protocol note.** This checkpoint is `RedHatAI/GLM-5.3-Flash-MXFP4xFP8` with MoNe 25% expert sparsity
(in each of the 42 MoE layers the 72 least salient of 288 routed experts are replaced by constant
"novice" vectors; the router keeps its full 288-row width). It has no published card score — the
model card predates MoNE inference support; the RedHatAI MXFP4xFP8 (non-MoNe) card reports
MMLU-Pro 87.3 with this same Inspect stack. Everything else matches this repo's
GLM-5.3-Flash-MXFP4xFP8 mmlu-pro dir (same Inspect task, sampling, limits); one epoch (pass@1).
0-shot (the package default), thinking on (effort `max`), `choice()` scorer with `ANSWER: <letter>`
parsing.

Rerun of the 2026-12-05 result: the Hub checkpoint's `generation_config.json` was broken (no
`top_p`) and the earlier run served a locally patched copy. The 2026-12-10 Hub revision ships
`temperature 1.0, top_p 0.95` — byte-identical sampling to the patch — so this run serves the
current Hub files as-is, on current vLLM main, which includes MoNE support
(vllm-project/vllm#68147, merged 2026-12-10). MoNE checkpoints support tensor parallelism only
(no data/expert/sequence parallelism, EPLB or MoE LoRA), so the model pair was served as two
parallel TP=4 x DP=1 replicas on disjoint 4-GPU sets.

Sampling: temperature 1.0, top_p 0.95 from the checkpoint's `generation_config.json` (matches
the base model's). Neither config sets top_k, min_p, presence_penalty or repetition_penalty, so
vLLM's defaults apply. max_tokens 32768 follows this repo's mmlu-pro convention; the served
window is 262144. Python frontend (current vLLM returns reasoning in the OpenAI `reasoning`
field, which inspect-ai >= 0.3.273 parses into a separate reasoning content part).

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
# (vllm-project/vllm#68147). No patches are needed any more.
python3.12 -m venv <vllm-venv> && source <vllm-venv>/bin/activate
cd <vllm-checkout at vllm-project/vllm main> && CUDA_HOME=/usr/local/cuda VLLM_USE_PRECOMPILED=1 uv pip install -e .

# client: Inspect + inspect_evals (neuralmagic fork) + openai + swebench 4.1.0
python3.12 -m venv <inspect-venv> && source <inspect-venv>/bin/activate
uv pip install -r client_requirements.txt   # or: uv pip install git+https://github.com/neuralmagic/inspect_evals.git openai "swebench==4.1.0"
```

The checkpoint is served from a local copy that is a faithful mirror of the current Hub revision
(2026-12-10; weights verified against the Hub's LFS sha256s); unset `MODEL_PATH` to let vLLM
fetch `RedHatAI/GLM-5.3-Flash-MXFP4xFP8-MoNe-25` from the Hub instead (the repo needs
`HF_TOKEN`). The dataset is fetched on first use (nothing gated; anonymous downloads are
rate-limited, so pre-fetch or set `HF_TOKEN`).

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
| accuracy (pass@1, 1 epoch) | 0.681 (8,197 of 12,032) |
| stderr | 0.004 |
| samples | 12,032 (1 epoch) |
| truncated (stop_reason=max_tokens) | 1,808 |
| unparsed answers (scored N) | 1,816 (essentially the truncated samples; all counted as failures) |
| sample errors | 0 |

The result matches the 2026-12-05 run (0.682, 8,211, on the locally patched copy with the same
sampling) — the Hub's fixed `generation_config.json` reproduces it exactly. No card figure to
compare against (the model card predates MoNE inference support). For reference, the unpruned
`RedHatAI/GLM-5.3-Flash-MXFP4xFP8` scores 0.871 on the same protocol (this repo): the 25% novice
substitution costs ~19 points on MMLU-Pro and roughly quadruples the output length — 15% of
samples run into the 32,768 cap without producing an answer.

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 252 | 10,305 | 10,232 |
| median | 219 | 4,440 | 4,348 |
| p99 | 658 | 32,768 | 32,768 |
| max | 1,407 | 32,768 | 32,768 |

Output is ~99% reasoning; the distribution is heavy-tailed and pinned at the 32,768 cap. Total
eval time 11.1 h at 192 concurrent samples (~2,950 tok/s generation; raising client concurrency
from 128 to 192 lifted throughput ~45% over the TP=8 x 128 setup because the MoE expert GEMMs
amortize weight reads at these batch sizes).

## Patches for upstream

- None for vLLM any more: MoNE support (expert substitution, including the compressed-tensors
  MXFP4-W4A8 path Hopper selects) is merged into vLLM main as of 2026-12-10
  (vllm-project/vllm#68147, merge commit 9fa34769).
- inspect-ai 0.3.295's `vllm` provider fails with
  `AttributeError: 'VLLMAPI' object has no attribute '_client_requests'` (lazy init defers the API
  constructor, but the retry machinery touches that attribute before the first generate).
  `run_eval.sh` works around it with `-M lazy_init=false`.
