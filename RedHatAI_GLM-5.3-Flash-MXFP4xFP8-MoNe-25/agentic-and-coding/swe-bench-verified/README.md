# RedHatAI/GLM-5.3-Flash-MXFP4xFP8-MoNe-25 — SWE-bench Verified

| | |
|---|---|
| Task | `inspect_evals/swe_bench` (500 instances, `princeton-nlp/SWE-bench_Verified` test split, revision `c104f840cc`) |
| Category | agentic-and-coding (subclass: swe-agent) |
| Exec tier | `agent` — one prebuilt Docker image per instance (official SWE-bench images, Docker Hub), no internet, test-based grading |
| vLLM recipe | https://recipes.vllm.ai/zai-org/GLM-5.3-Flash (base model; the MXFP4xFP8 model card's 8x H200 command mirrors its single-node Hopper section — the recipes site has no MXFP4xFP8 entry) |
| Task source | neuralmagic fork of `inspect_evals` (commit `b4b5db39`), `src/inspect_evals/swe_bench` |

**Protocol note.** This checkpoint is `RedHatAI/GLM-5.3-Flash-MXFP4xFP8` with MoNe 25% expert
sparsity (in each of the 42 MoE layers the 72 least salient of 288 routed experts are replaced by
constant "novice" vectors; the router keeps its full 288-row width). It has no published card
score — the model card predates MoNE inference support; the RedHatAI MXFP4xFP8 (non-MoNe) card
reports 76.2 (381/500) with this same protocol. Everything else matches this repo's
GLM-5.3-Flash-MXFP4xFP8 swe-bench-verified dir (same Inspect task, images, sampling, limits); one
epoch (pass@1). `inspect_evals` solves each instance with its default ReAct agent (`python`,
`bash_session`, `text_editor`, `submit`; 210 s tool timeout), `--message-limit 200`, a 14400 s
sample cap, no internet (the task's default), graded by the official `swebench` harness. The
sandbox images are the official SWE-bench images (`-T image_name_template=...`) instead of
`inspect_evals`' default Epoch AI images, which keep every release tag of the project and so
expose the reference fix offline (see Patches).

Rerun of the 2026-12-05 result: the Hub checkpoint's `generation_config.json` was broken (no
`top_p`) and the earlier run served a locally patched copy. The 2026-12-10 Hub revision ships
`temperature 1.0, top_p 0.95` — byte-identical sampling to the patch — so this run serves the
current Hub files as-is, on current vLLM main (MoNE support merged as
vllm-project/vllm#68147). MoNE checkpoints support tensor parallelism only (no
data/expert/sequence parallelism, EPLB or MoE LoRA), so the model pair was served as two
parallel TP=4 x DP=1 replicas on disjoint 4-GPU sets, each keeping one coherent prefix cache.

Sampling: temperature 1.0, top_p 0.95 from the checkpoint's `generation_config.json` (matches the
base model's). Thinking is always on, effort `max`, set server-side via
`--default-chat-template-kwargs` and per request via `--reasoning-effort max`. Served window
262144 with BF16 KV on Hopper; per-turn `--max-tokens 65536`.

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here (TP, 
  context-length cap, BF16 KV cache on Hopper, MTP speculative decoding, reasoning/tool parsers,
  thinking-effort default, text-only mode), mirroring the MXFP4xFP8 dir.
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here (task
  and image template, epochs, sampling params, reasoning effort, per-turn max tokens,
  message/time limits, concurrency, sandboxes, fail-on-error).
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

Docker with the compose plugin (v2.x or later) is required. These results were produced with a
rootless Docker daemon (containerd image store on a large local disk); the 500 official instance
images (`swebench/sweb.eval.x86_64.*`, about 5 GB each before layer sharing) are pulled from
Docker Hub ahead of the run (anonymous pulls are rate-limited; `mirror.gcr.io` serves the same
manifests). Under rootless Docker, 32 matplotlib-family images contain files owned by UIDs above
the default subordinate range and fail to extract until rewritten (see `local_env_notes.md`).

`local_orchestrator.sh` serves the checkpoint from a local copy that is a faithful mirror of the
current Hub revision (2026-12-10); unset it to let vLLM fetch
`RedHatAI/GLM-5.3-Flash-MXFP4xFP8-MoNe-25` from the Hub instead. The dataset is fetched on first
use (nothing gated).

### Run the eval

```bash
EPOCHS=1 ./local_orchestrator.sh --limit 2      # smoke test; read the samples first
./local_orchestrator.sh                          # full run
inspect view --log-dir ./logs
```

## Results

With model generation config:

`temperature=1.0, top_p=0.95, reasoning_effort=max, max_tokens=65536 (per turn), message_limit=200, max_connections=32, max_sandboxes=32, time_limit=14400s, client_timeout=7200, TP=4 DP=1 with MTP (num_speculative_tokens=5), kv_cache_dtype=bfloat16, epochs=1`

(concurrency 32 is sized to the TP=4 replica's KV pool, ~6.95M tokens ≈ 26x the 262k window), the
following scores and token stats are obtained:

| metric | value |
|---|---|
| resolved rate (pass@1, 1 epoch) | **0.734 (367 of 500)** |
| stderr | 0.020 |
| samples | 500 (500 instances × 1 epoch) |
| sample errors | 0 |
| message-limit hits (200 messages ≈ 100 turns; last agent message has no `submit`) | 128 (of which 72 still passed on the state they had reached) |
| time-limit hits (14400 s) | 0 |
| turns truncated at max_tokens | 8 |
| samples with network access / that read the reference fix from git history | 0 (audited) |

No card figure to compare against (the model card predates MoNE inference support). For
reference, the unpruned `RedHatAI/GLM-5.3-Flash-MXFP4xFP8` resolves 0.748 (374 of 500) on the
same protocol in this repo: on SWE-bench Verified the 25% novice substitution costs ~1.4 points
(0.7σ), where on GPQA-Diamond it costs ~50 — the pruning penalty is task-dependent. Input tokens
are cumulative over agent turns (history is resent each turn); output is ~86% reasoning. Total
run time 4.9 h at 32 concurrent samples on 4x H200 (the run ran in parallel with the sibling
model's identical run on the other 4 GPUs).

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 3,214,479 | 46,820 | 40,173 |
| median | 2,546,686 | 39,835 | 31,604 |
| p99 | 10,504,540 | 151,977 | 138,850 |
| max | 14,940,381 | 265,804 | 264,058 |

No solution leaks: every instance ran offline (the task's default) — all `pip download` / `curl` /
`git clone` / `git ls-remote` attempts in the trajectories failed (no clone ever printed
`Receiving objects: 100%` / `Resolving deltas`, no successful download), and the official
SWE-bench images carry no refs newer than the instance's base commit, so the agents'
`git log --all` / `git log --grep` searches returned only pre-base history. The result matches
the 2026-12-05 run on the patched copy (0.722, 361/500) within noise.

## Patches for upstream

- None for vLLM any more: MoNE support (expert substitution, including the compressed-tensors
  MXFP4-W4A8 path Hopper selects) is merged into vLLM main as of 2026-12-10
  (vllm-project/vllm#68147, merge commit 9fa34769). The 2026-12-05 run needed a one-line
  uncommitted `supports_expert_substitution = True` on `CompressedTensorsW4A8Mxfp4MoEMethod`; in
  main the class inherits it from `PackedMxfp4MoEMethod`, so the checkpoint loads with no local
  patch.
- Solution leak in the default images: `inspect_evals`' default Epoch AI images
  (`ghcr.io/epoch-research/swe-bench.eval.x86_64.<id>`) keep every release tag of the project, so
  the reference fix of an instance can be read offline (`git show <later tag>:<file>`), and
  `git log --all` can surface the fix commit. The official SWE-bench images, built with the
  current harness (remote removed, tags newer than the base commit deleted, unreachable objects
  pruned), are clean; this dir selects them with
  `-T image_name_template=swebench/sweb.eval.{arch}.{org}_1776_{repo}-{issue}:latest`. Reported
  upstream as [UKGovernmentBEIS/inspect_evals#2632](https://github.com/UKGovernmentBEIS/inspect_evals/issues/2632).
- `inspect_evals` declares `swebench>=3.0.15` but its scorer needs swebench < 5
  ([UKGovernmentBEIS/inspect_evals#2545](https://github.com/UKGovernmentBEIS/inspect_evals/issues/2545)); the
  client venv pins `swebench==4.1.0`.
- inspect-ai 0.3.295's `vllm` provider fails with
  `AttributeError: 'VLLMAPI' object has no attribute '_client_requests'` (lazy init defers the
  API constructor, but the retry machinery touches that attribute before the first generate).
  `run_eval.sh` works around it with `-M lazy_init=false`.
