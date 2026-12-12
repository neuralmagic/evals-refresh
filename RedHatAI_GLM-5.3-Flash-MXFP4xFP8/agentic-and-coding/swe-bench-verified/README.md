# RedHatAI/GLM-5.3-Flash-MXFP4xFP8 — SWE-bench Verified

| | |
|---|---|
| Task | `inspect_evals/swe_bench` (500 instances, `princeton-nlp/SWE-bench_Verified` test split, revision `c104f840cc`) |
| Category | agentic-and-coding (subclass: swe-agent) |
| Exec tier | `agent` — one prebuilt Docker image per instance (official SWE-bench images, Docker Hub), no internet, test-based grading |
| vLLM recipe | https://recipes.vllm.ai/zai-org/GLM-5.3-Flash (base model; the MXFP4xFP8 model card's 8x H200 command mirrors its single-node Hopper section — the recipes site has no MXFP4xFP8 entry) |
| Task source | neuralmagic fork of `inspect_evals` (commit `b4b5db39`), `src/inspect_evals/swe_bench` |

**Protocol note.** The RedHatAI MXFP4xFP8 card reports SWE-bench Verified **76.2 (381/500)** with this same
protocol, so this number is comparable: `inspect_evals` solves each instance with its default ReAct agent
(`python`, `bash_session`, `text_editor`, `submit`; 210 s tool timeout), `--message-limit 200`, a 14400 s sample
cap, no internet (the task's default), graded by the official `swebench` harness (FAIL_TO_PASS and PASS_TO_PASS
must all pass). One epoch (pass@1). The sandbox images are the official SWE-bench images
(`-T image_name_template=swebench/sweb.eval.{arch}.{org}_1776_{repo}-{issue}:latest`) instead of
`inspect_evals`' default Epoch AI images, which keep every release tag of the project and so expose the reference
fix offline (see Patches). Checkpoint: MXFP4xFP8 (MXFP4 weights / FP8-activation MoE), compressed-tensors format
(LLM Compressor), base `zai-org/GLM-5.3-Flash`; the served copy's tokenizer files and `generation_config.json` are
byte-identical to the base model's (verified, sha256), so the sampling params (temperature 1.0, top_p 0.95) are
the base's exactly and also the server defaults. Thinking is always on, effort `max`, set server-side via
`--default-chat-template-kwargs` and per request via `--reasoning-effort max`. Served window 262144 with BF16 KV
on Hopper (the checkpoint's native 1M window would OOM the sparse-indexer JIT warm-up, AGENTS.md s.9); per-turn
`--max-tokens 65536` leaves room for several turns inside it.

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here (TP=8, context-length cap,
  BF16 KV cache on Hopper, MTP speculative decoding, reasoning/tool parsers, thinking-effort default, text-only
  mode), taken from the model card's serving command (the base recipe's Hopper section).
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here (task and image
  template, epochs, sampling params, reasoning effort, per-turn max tokens, message/time limits, concurrency,
  sandboxes, fail-on-error).
- `server_requirements.txt` / `client_requirements.txt` — `uv pip freeze` of the vLLM and Inspect venvs that
  produced the results below, with the host (GPUs, driver, CUDA, Python) in the header.
- `local_orchestrator.sh` — runs everything in your local dev environment: activates the venvs, sets GPUs (all 8,
  port 8000, one TP=8 replica so each sample's prefix cache stays on one replica), the local checkpoint path,
  starts `serve.sh` in the background, runs `run_eval.sh`, tears down. **This is the only file you should modify**
  to match the environment you run in.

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

Docker with the compose plugin (v2.x or later) is required. These results were produced with a rootless Docker
daemon (containerd image store on a large local disk); the 500 official instance images
(`swebench/sweb.eval.x86_64.*`, about 5 GB each before layer sharing) are pulled from Docker Hub ahead of the run
(anonymous pulls are rate-limited; `mirror.gcr.io` serves the same manifests). Under rootless Docker, 32
matplotlib-family images contain files owned by UIDs above the default subordinate range and fail to extract
until rewritten (see `local_env_notes.md`).

`local_orchestrator.sh` serves the checkpoint from a local copy (`MODEL_PATH`) whose tokenizer files and
`generation_config.json` are byte-identical to `zai-org/GLM-5.3-Flash`'s; unset it to let vLLM fetch
`RedHatAI/GLM-5.3-Flash-MXFP4xFP8` from the Hub. The dataset is fetched on first use (nothing gated).

### Run the eval

```bash
EPOCHS=1 ./local_orchestrator.sh --limit 2      # smoke test; read the samples first
./local_orchestrator.sh                          # full run
inspect view --log-dir ./logs
```

## Results

With model generation config:

`temperature=1.0, top_p=0.95, reasoning_effort=max, max_tokens=65536 (per turn), message_limit=200, max_connections=32, max_sandboxes=32, time_limit=14400s, client_timeout=7200, TP=8 DP=1 with MTP (num_speculative_tokens=5), kv_cache_dtype=bfloat16, epochs=1`

(concurrency 32 is sized to the TP=8 replica's KV pool, ~8.3M tokens ≈ 32x the 262k window)

the following scores and token stats are obtained:

| metric | value |
|---|---|
| resolved rate (pass@1, 1 epoch) | **0.748 (374 of 500)** |
| stderr | 0.019 |
| samples | 500 (500 instances × 1 epoch) |
| sample errors | 0 |
| message-limit hits (200 messages ≈ 100 turns) | 82 (of which 45 still passed on the state they had reached) |
| time-limit hits (14400 s) | 0 |
| turns truncated at max_tokens | 0 |
| samples with network access / that read the reference fix from git history | 0 (audited) |

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 2,551,786 | 35,541 | 28,596 |
| median | 1,918,909 | 31,528 | 24,732 |
| p99 | 8,276,175 | 111,808 | 100,118 |
| max | 10,726,238 | 139,221 | 123,750 |

Card (same protocol): 76.2 (381/500) — this run's 0.748 is consistent (0.7σ). Input tokens are cumulative over
agent turns (history is resent each turn); assistant turns per sample: median 56, mean 60, max 99. Reasoning is
80% of output. Total run time 3 h 38 min at 32 concurrent samples on 8x H200. No solution leaks: every instance
ran offline (the task's default) — all `pip download` / `curl` / `git ls-remote` attempts in the trajectories
failed with connection errors, and the official SWE-bench images carry no refs newer than the instance's base
commit, so the agents' frequent `git log --all` / `git log --grep` searches returned only pre-base history.

## Patches for upstream

- Solution leak in the default images: `inspect_evals`' default Epoch AI images
  (`ghcr.io/epoch-research/swe-bench.eval.x86_64.<id>`) keep every release tag of the project, so the reference
  fix of an instance can be read offline (`git show <later tag>:<file>`), and `git log --all` can surface the fix
  commit. The official SWE-bench images, built with the current harness (remote removed, tags newer than the base
  commit deleted, unreachable objects pruned), are clean; this dir selects them with
  `-T image_name_template=swebench/sweb.eval.{arch}.{org}_1776_{repo}-{issue}:latest`. Reported upstream as
  [UKGovernmentBEIS/inspect_evals#2632](https://github.com/UKGovernmentBEIS/inspect_evals/issues/2632).
- `inspect_evals` declares `swebench>=3.0.15` but its scorer needs swebench < 5
  ([UKGovernmentBEIS/inspect_evals#2545](https://github.com/UKGovernmentBEIS/inspect_evals/issues/2545)); the
  client venv pins `swebench==4.1.0`.
- vLLM is a build of the MoNE branch [vllm-project/vllm#68147](https://github.com/vllm-project/vllm/pull/68147)
  (commit `644a5b1`), unmodified for this model. The MoNe-25 sibling additionally needed a one-line local
  addition there (see its README).
- inspect-ai 0.3.295's `vllm` provider fails with
  `AttributeError: 'VLLMAPI' object has no attribute '_client_requests'` (its lazy init defers the API
  constructor, but the retry machinery touches that attribute before the first generate). `run_eval.sh` works
  around it with `-M lazy_init=false`.
