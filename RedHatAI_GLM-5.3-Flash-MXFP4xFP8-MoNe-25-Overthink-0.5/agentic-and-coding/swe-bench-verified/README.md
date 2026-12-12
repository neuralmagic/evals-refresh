# RedHatAI/GLM-5.3-Flash-MXFP4xFP8-MoNe-25-Overthink-0.5 — SWE-bench Verified

| | |
|---|---|
| Task | `inspect_evals/swe_bench` (500 instances, `princeton-nlp/SWE-bench_Verified` test split, revision `c104f840cc`) |
| Category | agentic-and-coding (subclass: swe-agent) |
| Exec tier | `agent` — one prebuilt Docker image per instance (official SWE-bench images, Docker Hub), no internet, test-based grading |
| vLLM recipe | https://recipes.vllm.ai/zai-org/GLM-5.3-Flash (base model; the MXFP4xFP8 model card's 8x H200 command mirrors its single-node Hopper section — the recipes site has no MXFP4xFP8 entry) |
| Task source | neuralmagic fork of `inspect_evals` (commit `b4b5db39`), `src/inspect_evals/swe_bench` |

**Protocol note.** This checkpoint is `RedHatAI/GLM-5.3-Flash-MXFP4xFP8-MoNe-25` (MoNe 25% expert
sparsity: in each of the 42 MoE layers the 72 least salient of 288 routed experts are replaced by
constant "novice" vectors; the router keeps its full 288-row width) **plus the overthinking
penalty** of "Quantized Reasoning Models Think They Need to Think Longer, but They Do Not"
(arXiv:2606.00206) at strength lam=0.5: the `lm_head` rows of the paper's 50 hesitation-marker
tokens (" wait", " but", " Alternatively", ...; 49 resolve to single GLM tokens) are scaled by
`exp(-0.5)`, suppressing tokens that re-open reasoning branches after a correct intermediate
answer. The penalty is training-free and baked into the weights, so serving needs no extra
machinery. It has no published card score. Everything else matches this repo's
GLM-5.3-Flash-MXFP4xFP8 swe-bench-verified dir (same Inspect task, images, sampling, limits); one
epoch (pass@1). `inspect_evals` solves each instance with its default ReAct agent (`python`,
`bash_session`, `text_editor`, `submit`; 210 s tool timeout), `--message-limit 200`, a 14400 s
sample cap, no internet (the task's default), graded by the official `swebench` harness. MoNE
checkpoints support tensor parallelism only (no data/expert/sequence parallelism, EPLB or MoE LoRA
— even with the merged vLLM support, vllm-project/vllm#68147), so the model pair was served as
two parallel TP=4 x DP=1 replicas on disjoint 4-GPU sets, each keeping one coherent prefix cache.

Sampling: temperature 1.0, top_p 0.95 from the checkpoint's `generation_config.json`, which
matches the base model's since the 2026-12-10 Hub fix. Thinking is always on, effort `max`, set
server-side via `--default-chat-template-kwargs` and per request via `--reasoning-effort max`.
Served window 262144 with BF16 KV on Hopper; per-turn `--max-tokens 65536`.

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
# (vllm-project/vllm#68147). No patches are needed.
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
current Hub revision (2026-12-10; weight shards verified against the Hub's LFS sha256s;
byte-identical files shared with the MoNe-25 copy); unset it to let vLLM fetch
`RedHatAI/GLM-5.3-Flash-MXFP4xFP8-MoNe-25-Overthink-0.5` from the Hub instead. The dataset is
fetched on first use (nothing gated).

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
| resolved rate (pass@1, 1 epoch) | **0.714 (357 of 500)** |
| stderr | 0.020 |
| samples | 500 (500 instances × 1 epoch) |
| sample errors | 0 |
| message-limit hits (200 messages ≈ 100 turns; last agent message has no `submit`) | 111 (of which 51 still passed on the state they had reached) |
| time-limit hits (14400 s) | 0 |
| turns truncated at max_tokens | 13 |
| samples with network access / that read the reference fix from git history | 0 (audited) |

No card figure to compare against. For reference, on the same protocol in this repo the unpruned
`RedHatAI/GLM-5.3-Flash-MXFP4xFP8` resolves 0.748 (374/500) and the MoNe-25 parent (same-day run,
same config) resolves 0.734 (367/500): the overthinking penalty trims the mean output by 16%
(39,504 vs 46,820 tokens) and the median by 17% (32,946 vs 39,835) with resolved rate down 2.0
points (0.9σ, within noise) — the token savings are smaller than on the knowledge benchmarks and
do not buy accuracy on agentic tasks, where long traces also encode tool interactions, not just
second-guessing. Input tokens are cumulative over agent turns (history is resent each turn);
output is ~80% reasoning. Total run time 4.7 h at 32 concurrent samples on 4x H200 (the run ran
in parallel with the sibling MoNe-25 run on the other 4 GPUs).

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 2,851,234 | 39,504 | 31,758 |
| median | 2,207,140 | 32,946 | 26,830 |
| p99 | 10,138,072 | 160,663 | 114,782 |
| max | 16,055,223 | 241,447 | 240,321 |

No solution leaks: every instance ran offline (the task's default) — all `pip download` / `curl` /
`git clone` / `git ls-remote` attempts in the trajectories failed (no clone ever printed
`Receiving objects: 100%` / `Resolving deltas`, no successful download; the one `HTTP/1.1 200 OK`
in the trajectories is the agent's own localhost `manage.py runserver` test fixture for
django__django-16502, not an external fetch), and the official SWE-bench images carry no refs
newer than the instance's base commit, so the agents' `git log --all` / `git log --grep` searches
returned only pre-base history.

## Patches for upstream

- None for vLLM: MoNE support (expert substitution, including the compressed-tensors
  MXFP4-W4A8 path Hopper selects) is merged into vLLM main as of 2026-12-10
  (vllm-project/vllm#68147, merge commit 9fa34769). The overthink penalty itself is purely a
  weight-space edit with no runtime requirements.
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
