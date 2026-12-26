# Qwen/Qwen3.6-35B-A3B — Terminal-Bench 2.1

| | |
|---|---|
| Task | `inspect_harbor/terminal_bench_2_1` (89 tasks, Harbor hub package `terminal-bench/terminal-bench-2-1` pinned to digest `sha256:7d7bdc1c…`) |
| Category | agentic-and-coding (subclass: swe-agent) |
| Exec tier | `agent` — one prebuilt Docker container per task (Docker Hub), bash/python tools, hidden verifier |
| vLLM recipe | https://recipes.vllm.ai/Qwen/Qwen3.6-35B-A3B (H100 config, features text_only, tool_calling, reasoning) |
| Task source | https://hub.harborframework.com/datasets/terminal-bench/terminal-bench-2-1 |

**Protocol note.** The official leaderboard uses the Terminus 2 agent; `inspect_harbor` solves every task with
Inspect's generic ReAct agent (`bash`, `python`, `update_plan`, `submit`; 300 s tool timeout; automatic context
compaction). Harbor's per-task agent timeouts (600 s to 12000 s, most 900 s) are not applied; a single
`--time-limit 7200` is used for every task. Containers run without Harbor's per-task CPU cap (`override_cpus=0`)
and with `inspect_harbor`'s 6 GB memory floor; the tasks have public network by design. One epoch (pass@1).
The card reports Terminal-Bench **2.0** (51.5, Terminus-2 harness, 3 h timeout, avg of 5 runs) — a different
task set, harness and protocol, so the number below is not comparable to it or to Terminus 2 leaderboard
entries. The model runs in its default thinking mode (`enable_thinking=true`, the only switch — no effort
levels), sampled from the checkpoint's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20; the
card's presence_penalty=1.5 recommendation is not in `generation_config.json`, so vLLM's default 0.0 applies).
Checkpoint: the original BF16 weights, revision `345d467b` (Hub main at run time, served from the local
HF-cache snapshot). The recipe's Rust frontend (`VLLM_USE_RUST_FRONTEND=1`) is not part of the pip wheel this
serve uses; the Python frontend serves the same parsers.

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here
  (one TP=8 replica so each sample's prefix cache stays on one replica, `--language-model-only`
  for the text-only workload, qwen3_coder tool + qwen3 reasoning parsers, thinking default), taken
  from the official recipe (H100, features text_only, tool_calling, reasoning).
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here
  (task and dataset pin, epochs, sampling params, thinking per request, per-turn max tokens, time
  limit, concurrency).
- `server_requirements.txt` / `client_requirements.txt` — `pip freeze` of the vLLM and Inspect
  venvs that produced the results below, with the host (GPUs, driver, CUDA, Python) in the header.
- `local_orchestrator.sh` — runs everything in your local dev environment: activates the venvs,
  sets GPUs (all 8, TP=8 DP=1, port 8000), the pinned checkpoint path and the Docker socket,
  starts `serve.sh` in the background, runs `run_eval.sh`, tears down.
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
# server: vllm 0.36.0 (the recipe's minimum is 0.17.0)
uv venv /data/kylesayrs/venvs/vllm-0.36 --python 3.12 && source /data/kylesayrs/venvs/vllm-0.36/bin/activate
uv pip install -r server_requirements.txt --torch-backend auto
# client: Inspect + inspect_harbor
uv venv /data/kylesayrs/venvs/inspect-harbor --python 3.12 && source /data/kylesayrs/venvs/inspect-harbor/bin/activate
uv pip install -r client_requirements.txt   # or: uv pip install "inspect-harbor==1.0.0" httpx2 && uv pip install "openai==3.14.0"
```

Docker with the compose plugin (v2.x or later) and buildx >= 0.17 is required. The results below were
produced with a rootless Docker 29 daemon (containerd image store on the host's big local disk, 512
network pools, runc with `NoNewKeyring`); `local_orchestrator.sh` points `DOCKER_HOST` at its socket.
Harbor downloads the 89 task definitions into `~/.cache/inspect_harbor/tasks/hub/terminal-bench/`
and pulls one prebuilt image per task from Docker Hub (~40 GB). Docker Hub's anonymous pull limit
is per IP and this host shares it with other tenants; the run that produced these results
pre-pulled all 89 images through `mirror.gcr.io` and retagged them under their `docker.io` names
(`docker pull mirror.gcr.io/<repo>:<tag> && docker tag mirror.gcr.io/<repo>:<tag> <repo>:<tag>`).
Later runs reuse the local images.

`local_orchestrator.sh` serves the checkpoint from the pinned HF-cache snapshot (`MODEL_PATH`).

### Run the eval

```bash
./local_orchestrator.sh --limit 2     # smoke test first; read the samples
./local_orchestrator.sh               # full run
inspect view --log-dir ./logs         # browse samples
```

## Results

With model generation config:

`temperature=1.0, top_p=0.95, top_k=20 (server default from generation_config.json; Inspect's vllm provider does not forward top_k), extra_body.chat_template_kwargs.enable_thinking=true (the model has no reasoning-effort levels), max_tokens=65536 (per turn), max_connections=45, max_sandboxes=45, time_limit=7200s, client_timeout=7200, override_cpus=0, TP=8 DP=1, epochs=1`

the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy (pass@1, all 89 samples count; errors and unscored are 0) | 0.404 (36 of 89) |
| stderr (binomial) | 0.052 |
| samples | 89 (1 epoch) |
| sample errors | 0 |
| time-limit hits (7200 s) | 0 |
| per-turn `max_tokens` truncations | 4 |
| context compactions | 1 |
| samples ending without `submit()` | 18 |
| samples that fetched their own task files from a public benchmark repo | 0 |

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 2,107,472 | 36,975 | 18,975 |
| median | 692,725 | 22,295 | 5,839 |
| p99 | 15,694,525 | 132,218 | — |
| max | 18,938,993 | 140,622 | 131,072 |

Input tokens are cumulative over agent turns (the ReAct loop resends the full history every turn),
not peak context; output is likewise cumulative (the per-turn cap is 65536, and only 4 turns hit it).
Reasoning tokens are a subset of output tokens. Agent turns per sample: median 33, mean 47, max 180.
Wall time per sample: median 1,388 s, mean 2,955 s, max 7,239 s; the full run took about 3.2 h on
all 8 GPUs (one TP=8 replica, 45 concurrent samples).

Failed tasks (53): adaptive-rejection-sampler, bn-fit-modify, break-filter-js-from-html,
build-cython-ext, build-pov-ray, cancel-async-tasks, chess-best-move, circuit-fibsqrt,
compile-compcert, configure-git-webserver, db-wal-recovery, dna-assembly, dna-insert,
extract-moves-from-video, feal-differential-cryptanalysis, feal-linear-cryptanalysis,
filter-js-from-html, gcode-to-text, git-multibranch, gpt2-codegolf, headless-terminal,
install-windows-3.11, kv-store-grpc, largest-eigenval, llm-inference-batching-scheduler,
mailman, make-doom-for-mips, make-mips-interpreter, model-extraction-relu-logits,
mteb-leaderboard, mteb-retrieve, overfull-hbox, path-tracing, path-tracing-reverse,
polyglot-c-py, polyglot-rust-c, protein-assembly, qemu-alpine-ssh, qemu-startup, query-optimize,
raman-fitting, regex-chess, reshard-c4-data, rstan-to-pystan, sanitize-git-repo,
schemelike-metacircular-eval, sqlite-db-truncate, torch-pipeline-parallelism,
torch-tensor-parallelism, train-fasttext, video-processing, winning-avg-corewars,
write-compressor.

**Audit (repo §11).** All tool calls of all 89 samples were scanned for network fetches, upstream
repo access and the benchmark's canary GUID. No sample obtained its own task's files, the project's
upstream work, or a newer release of the project under test. The flagged network activity is benign:
`git clone`/`pip install` of the dependencies the tasks ask for (pyknotid, caffe, CompCert, mteb,
MobileSAM), `curl`/`wget` against `localhost` services the agents themselves started, and
`git log --all` on the task's own repository (two tasks are about recovering material from git
history). The canary GUID appears only in files the tasks ship inside their own containers
(working files and one task's deliberately visible scripts), available to every model equally.

## Patches for upstream

No dataset patch is needed. Known issues in the tooling, documented here for a future run: (1) Inspect 0.3.273's
`vllm` provider learns the served context window (262,144) from the server's `/v1/models` on a sample's first model
call, but the ReAct agent's compaction resolves its threshold (90% of the window) at sample start, so samples that
start before the first call fall back to Inspect's 128,000 default. Pinning the window needs `set_model_info()` in
Python (no CLI option), or an Inspect fix that resolves the threshold after registration. (2) The tasks have public
network by design (several verifiers `apt-get install` at test time), and nothing stops an agent from fetching the
task's own files, including its reference solution, from the public `harbor-framework/terminal-bench-2-1` repository
or mirrors; such samples are flagged in Results. (3) Docker Hub's anonymous pull limit is per IP; on a shared host,
pre-pull the task images through a mirror before the run (see Setup).
