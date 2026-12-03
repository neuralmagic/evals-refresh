# Qwen/Qwen3.8-27B — GPQA-Diamond quantization screen

| | |
|---|---|
| Task | `inspect_evals/gpqa_diamond` (198 questions, 4 choices) |
| Category | knowledge-and-reasoning (subclass: science-reasoning) |
| Exec tier | `none` — no Docker, no sandbox, no tools |
| vLLM recipe | https://recipes.vllm.ai/Qwen/Qwen3.8-27B |

This is a quick comparison protocol for layer-selection probes, not a reproduction of the model card's GPQA score. It uses one pass, thinking disabled, and sampling from `generation_config.json` (`temperature=1.0`, `top_p=0.95`, `top_k=20`). The model card reports GPQA Diamond 89.2 but does not specify this no-thinking Inspect protocol, so the figures are not directly comparable. The task keeps the dataset and fixed answer-choice shuffle from `inspect_evals/gpqa_diamond` unchanged.

## Files

- `serve.sh` — official Qwen vLLM recipe flags plus the runtime KV-cache dtype. The base model defaults to revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`; override `MODEL_REVISION` to test another pinned snapshot. Set `KV_CACHE_DTYPE=auto` for the ordinary-KV control and `KV_CACHE_DTYPE=fp8_per_token_head` for the dynamic-FP8 probe.
- `run_eval.sh` — the fixed GPQA screen: 198 questions, one epoch, thinking disabled, non-thinking sampling, and Inspect result logging.
- `local_orchestrator.sh` — host-specific environment and GPU glue. Set `MODEL` to a candidate checkpoint path before running; each model/KV run gets a separate log subdirectory. Set `LOG_TAG` when two candidates share a basename.
- `server_requirements.txt` / `client_requirements.txt` — starter dependencies only; they are not freezes because this task has not been run.

## Run

Install a vLLM build whose `--kv-cache-dtype` supports `fp8_per_token_head`, and create an Inspect client environment with `inspect-ai`, the Neural Magic `inspect_evals` fork, and `openai`. Set `VLLM_VENV` and `INSPECT_VENV` to those environments in `local_orchestrator.sh` or the shell. After creating the two virtual environments, install the starter dependencies with `pip install -r server_requirements.txt` and `pip install -r client_requirements.txt`, then install the task source with `pip install git+https://github.com/neuralmagic/inspect_evals.git`.

```bash
python3 -m venv ~/.venvs/vllm && source ~/.venvs/vllm/bin/activate
pip install -r server_requirements.txt
deactivate
python3 -m venv ~/.venvs/inspect && source ~/.venvs/inspect/bin/activate
pip install -r client_requirements.txt
pip install git+https://github.com/neuralmagic/inspect_evals.git
```

Export `HF_TOKEN` locally after accepting the gated `Idavidrein/gpqa` dataset terms. Do not add the token to this repository.

Run the unquantized ordinary-KV control, then its dynamic-FP8-KV control, then each quantized candidate with dynamic FP8 KV. Use the same model revision, GPU topology, task settings, and serving environment for every run. Keep each run's Inspect `.eval` file and logs in its own subdirectory; do not use `EPOCHS` other than 1 for this screen.

```bash
./local_orchestrator.sh --limit 5 # Smoke test; inspect the samples before the full screen.
MODEL=Qwen/Qwen3.8-27B KV_CACHE_DTYPE=auto ./local_orchestrator.sh
MODEL=Qwen/Qwen3.8-27B KV_CACHE_DTYPE=fp8_per_token_head ./local_orchestrator.sh
MODEL=/path/to/candidate KV_CACHE_DTYPE=fp8_per_token_head ./local_orchestrator.sh
```

## Results

| metric | value |
|---|---|
| status | Not run; the live Qwen evaluation was deferred |
| accuracy | Pending |
| sample errors / truncated outputs | Pending |

## Patches for upstream

None.
