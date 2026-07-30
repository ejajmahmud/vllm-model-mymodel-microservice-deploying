# pods/tune — standalone QLoRA training environment

A model-agnostic, standalone QLoRA environment.
A deliberately separate uv project: unsloth's tight torch/transformers pins are unsatisfiable when co-resolved with `my-model`'s vllm dependency under the repo's `exclude-newer` guard, so this pod owns its own lock.
The pure, unit-tested halves (config, dataset schema, prechecks) live in `mymodel/tune/` and are imported across the boundary by `train.py`'s explicit `sys.path` bootstrap.

## Use

```bash
task tune:sync    # resolve this pod's environment (first run downloads torch — big)
task tune:smoke   # 5-step QLoRA on Qwen3-0.6B with a synthetic dataset: proves the loop
task tune:train -- --config runs/my-run.json
```

Real runs on this box should carry a memory scope (house `salt` memory-guard rule):

```bash
systemd-run --user --scope -p MemoryMax=40G task tune:train -- --config runs/my-run.json
```

The precheck refuses to start while the GPU or RAM is busy (thresholds in `mymodel/tune/precheck.py`); `--skip-precheck` is for cloud/burst runs only.

## Dataset

Every run config must name its exact `base_model`; there is no campaign-wide default.
Its `dataset_path` points at a teacher-trace JSONL produced by `critic export-traces` (corpus repo) — one line per teacher LM call: `{"messages": [...], "completion": "...", "meta": {...}}`.
The exporter only ever writes train-split examples; the frozen holdout stays unseen for `critic eval`.

## Serving the adapter

Write adapters under `${HF_HOME:-~/local/models}/loras/<adapter>` (the `TuneConfig.output_dir` default) — that path rides the HF-cache bind mount into the local vLLM container.
Start vLLM with the student base and LoRA enabled, then hot-load:

```bash
VLLM_MODEL=org/exact-base-checkpoint VLLM_TOOL_PARSER=hermes task vllm:up
curl -s http://localhost:8000/v1/load_lora_adapter \
  -H "Authorization: Bearer $LOCAL_VLLM_TOKEN" -H 'Content-Type: application/json' \
  -d '{"lora_name": "example-adapter", "lora_path": "/root/.cache/huggingface/loras/example-adapter"}'
```

Requests then select the adapter by `"model": "example-adapter"`.
Adding any gateway alias is a separate, human-release-gated change under `policies/versioning.md`.
