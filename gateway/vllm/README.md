# Local vLLM on the RTX 4090

OpenAI-compatible server on `:8000`, fronted by the LiteLLM gateway as model `local-coder`.
Not started automatically — bring it up when you want local inference.

## Run

Driven from the gateway Taskfile (one directory up):

```bash
task vllm:up                  # config.env + secrets injected through ppx
task vllm:logs                # watch model download + load
task vllm:down                # stop
```

`config.env` is the one committed non-secret launch profile consumed by the Taskfile's Compose command and by `serve.sh`.
It pins the exact local Qwen3 4B snapshot, 56K context window, and concurrency settings proven on this host.
`../ppx` independently loads the gateway's `.env` coordinates and resolves its `.env.pp` secret references under the Proton Pass gateway agent.
It does not load an `.env.op` file.

The pinned snapshot already lives under `$HF_HOME`; subsequent launches reuse that cache.
The equivalent one-off launcher, from this directory, is:

```bash
../ppx ./serve.sh
```

## Model sizing on a 24GB 4090

vLLM auto-detects AWQ/GPTQ quantization from the model config, so no `--quantization` flag is needed.

| Model                                            | Fit         | Notes                                                                                                                                                                                                              |
| ------------------------------------------------ | ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `Qwen/Qwen3-4B-Instruct-2507` (deployed profile) | Proven      | Exact local snapshot at 56K context, `gpu-memory-utilization=0.85`, and `max-num-seqs=8`; ~20.9GB observed use including KV cache and sampler warm-up. 0.85 (not 0.90) because the 4090's display reserves ~2.5GB. |
| `Qwen/Qwen2.5-Coder-32B-Instruct-AWQ`            | Tight       | ~19GB weights @ 4-bit; a much smaller context is required on this card.                                                                                                                                            |
| `Qwen/Qwen2.5-Coder-14B-Instruct-AWQ`            | Comfortable | Room for 32k context; faster, lower quality than 32B.                                                                                                                                                              |
| fp16 7B–8B (e.g. Qwen2.5-Coder-7B-Instruct)      | Easy        | No quantization; good for quick tests.                                                                                                                                                                             |

Change the committed `config.env` profile deliberately when switching models; `VLLM_MODEL` and `VLLM_MAX_LEN` must describe the deployed checkpoint and context together.
`VLLM_MAX_NUM_SEQS=8` keeps sampler warm-up and concurrent-request state inside the 4090; it limits concurrency, never response length.

## Tool calling (critical for agents)

Agentic coding needs working function calls.
`--enable-auto-tool-choice` plus a parser matching the model family is already wired:

| Model family         | `VLLM_TOOL_PARSER` |
| -------------------- | ------------------ |
| Qwen (2.5 / 3 coder) | `hermes`           |
| Llama 3.x            | `llama3_json`      |
| Mistral              | `mistral`          |

If Droid tool use misbehaves with a local model, the parser/template is the first thing to check.

## Caveats

- 32B @ 4-bit leaves little KV-cache headroom; if you hit OOM, lower
  `VLLM_MAX_LEN`, `VLLM_MAX_NUM_SEQS`, or `VLLM_GPU_UTIL`.
- Some models (Llama, Gemma) are gated. Export `HF_TOKEN` before `task vllm:up`
  or add an audience-correct Proton Pass reference to `.env.pp`; never put the
  token in `config.env`.
- Image is pinned to `vllm-openai:v0.11.2` to match your existing chat pod; bump
  deliberately.
