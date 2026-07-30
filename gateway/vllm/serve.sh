#!/usr/bin/env bash
# Run vLLM on the 4090 via `podman run` (no compose). Equivalent to compose.yaml,
# handy for one-off launches. It consumes the same committed config.env profile
# as Compose; run it through ../ppx when secrets are needed.
set -euo pipefail
dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$dir"

# shellcheck disable=SC1091
set -a
. "$dir/config.env"
set +a

: "${LOCAL_VLLM_TOKEN:=local-vllm-key}"

exec podman run --rm -it \
  --name vllm-local \
  --device nvidia.com/gpu=0 \
  --security-opt label=disable \
  --ipc host \
  -p 8000:8000 \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  -e VLLM_ALLOW_RUNTIME_LORA_UPDATING="${VLLM_LORA_HOT_SWAP}" \
  -v "${HF_HOME}:/root/.cache/huggingface" \
  docker.io/vllm/vllm-openai:v0.11.2 \
    --model="${VLLM_MODEL}" \
    --served-model-name=local-coder \
    --api-key="${LOCAL_VLLM_TOKEN}" \
    --max-model-len="${VLLM_MAX_LEN}" \
    --gpu-memory-utilization="${VLLM_GPU_UTIL}" \
    --max-num-seqs="${VLLM_MAX_NUM_SEQS}" \
    --enable-auto-tool-choice \
    --tool-call-parser="${VLLM_TOOL_PARSER}" \
    --enable-lora \
    --max-loras="${VLLM_MAX_LORAS}" \
    --max-lora-rank="${VLLM_MAX_LORA_RANK}" \
    --host=0.0.0.0 \
    --port=8000
