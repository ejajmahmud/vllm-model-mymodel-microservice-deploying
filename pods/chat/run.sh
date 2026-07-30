podman run --runtime nvidia --gpus all \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -p 8000:8000 \
    --env "HF_TOKEN=${HF_TOKEN}" \
    --security-opt label=disable \
    docker.io/vllm/vllm-openai --model google/gemma-3-12b-it