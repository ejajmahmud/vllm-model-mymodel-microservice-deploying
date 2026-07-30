# MyModel Deployment Artifacts

### Reference Projects

- [vLLM+CUDA+Gemma3 Docker Container](https://github.com/anastasiosyal/google-gemma3-inference-server)

### Relevant Container Images

#### General

#### GPU-Enabled

##### Nvidia CUDA: `nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04`
- CUDNN Variant: `nvcr.io/nvidia/cuda:13.0.2-cudnn-devel-ubuntu24.04`

#### vLLM

##### First-Party vLLM: `docker.io/vllm/vllm-openai:latest`
- [Documentation](https://github.com/vllm-project/vllm/blob/main/docs/deployment/docker.md)

##### NVidia's vLLM: `nvcr.io/nvidia/vllm:25.11-py3`
- [NGC Hub Entry](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/vllm), ~~Dockerfile source~~
- **Versions:**
  - **OS:** Ubuntu 24.04
  - **CUDA:** 13.0.2
  - **Python:** 3.12
- **Compatibility:**
  - **Podman:** TBD
  - **Platform:** Linux x86_64
