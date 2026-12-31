# vLLM v0.36.0 with libcuda 620

`registry.warmctl.io/warmctl/vllm-openai:v0.36.0-cu13compat620`
(`sha256:1f5fbcbf7edc67242c4be9f5824adcfc4eebaa5bdb1bfc9c8a3c9f41a68437d5`) is the default
engine image and the base of the runtime image:
`vllm/vllm-openai:v0.36.0-x86_64-zstd` with one change. Its CUDA
forward-compatibility directory holds libcuda 620.70.10, from NVIDIA's
`cuda-compat-13-5` package, instead of 595.58. The NVIDIA container runtime
then loads 620 on a host with an r580 kernel driver.

With 595.58 a snapshot of 4 of a host's 8 B200 restores on its own GPUs only
(ai-dynamo/snapshot#1593); with 620.70.10 it restores on the others too.

The `runtime image` workflow builds and publishes it, keeping vLLM's zstd
layers as they are; it refuses a tag that exists:

```bash
gh workflow run runtime-image.yml --ref BRANCH -f cuda_base_tag=v0.36.0-cu13compat620
```
