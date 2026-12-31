# syntax=docker/dockerfile:1
# vLLM v0.36.0 with NVIDIA's forward-compatible libcuda 620.70.10 (CUDA 13.5)
# in place of 595.58 (CUDA 13.2), which cannot restore a snapshot on other GPUs
# of an NVSwitch host (ai-dynamo/snapshot#1593). See README.md.
ARG BASE=vllm/vllm-openai:v0.36.0-x86_64-zstd@sha256:ae259fb265ab5d07f3f62e55ae36a589f0d2adc5e522b450ca62feadc5681717
FROM ${BASE} AS compat
ADD --checksum=sha256:d492fd9012688107c3593effaa07d62a4ab246158aaff67d1ef905a69eed342a \
    https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-compat-13-5_620.70.10-1ubuntu1_amd64.deb /tmp/compat.deb
RUN dpkg-deb -x /tmp/compat.deb /tmp/compat && test -e /tmp/compat/usr/local/cuda-13.5/compat/libcuda.so.620.70.10

FROM ${BASE}
RUN test -e /usr/local/cuda-13.2/compat/libcuda.so.1 && rm -rf /usr/local/cuda-13.2/compat
COPY --from=compat /tmp/compat/usr/local/cuda-13.5/compat/ /usr/local/cuda-13.2/compat/
# /usr/local/cuda is what the NVIDIA container runtime looks through.
RUN test "$(readlink -f /usr/local/cuda/compat/libcuda.so.1)" = /usr/local/cuda-13.2/compat/libcuda.so.620.70.10 \
    && python3 -c 'from importlib.metadata import version as v; assert v("vllm") == "0.36.0", v("vllm")'
LABEL io.warmctl.base="vllm/vllm-openai:v0.36.0-x86_64-zstd" io.warmctl.libcuda="620.70.10"
