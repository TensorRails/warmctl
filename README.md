<p align="center">
  <a href="https://warmctl.io/"><img src="docs/assets/banner.svg" width="100%" alt="warmctl: warm up once, serve in seconds. GLM-5.3-Flash on 8×H100: vLLM cold start 650 s, warmctl 37 s."></a>
</p>

<p align="center">
  <a href="https://github.com/TensorRails/warmctl/releases"><img alt="latest release" src="https://img.shields.io/github/v/release/TensorRails/warmctl?include_prereleases&sort=semver&label=release&color=ededed&style=flat-square&labelColor=0a0a0a"></a>
  <a href="https://github.com/TensorRails/warmctl/actions/workflows/ci.yml"><img alt="ci" src="https://img.shields.io/github/actions/workflow/status/TensorRails/warmctl/ci.yml?branch=main&label=ci&style=flat-square&labelColor=0a0a0a"></a>
  <a href="LICENSE"><img alt="license Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-ededed?style=flat-square&labelColor=0a0a0a"></a>
  <img alt="engine vLLM" src="https://img.shields.io/badge/engine-vLLM-7aa7d9?style=flat-square&labelColor=0a0a0a">
  <img alt="GPUs H100, H200, B200, B300, L40S, RTX PRO 6000" src="https://img.shields.io/badge/GPUs-H100%20%C2%B7%20H200%20%C2%B7%20B200%20%C2%B7%20B300%20%C2%B7%20L40S%20%C2%B7%20RTX%20PRO%206000-6dbb9a?style=flat-square&labelColor=0a0a0a">
</p>

[warmctl](https://warmctl.io/) is GPU checkpoint/restore for vLLM. It snapshots a warmed-up engine
and restores it in seconds on any host with the same GPUs and NVIDIA driver
branch, so a new replica skips weight loading, torch.compile, kernel
autotuning and CUDA graph capture. GLM-5.3-Flash on 8×H100: vLLM cold start
650 s, `warmctl up` 37 s, then stock serving speed. That makes scale to zero,
fast autoscaling and spot GPU replacement practical for large models.

[Official website](https://warmctl.io/) · [Docs](https://warmctl.io/docs/) ·
[Catalog](https://warmctl.io/catalog/) ·
[Blog](https://warmctl.io/blog/) · [Status and limits](#status-and-limits) ·
[Alternatives](https://warmctl.io/docs/explanation/alternatives/)

<p align="center">
  <img src="docs/assets/build-scale.svg" width="100%" alt="vLLM and GLM-5.3-Flash warm up once on 8×H100 (650 s cold start), warmctl build snapshots them into an OCI image, warmctl up restores it on as many matching hosts as you need, each serving in 37 s">
</p>

## Quickstart

Linux GPU host, Docker with the NVIDIA runtime, root:

```bash
curl -fsSL https://warmctl.io/install.sh | sh  # newest release in /opt/warmctl
sysctl -w kernel.io_uring_disabled=2           # CRIU cannot dump io_uring
warmctl doctor                                 # check the host and its GPUs
warmctl catalog                                # models this host can restore
warmctl up qwen3-8b --listen 0.0.0.0:8000      # pull, restore, serve
```

The [public catalog](https://warmctl.io/catalog/) has 14 models, most of
them on H100 and H200. Any other model vLLM serves with sleep mode, build
yourself ([tutorial](https://warmctl.io/docs/tutorials/build-your-own/)):

```bash
warmctl build /models/my-llama --output /snaps/my-llama      # flags of vllm serve go after --
warmctl push /snaps/my-llama ghcr.io/you/my-llama
warmctl up ghcr.io/you/my-llama
```

## Demo: GLM-5.3-Flash on 8×H200

<p align="center">
  <a href="https://warmctl.io/#demo"><img src="docs/assets/glm53-8xh200.gif" width="100%" alt="Terminal recording: the page cache is dropped, warmctl up restores the 380 GiB GLM-5.3-Flash snapshot on 8×H200 from a shared file system, serves after 40.0 s and answers a question"></a>
</p>

A cold `warmctl up`: the 380 GiB snapshot is on a shared file system, nothing of
it is in memory, and the engine serves after **40 s**. On the same kind of
machine vLLM needed ~850 s to get ready while we built the snapshot. `warmctl up`
plays in real time; only the wait for the page cache to drop is cut. [Watch it with a pause
button](https://warmctl.io/#demo), or play
[the recording](docs/demo/glm53-8xh200.cast) with `asciinema play`.

## Measured

`warmctl up` to serving, snapshot in page cache, against a vLLM cold start
(weights on local disk, empty compile caches).

| Model | GPUs | Image | warmctl up | vLLM cold start |
|---|---|---|---|---|
| GLM-5.3-Flash | 8×H100 | 404 GiB | **37 s** | 650 s |
| DeepSeek-V4.1-Flash | 8×H100 | 678 GiB | **78 s** | 357 s |
| DeepSeek-V4.1-Flash-1017 | 8×B300 | 729 GiB | **76 s** | ~1026 s |
| DeepSeek-V4.1-Flash-1017, DEP8 | 8×B200 | 809 GiB | **84 s** | 1077 s |
| DeepSeek-V4.1-Flash-1017, DEP8 | 8×B300 | 851 GiB | **88 s** | 930 s |
| gpt-oss-120b | 1×B200 | 78 GiB | **13 s** | 351 s |
| Gemma 4 26B-A4B | 1×B200 | 60 GiB | **12 s** | ~330 s |
| Qwen3-32B | 1×B200 | 72 GiB | **13 s** | ~300 s |
| Qwen3.6-35B-A3B | 1×B200 | 46 GiB | **10 s** | ~240 s |
| Qwen3-8B | 1×H100 | 23 GiB | **9 s** | ~80 s |

~ is the time to a ready engine while building the snapshot; where we
measured both, a plain cold start was 1–24% shorter. On B200, GLM-5.3-Flash
restores in 44 s (8×B200) and DeepSeek-V4.1-Flash in 73 s (4×B200).
The [catalog](https://warmctl.io/catalog/) lists the models and platforms you can
pull. Not every row above is published; build the others from their profiles.

GLM-5.3-Flash on 8×H100 by phase, from page cache and from a cold network
file share (about 10 GB/s):

| Phase | Page cache | File share, cold |
|---|---|---|
| CRIU restores the process tree | 8.1 s | 15.3 s |
| GPU state restored | 10.5 s | 13.3 s |
| Weights reloaded (320 GiB) | 12.3 s | 19.3 s |
| **Serving** | **37.3 s** | **56.8 s** |

Restored engines serve at stock vLLM speed or faster (GLM-5.3-Flash: 100–136% of stock throughput).

## How it works

`build` starts vLLM in a container, warms it over every shape in the profile
and checkpoints the processes (CRIU), the GPUs (cuda-checkpoint) and the
weights. `push` stores the snapshot as an OCI artifact, one per platform.
`up` checks the host, restores everything at the same GPU addresses, runs a
canary against the original engine and opens an OpenAI-compatible API.
Multi-GPU engines keep NCCL and symmetric memory through NVIDIA cuInterpose.

Details: [how a restore works](https://warmctl.io/docs/explanation/how-it-works/),
[architecture](docs/architecture.md),
[shared GPU memory](docs/interpose.md),
[registries and caches](docs/distribution.md),
[the web console](docs/ui.md), `warmctl ui`, and the page of one run, `up --web-ui`.

## Status and limits

warmctl is in beta: releases are GitHub pre-releases, and every user-facing
change is in the [CHANGELOG](CHANGELOG.md). Each restore is checked before it
serves: the host must match the snapshot before anything is downloaded, every
file carries its SHA-256, every weights allocation is compared by a GPU
fingerprint, and a canary prompt must get the original engine's answer
(bitwise for large models).

| Works today | Not yet |
|---|---|
| vLLM | SGLang, TensorRT-LLM, TGI, LMDeploy (planned) |
| 1 to 8 GPUs on one node, tensor and expert parallel | Engines that span several nodes |
| H100, H200, B200, B300, L40S, RTX PRO 6000 | Another GPU model or count, or another driver branch: build a snapshot for that platform |
| Docker hosts, Kubernetes, KServe | GPUs in confidential-computing mode (cuda-checkpoint does not support it) |
| Any OCI registry, or a shared file system | |
| AMD Instinct MI350X, one GPU per engine, in an unprivileged container (preview, [docs/amd.md](docs/amd.md)) | AMD tensor parallel, other AMD generations |

## Kubernetes

The warmctl runtime image, `registry.warmctl.io/warmctl/runtime:latest`
(anonymous pull; pin a release tag such as `:v2.0.0-beta.25` for a cluster
that must not change under you), is vLLM v0.36.0 with warmctl on top
(`make pod-image` builds it). Models with no snapshot for that vLLM yet need
`:v2.0.0-beta.23` ([docs/kubernetes.md](docs/kubernetes.md#the-image)).
In a privileged pod it runs the same `warmctl up NAME` and restores in place,
with readiness on `/health`:

```bash
kubectl apply -f deploy/kubernetes/warmctl.yaml
```

[deploy/kubernetes](deploy/kubernetes) also holds node preparation, a KEDA
autoscaler and a KServe LLMInferenceService preset; details in [docs/kubernetes.md](docs/kubernetes.md).
Tutorials: [Kubernetes](https://warmctl.io/docs/tutorials/kubernetes/),
[KServe](https://warmctl.io/docs/tutorials/kserve/). Measured on GPU clusters:
GLM-5.3-Flash on 8×H100 restores in 58 s from a shared file system
([post](https://warmctl.io/blog/boosting-dedicated-inference/)), and a new
KServe replica of Qwen3-8B on an L40S serves in 14 s
([post](https://warmctl.io/blog/kserve-llm-replicas-in-seconds/)).

## Profiles

A model directory needs no profile; `build --print-profile` writes one to keep in
git. A profile holds the settings of a model on a GPU:

```yaml
schema: warmctl.profile/v1
id: llama31-8b-tp1
model: {id: meta-llama/Llama-3.1-8B-Instruct, revision: 0e9e39f2}
parallel: {tp: 1}
hardware: [h100-80gb-sxm]
vllm: {max-model-len: 8192, kv-cache-memory-bytes: 21474836480}
```

`vllm:` takes any `vllm serve` flag; the rest comes from
`profiles/_defaults.yaml`.

## Requirements

Linux x86-64 with glibc, Docker with the NVIDIA runtime, root, driver 580+,
`kernel.io_uring_disabled=2`. A snapshot restores under any release of the
driver branch it was built on (580.x, 610.x). Proven on H100 SXM, H200, B200,
B300, L40S and RTX PRO 6000. `warmctl hardware` lists the GPU models warmctl knows and marks this
host's; another model is a row in a `hardware.yaml` next to your profiles
(`--profile-dir`).
Keep `warmctl`, `cuinterpose/` and the versioned `dmtcp/` directory from the
linux-amd64 archive side by side; the installer does this automatically.
Linux arm64 archives include DMTCP but no cuInterpose yet and are CPU-tested,
not GPU-qualified. The native DMTCP packages require Debian 12-compatible
glibc (>= 2.36), libstdc++ and libatomic (`libstdc++6` and `libatomic1` on
Debian/Ubuntu). macOS builds run the registry side: `catalog`,
`images`, `mirror`, `push`, `pull`. Source builds use `make build cuinterpose`;
see [DMTCP runtime installation and upgrades](docs/dmtcp.md).
Every release is signed and has build provenance
([verify](RELEASING.md#verify-the-cli-release)).

## Develop

`make test` · `make lint` · `make e2e-test` (CPU, Docker, root) ·
`make release` (the release archives as a local snapshot). Releases:
[RELEASING.md](RELEASING.md). GPU acceptance:
[docs/gpu-runbook.md](docs/gpu-runbook.md).

## License

Apache-2.0, including the bundled NVIDIA cuInterpose build ([NOTICE](NOTICE)).
