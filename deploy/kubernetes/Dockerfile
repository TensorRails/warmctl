# The warmctl runtime image: the vLLM image a snapshot's engine ran in,
# with warmctl, its vLLM extension, NVIDIA's cuInterpose, DMTCP and tini on
# top.
# Nothing of the base changes, so every file the restored processes map is
# where the donor had it. The command is the one a host runs; the marker
# /opt/warmctl/RUNTIME makes `up` restore in place (docs/kubernetes.md):
#
#   tini -- warmctl up NAME|DIR
#
# Build from the repository root (make pod-image):
#
#   docker build -f deploy/kubernetes/Dockerfile --build-context cuinterpose=bin/cuinterpose .
#
# BASE must be the snapshot's image, manifest.json's launch.image; the
# restore refuses a snapshot taken in another one. BASE_REF is what the
# marker records as the base when BASE is a local name (the CPU test).
ARG BASE=registry.warmctl.io/warmctl/vllm-openai:v0.36.0-cu13compat620@sha256:1f5fbcbf7edc67242c4be9f5824adcfc4eebaa5bdb1bfc9c8a3c9f41a68437d5
ARG GO_IMAGE=golang:1.26-bookworm@sha256:23ce71337b726608afb1bc00986e630a05034a87a87ea1fc2cd1ae5cf33387eb

FROM ${GO_IMAGE} AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
ARG VERSION=dev
RUN CGO_ENABLED=0 GOOS=linux GOARCH=amd64 \
    go build -trimpath -ldflags "-X main.version=${VERSION}" -o /out/warmctl ./cmd/warmctl

# The same released DMTCP+fdkeep bytes carried by the CLI archive. The package
# requires Debian 12-compatible glibc/libstdc++; execute it during the build
# so an incompatible BASE fails here. No fork compilation during image build.
FROM ${BASE} AS dmtcp
COPY scripts/fetch-dmtcp.sh /src/scripts/fetch-dmtcp.sh
COPY internal/dmtcp/VERSION internal/dmtcp/SHA256SUMS /src/internal/dmtcp/
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl libstdc++6 libatomic1 \
    && sh /src/scripts/fetch-dmtcp.sh amd64 /opt/warmctl/dmtcp \
    && /opt/warmctl/dmtcp/bin/dmtcp_launch --version

# cuInterpose's build (make cuinterpose), passed as a named build context;
# empty without one. A restore runs the snapshot's own copy, so only a bake
# in a pod would need it.
FROM scratch AS cuinterpose

FROM ${BASE}
# The native DMTCP package also works with minimal Debian/Ubuntu test bases.
# --no-upgrade keeps an existing runtime's C++ library unchanged.
RUN apt-get update && apt-get install -y --no-install-recommends --no-upgrade libstdc++6 libatomic1 \
    && rm -rf /var/lib/apt/lists/*
ARG BASE
ARG BASE_REF=${BASE}
ARG VERSION=dev
# PID 1: reaps the restored engine, which CRIU leaves to it.
ADD --chmod=0755 --checksum=sha256:c5b0666b4cb676901f90dfcb37106783c5fe2077b04590973b885950611b30ee \
    https://github.com/krallin/tini/releases/download/v0.19.0/tini-static-amd64 /usr/local/bin/tini
COPY --from=build /out/warmctl /usr/local/bin/warmctl
# cuinterpose/ next to warmctl, where a release keeps it.
COPY --from=cuinterpose / /usr/local/bin/cuinterpose/
COPY --from=dmtcp /opt/warmctl/dmtcp /opt/warmctl/dmtcp
ENV PATH=/opt/warmctl/dmtcp/bin:${PATH}
# The extension for engines started from this image; a restore mounts the
# snapshot's own copy over it.
COPY python/warmctl_vllm /opt/warmctl/adapter/warmctl_vllm
# Its vLLM plugin entry point (warmctl_vllm.plugin), as warmctl places it.
COPY python/warmctl_vllm-2.0.0a0.dist-info /opt/warmctl/adapter/warmctl_vllm-2.0.0a0.dist-info
# Mount points of a read-only root: the restore bind-mounts the snapshot's
# cuInterpose build at /opt/warmctl/ipc, the pod mounts its volumes on the
# others. /tmp starts empty: the base leaves its build files there, and an
# in-place run claims /tmp only empty or as an earlier run left it. libuuid
# keeps its clock file open once the engine calls uuid1(); the file is made in
# the donor's container and a receiver has none, so DMTCP cannot open it again.
# Without the directory libuuid keeps the clock in memory. Last, the marker:
# this is the runtime image, built FROM BASE_REF.
RUN mkdir -p /opt/warmctl/ipc /workspace /run/warmctl /var/lib/warmctl \
    && rm -rf /tmp/* /tmp/.[!.]* /var/lib/libuuid \
    && printf 'warmctl=%s\nbase=%s\n' "${VERSION}" "${BASE_REF}" > /opt/warmctl/RUNTIME
ENTRYPOINT ["/usr/local/bin/tini", "--", "/usr/local/bin/warmctl"]
CMD ["up"]
