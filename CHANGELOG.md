# Changelog

## v2.0.0-beta.32 — 2027-01-03

- `up NAME` restores while it downloads again, on a disk slower than the
  network too. Since beta.31 the pull kept such a disk busy from the start, and
  Docker, which syncs before it starts a container, waited for the end of the
  download. Now a snapshot that fits in memory (below the kernel's limit for
  unwritten data: 15% of the free memory by default) stays there until the engine
  is awake, and goes to disk then: `gpt-oss-20b` (21.7 GiB) on an RTX PRO 6000
  VM serves in 25–32 s instead of 40 s. Of larger snapshots nothing changes. A
  Ctrl-C soon after the start may find the snapshot not saved yet; the next `up`
  resumes it.
- The benchmark of the page of `up --web-ui` shows "–" instead of "–0" before its
  first run.

## v2.0.0-beta.31 — 2027-01-02

- `pull` onto NFS and virtiofs shares is up to 3.8× faster end to end:
  - `pull --output DIR` on a different file system than `/var/lib/warmctl`
    (without `--state-dir`) writes directly to `DIR`'s file system in a
    resumable `DIR.pull` staging directory, avoiding root-disk exhaustion,
    cross-device copies and leftover hidden blob stores, and cutting metadata
    RPCs in half. Such a pull does not use blobs that `/var/lib/warmctl`
    already holds; `--state-dir /var/lib/warmctl` still does.
  - Piece-assembled files on FUSE/virtiofs shares use `O_DIRECT` writes (when
    not streaming into `warmctl up`), and all pulls interleave pieces
    proportionally across files so large CRIU files bypass exclusive buffered
    inode locks (828 MB/s vs 184 MB/s on one file in Nebius `eu-south1`) and
    finish alongside weights instead of straggling at the tail. Real NFS mounts
    stay buffered in 4 MiB blocks to avoid per-RPC `FILE_SYNC` stalls.
  - Whole-file and bundled blob writes (`store.Write` / `WriteFile`) coalesce
    16 KiB TLS reads into pooled 4 MiB blocks, verify files under 4 MiB in
    memory before writing in one syscall with fd-based `fchmod`, and unpack
    small-file bundles concurrently across up to 32 writers.
  - Startup replaces thousands of sequential `stat` and `fallocate` calls with
    one directory scan, lazy parallel assembly setup, and parallel resume
    verification; `commit` claims and links blobs in parallel and flushes
    assembled files per file on network shares.
  - Default `pull` concurrency is now `128` (`push` stays `64`). On a Nebius
    RTX PRO 6000 (`eu-south1`, virtiofs share) from `registry.warmctl.io`:
    `gemma4-26b-a4b` (56.0 GiB) dropped from `65.7 s` (915 MB/s) in beta.30 to
    `17.2 s` (3,488 MB/s, `0.2 s` sync), and `glm53-flash` (376.3 GiB, 6,989
    files) pulled in `87.8 s` (4,600 MB/s end to end, `1.4 s` sync).

- `pull --output DIR` fails before the download, not after it, when `DIR` is in
  use.

## v2.0.0-beta.30 — 2027-01-02

- The benchmark of the web pages shows the right rate and progress while it runs for
  a model with speculative decoding. It took each chunk of an answer for one token,
  so GLM-5.3-Flash showed a third of its rate until a step ended.

## v2.0.0-beta.29 — 2027-01-02

- `warmctl ui` serves a web console of the host: serve snapshots and try them,
  build a Hugging Face model with one button, pull, push, verify and clean up, with
  charts of the engines and the GPUs. Its jobs and engines outlive it.
  See [docs/ui.md](docs/ui.md).
- `up --web-ui :8080` serves a page of that run: the start with its stages and
  log, then a chat, a quick benchmark, charts and the host's checks. Outside the
  loopback it asks for a token, which `up` prints to stderr.
- `up` shows how much of the snapshot it has read, and waits up to 15 s for GPUs
  that have not joined NVLink yet, as on a host that has just booted.
- The web console shows an `up` of another terminal as starting until its engine
  answers.
- `build` and `pull` take `hf://ORG/MODEL[@REVISION]`. `HF_TOKEN` or the host's `hf`
  login opens gated models.
- `build --push DESTINATION` pushes the snapshot once it is built.
- `pull` writes pieces in 4 MiB blocks, not the 16 KiB that TLS hands over. With its
  state on a shared file system it crawled: many small writes to one file wait for
  each other there.
- `gc --dry-run` says how much it would free, `verify` shows its progress, and
  `compress` lists its copy among the host's snapshots.

## v2.0.0-beta.28 — 2027-01-01

- `up` from a local disk with a cold page cache is a third faster: Gemma 4
  26B-A4B (56 GiB) on one RTX PRO 6000 and a 2 GiB/s disk is healthy in 29.9 s,
  was 43.6 s. The prefetch held up every other read of the disk. It now uses 4
  readers on a local disk (32 elsewhere, as before; `WARMCTL_PREFETCH_WORKERS`
  overrides), reads the `fs/` trees first, and through Docker starts before the
  receiver does.
- `gemma4-26b-a4b-rtx6000`: Gemma 4 26B-A4B on one RTX PRO 6000 with 64K context,
  text only. The public catalog has the snapshot.
- `up DIR` reads a snapshot on a virtiofs share directly when the share fills
  the page cache, instead of copying it to the local disk first. Gemma 4 26B-A4B
  (56 GiB) from a Nebius shared file system with a cold page cache is healthy in
  18 s, was 38 s. Other FUSE mounts are copied as before. A copy an earlier `up`
  left in `<state>/staged` is no longer used for such a share and can be removed.

## v2.0.0-beta.27 — 2027-01-01

- `warmctl catalog` shows one row per platform, the snapshot `up NAME` takes. A
  model with snapshots for two engine images was listed twice. It applies `up`'s
  checks too: in the runtime image, a snapshot of another base is no longer
  `ready`. `--all` lists every snapshot by its tag and says which one `up` takes.
- `up` prints how long the first completion took from its own request next to
  the time since the start, which includes the wait for a client:
  `first host-gateway token 18.6s after start, 0.08s after its request`.

## v2.0.0-beta.26 — 2027-01-01

- The public catalog drops `qwen36-35b-a3b`, `qwen36-27b`, `qwen3-30b-a3b` and
  `qwen3-32b`, and their snapshots are gone from the registry. Use
  `qwen4-35b-a3b` (H200, RTX PRO 6000) or `qwen38-27b` (H100, H200, L40S, RTX PRO
  6000); the profiles stay for `warmctl build`.
- `qwen4-35b-a3b-h200-tp1` and `qwen38-27b-h100-tp1`: profiles for
  Qwen4-35B-A3B FP8 on one H200 and Qwen3.8-27B FP8 on one H100.
- `qwen4-35b-a3b-rtx6000` and `gpt-oss-20b-rtx6000`: both models on one RTX PRO
  6000 with 128K context. `qwen38-27b-l40s-tp1`: Qwen3.8-27B FP8 on one L40S
  with 32K context.
- The public catalog adds `qwen35-4b`, `gemma4-e4b` and `qwen35-9b` on one L40S:
  64K context, text only. Their profiles are `*-l40s-tp1`.
- Profiles on the default image no longer pass `--mamba-cache-mode`, which vLLM
  v0.36.0 dropped: `build` of the Qwen3.6, Qwen3.8, Nemotron 3.5 and GLM-5.3
  Flash profiles failed with "unrecognized arguments".

## v2.0.0-beta.25 — 2027-01-01

- A model's repository holds snapshots for several engine images side by side.
  A push replaces only the snapshot of the same platform, driver, backend and
  image; its tag ends with the image's digest
  (`1xh100-80gb-sxm-580.196.07-1f5fbcbf`). In the runtime image `up NAME` takes the
  snapshot built in that image's base, through Docker the newest one. Runtime images
  up to v2.0.0-beta.24 take the first that fits the GPUs, which stays the older one.
- A snapshot built where the GPUs had an active NVLink fabric (HGX hosts with
  nvidia-fabricmanager) does not restore on a host without one, such as a
  single-GPU cloud VM: `wake_up` failed with "operation not supported". The
  manifest records the fabric now, `build` warns, `up` and `pull` refuse before
  the download, and the failure of an older snapshot says why.
- The runtime image's `latest` moves to vLLM v0.36.0. It restores the catalog's
  snapshots built on that vLLM; models that have only older ones, among them
  gpt-oss-120b, need `runtime:v2.0.0-beta.23`, which the Kubernetes examples now pin.

## v2.0.0-beta.24 — 2026-12-31

- cuInterpose is v0.4.1 (was v0.2.0-rc.2). From NVIDIA's changes: allocations
  that cannot be exported but that another GPU maps are restored, an export
  stays importable after its creator releases the memory (DeepGEMM does this),
  and an imported multicast object is no longer exported.
- CRIU snapshots carry their own cuInterpose and restore as before.
- Default NVIDIA engine image updated to vLLM v0.36.0, from
  registry.warmctl.io: `vllm/vllm-openai:v0.36.0-x86_64-zstd` (zstd layers, about
  7.6 GiB vs 9.60 GiB gzip) with NVIDIA's libcuda 620.70.10 (CUDA 13.5) instead
  of its 595.58. With 595.58 a snapshot of 4 of a host's 8 B200 did not restore
  on the other 4 (ai-dynamo/snapshot#1593). Snapshots
  built before keep the image they were built in, and `up` still uses it. The
  runtime image has the new base, so it refuses a snapshot built in the old
  one: restore that in the runtime image of its release, or bake it again.
- `warmctl build --image REF` overrides the engine image (pinned by digest)
  without writing a profile YAML. An in-place build refuses it: the engine runs
  in the container the build was started in.
- `warmctl_vllm` drops CPU backup tensors that vLLM >= 0.36 creates during
  `sleep(2)` for `weights` allocations holding non-Parameter buffers, keeping
  the checkpoint dump small and avoiding leaked pinned host memory after restore.
- TensorRails DMTCP `v5.0.0-warmctl.4`: a snapshot of vLLM v0.36.0 restores in the
  runtime image. The engine aborted there ("epollwait on fd 17 failed with 9"):
  DMTCP lost the epoll of a Go library in the image. From `v5.0.0-warmctl.3`,
  `fork()` no longer hangs when `pthread_atfork` handlers wait for other threads.
  Bake DMTCP snapshots again: they restore only with the DMTCP that made them.
- A snapshot records the CUDA version of its engine's libcuda. `up` refuses to
  move one older than CUDA 13.4 from a part of an NVSwitch host to other GPUs,
  and names the GPUs it does restore on, instead of failing late or at the first
  request.
- Profiles accept `all2all-backend: auto` (vLLM >= 0.36).
- A multi-GPU CRIU snapshot built with `--output` on another file system than
  `--state-dir` restores. Its cuInterpose libraries lost their read-only mode in
  the copy and CRIU refused them ("has bad mode"). To repair a snapshot built
  before: `chmod 444 SNAPSHOT/ipc/libcu*.so`.

## v2.0.0-beta.23 — 2026-12-31

- **`warmctl build MODEL_DIR` needs no profile.** vLLM takes the context length
  and the dtype from the model and gives the KV cache the memory the weights
  leave. Flags of `vllm serve` go after `--`, with a profile too:
  `warmctl build /models/my-llama -- --tensor-parallel-size 4`. Flags a snapshot
  cannot take, such as `--port` or `--api-key`, are refused with the reason.
- `build --print-profile` prints the profile as YAML, to edit and keep in git.
- A profile may be the argument: `warmctl build qwen3-8b-h100-tp1 --model-dir
  DIR`; `--profile` works as before. `--output` is optional, by default
  `<state>/snapshots/<profile id>`, and `build` ends with the `warmctl up` command
  that serves the snapshot.
- For a name that is no profile `build` lists those of the model for this host's
  GPU, and without `--model-dir` it gives the `hf download` command.
- `build` takes `--mode auto|host|in-place` as `up` does. In the warmctl runtime
  image it runs in place without `--in-place`.
- `build` through Docker refuses a model directory whose files link outside it,
  as in the Hugging Face cache: the container could not open them.
- When a model's context does not fit the GPU, `build` names the
  `--max-model-len` that does.
- `warmctl gc` no longer removes the blobs of a snapshot whose path has a
  space in it, and `warmctl images` lists such a snapshot.
- `warmctl build` without `--gpus` takes the first free GPUs of a model the
  profile lists, as many as it has ranks, as `up` does. It took every GPU of the
  host and failed where the profile needs fewer.
- `warmctl pull` writes its progress to stderr. stdout is the snapshot's
  directory alone, so `DIR=$(warmctl pull NAME)` works.
- `pull`, `push` and `mirror` take `--progress auto|plain|jsonl`.
- Without Docker `ps` and `down` say which instances they see and how one
  started with `--in-place` ends.
- A resumed pull counts what the earlier one left in the size it syncs to disk;
  it said `syncing 0.0 GiB` for a minute.
- Help leaves out `--test-cpu`, and `--cuda-execution` of `build`, which does
  nothing there. Both are still taken.

## v2.0.0-beta.22 — 2026-12-31

- `warmctl up` and `build` show the engine image being pulled: downloaded,
  then unpacked. On a slow disk that takes minutes, in which `up` said
  nothing. Syncing a pulled snapshot to disk, staging one from network
  storage and waiting for Docker to start the receiver show too.
- On a terminal, `up`, `build`, `pull`, `push` and `mirror` draw transfers in
  place at the bottom of the screen. Anywhere else, such as a pipe or a pod's
  log, they stay plain lines, now fewer: every 5 seconds for the first 30,
  then every 30, and at once when a new stage begins. `--progress auto` is the new
  default of `up` and `build`; `--progress plain` always writes lines.
- Without Docker `up` now points to `--in-place`, a new short form of
  `--mode in-place` for `up` and `pull`, instead of only to installing Docker.
- `warmctl CMD --help` says what the command does, how to call it and with
  what examples, and lists the flags most runs need first. It goes to stdout
  and exits with 0. `warmctl help CMD` and `warmctl --version` work, and a
  mistyped command gets a suggestion.
- Values no flag takes are refused before any work, such as `--canary bitwize`,
  which chose a laxer check in silence. So are a `--listen` address in use,
  which a restore through Docker found out only at its end, and a snapshot
  directory that is not there.
- Arguments a command does not take are refused, not ignored. Flags may stand
  anywhere among the arguments of every command. `warmctl images NAME` lists
  the tags of a model in the registry; it printed nothing.
- **Exit codes:** a command line warmctl cannot take exits with 2, as an unknown
  command did, not 1.
- An interrupted pull no longer hangs while the kernel writes the snapshot to a
  slow disk. It says that it syncs what it has for the next pull to resume, and
  a second Ctrl-C drops that and quits.
- The README builds Qwen3-8B with `qwen3-8b-h100-tp1` (32 K context), not a
  minimal profile of 2048 tokens.

## v2.0.0-beta.21 — 2026-12-31

- `warmctl doctor` checks the in-place mode where there is no Docker socket,
  such as in a RunPod pod, or with `--in-place`: bundled DMTCP, CUDA
  checkpointing, vLLM and the directories a run claims. `io_uring` and an
  unknown PID 1 only warn there, and Docker and its NVIDIA runtime are skipped.
  It prints which mode it checked and exits 0 when that mode can work.
  ([#90](https://github.com/TensorRails/warmctl/issues/90))
- `warmctl up` restores a DMTCP snapshot named by a reference (`NAME`,
  `oci://…` or `dir:…`) with warmctl's own DMTCP, or the one `--dmtcp-dir`
  names. It looked for `dmtcp_launch` on PATH and refused the snapshot.

## v2.0.0-beta.20 — 2026-12-31

- The public catalog lists 14 small and mid-size models, most of them for
  H100 and H200 on driver 580. Snapshots of GLM-5.3-Flash,
  DeepSeek-V4.1-Flash and its 1017 update, MiMo-V2.6-Flash, Ling-3.1-flash,
  Nemotron 3.5 Super and Qwen3.8-Flash-Next are no longer in
  registry.warmctl.io. Their profiles stay, so `warmctl build` still makes them.
- The Kubernetes and demo examples use gpt-oss-120b on two H100s, a snapshot
  the registry has. The demo has not been run on a cluster with this model yet.
- The Kubernetes runtime image builds again and ships the adapter's dist-info,
  so vLLM finds the warmctl plugin in engines started from the image.
- Go dependencies are updated.

## v2.0.0-beta.19 — 2026-11-17

warmctl can checkpoint a warmed vLLM engine and restore it on one AMD
Instinct MI350X in an unprivileged container. AMD support is in preview.
See [AMD setup, measurements and limits](docs/amd.md).

- On an AMD host, `build` discovers visible GPUs through KFD, verifies
  that the worker uses the selected GPU and checkpoints the process tree
  with DMTCP. Workers use libkfdreplay to save and restore GPU state.
  The ROCm runtime supports vLLM 0.29 with ROCm 10.1 and vLLM 0.33 with
  ROCm 10.0 wheels, including Qwen3.8-27B FP8.
- AMD snapshots use the `warmctl.snapshot/v2-rocm` schema. Older clients
  continue to select NVIDIA entries in mixed repositories. Restore checks
  the GPU vendor before pulling and checks external files before restarting
  DMTCP. Keep the original runtime for snapshots that reference older
  mapped libraries.
- Existing NVIDIA manifests round-trip unchanged. All 102 previously shipped
  profiles resolve identically. Newly baked snapshots record the updated
  adapter digest. An A40 restored an NVIDIA snapshot baked with beta.17.
- On MI350X, the Qwen3.8-27B FP8 release-candidate test reached its first
  correct answer in 9.71 s from a local restore. Sequential fixed prompts
  matched fresh starts. At concurrency eight, one of two restores differed
  from fresh starts on three of sixteen completions. Exact output
  reproducibility under batching is still open.

## v2.0.0-beta.18 — 2026-11-04

Snapshots carry fewer zero pages, and restores copy fewer.

- TensorRails DMTCP `v5.0.0-warmctl.2`: a checkpoint leaves out resident
  memory that holds only zeros, and restart readers share the large runs
  between them. Baked with warmctl and restored on one RTX 3090, Qwen3-0.6B's
  process images fell from 8,582 to 6,065 MiB and time to `/health` from
  4.6–5.1 s to 4.0–4.4 s, with the same answers. Pinned CUDA host memory
  already left its zeros out, so Qwen3.8-Flash-Next's CPU-side embedding
  table is unchanged. Bake new snapshots with this release; images restart
  under either DMTCP version.
- `up`'s stage copy (a snapshot on FUSE or stored with `--compress`) skips
  all-zero pages: the staged files keep holes there. More than half of a
  process image is zero pages (57% of GLM-5.3-Flash's CRIU images), and
  writing them took half of the stage. Staging those images into memory
  went from 3.96 to 7.23 GB/s from a compressed snapshot and to 8.48 GB/s
  from a raw one; weights, which have no zero pages, stage as before.

## v2.0.0-beta.17 — 2026-11-01

Large local DMTCP snapshots restore faster with huge pages and parallel
CPU-memory reads. On one H200, Qwen3.8-Flash-Next-NVFP4 reached health in
20.21–23.43 s across four runs (median 20.83 s, first streaming token
20.92 s), versus 77.36/82.14 s with the ordinary reader on the same host
and snapshot. These were local restores with hot file cache and sufficient
RAM, excluding provisioning and snapshot transfer; this is not a <=20 s SLA.

- `up` supplies restart-only huge-page advice and up to 16 parallel readers,
  bounded by Go's container-aware CPU budget. Explicit
  `DMTCP_RESTART_HUGEPAGES` and `DMTCP_RESTART_READERS` values override the
  defaults. Private mmap remains disabled by default because it shifted
  work into CUDA and worsened full recovery time.
- Linux archives now include the separately released TensorRails DMTCP
  `v5.0.0-warmctl.1` runtime and fdkeep plugin for amd64 and arm64. The
  runtime Dockerfile downloads the same packages with source-pinned SHA-256
  checksums, with no DMTCP compilation during the warmctl build. Packages
  require Debian 12-compatible glibc/libstdc++; macOS remains client-only.
- The CLI finds its versioned runtime beside its own executable, including
  custom install prefixes. The installer preserves runtime bytes and mtimes,
  retains older versions, and refuses to replace a different build at the
  same version. Bake new snapshots after upgrading; old snapshots still
  need their original libraries and paths.
- Release archives and the installer are tested natively on both Linux
  architectures before publication. ARM64 is CPU-tested; GPU serving and
  the parallel reader remain x86-64-only qualifications.
- All 20 GPU experiments matched weight fingerprints and passed streaming
  and tool-call tests; 640 short requests succeeded. The numerical canary
  remains unqualified: the donor already varied before checkpoint. Its
  tolerance is unchanged. See docs/dmtcp.md for the phase breakdown.

## v2.0.0-beta.16 — 2026-11-01

warmctl now runs where CRIU cannot: in containers without privileges, such
as RunPod Pods. A new dmtcp backend bakes and restores the engine in user
space. On RunPod, a new pod serves Qwen3-8B in 21 s where warm vLLM takes
83 s, and Qwen3.8-Flash-Next (180B, 4×RTX PRO 6000) in 21 s from the pod's
disk and 215 s from a network volume, where vLLM takes 11 to 12.5 minutes.
The backend is experimental; CRIU snapshots and the CRIU path are
unchanged.

Backends

- A dmtcp backend snapshots and restores engines in containers without
  privileges, where CRIU cannot run (#57): RunPod Pods and other
  container-only GPU clouds give Docker's default capabilities, seccomp and a
  read-only /proc/sys. DMTCP (TensorRails' fork, with eleven fixes) checkpoints
  the tree in user space, cuda-checkpoint the GPUs, and the rest of warmctl is
  unchanged. `build --in-place` runs it (CRIU in place is refused as not
  supported yet); the manifest records `process.backend`, index entries `io.warmctl.backend`,
  and DMTCP tags end in `-dmtcp`. CRIU snapshots and the CRIU path do not
  change. Verified on RunPod A40 and L40S Pods: one GPU, the mp executor,
  TP=2, and restores on another pod and host. See docs/dmtcp.md.
- The runtime image ships the fork and its fdkeep plugin in
  /opt/warmctl/dmtcp, which `--dmtcp-dir` and `--dmtcp-plugin` default to.
- Each DMTCP run starts its own coordinator on a free port and ends it, with
  every restarted process, when the run fails or ends.
- An in-place run holds a flock on the container's root directory: a second
  `up` or `build --in-place` in the same container is refused instead of
  taking over the first engine's /tmp, /dev/shm and /workspace.
- A DMTCP restore checks that the model is at the donor's path, where the
  restart reopens its files.
- `verify` checks a `--compress` directory: stored sizes, and with `--deep`
  the decoded files' digests.
- `warmctl compress SRC DST` writes a compressed copy of a built snapshot,
  as `build --compress` would have; SRC stays pushable.
- A DMTCP engine runs under cuInterpose with `ipc: auto` or `interpose`, so
  collectives that share memory through CUDA IPC (FlashInfer's PCIe
  all-reduce, custom all-reduce) survive the checkpoint at their addresses.
  It maps the runtime image's own build; fdkeep binds cuInterpose's control
  sockets again on restart. Two more fork fixes came with it: `$ORIGIN` in a
  dlopen path (cuInterpose loads its core that way) and `fcntl64`, without
  which an engine whose vLLM spawns its processes never finished its dump.
- DMTCP changes a socket's connection only with its fd table locked. A TP=2
  worker restarted under cuInterpose segfaulted in DMTCP's `setsockopt`
  wrapper once in about a dozen restores: the wrapper changed a connection
  another thread could delete. With the fix, 6 restores of 6 served in
  3.6–3.8 s.
- A DMTCP dump that writes no image 3 minutes after it began fails and says
  that a socket's drain did not end, instead of waiting out the 15-minute
  timeout (#62).
- An in-place run whose agent cannot end the engine no longer leaves vLLM and
  the DMTCP coordinator holding the GPUs: the agent gets time for its
  release, and the host ends a coordinator the agent left. A bake killed in
  warmup and an `up` killed during its CUDA step left the GPUs free.
- fdkeep logs what does not fit its tables instead of dropping it, and does
  not count DMTCP's own descriptors.
- An in-place bake takes the container's lock first, as `up` does, and a
  failed one keeps its engine log.

Restore

- `up` from a FUSE directory (a RunPod Global Volume, a MooseFS network
  volume) or from an encoded snapshot stages a local copy with 32 readers and
  restores while it copies: the process restore starts once its files are
  in. Qwen3-8B on a new pod, from a network volume: 35.9 → 28–30 s.
- Snapshots built by this version reload each weights part as it lands, during
  a stage or a registry pull, instead of after the last one
  (`launch.reload_waits`). Older snapshots wait for all weights, as before.
  The adapter waits for a part only while a stage or pull still brings it,
  so a part missing from a complete snapshot fails the reload at once;
  warmctl ends the reload when the stage or pull fails, and a stage fails
  when no range is copied for 5 minutes.
- Two `up`s of one snapshot on a host share its staged copy: the second waits
  for the first's copy instead of removing it. Two restores of one compressed
  Qwen3-8B at once both served in 13.0 s.
- A stage checks free space first: without room, a plain snapshot restores
  from where it is, and an encoded one fails at once with the numbers.
- `pull NAME` and `up NAME` take the index entry this host can restore with
  its backend: a pod without privileges takes a DMTCP snapshot, and a host
  that runs both takes CRIU's whatever the index's order. `pull` takes
  `--mode` as `up` does.
- The stage waits up to two minutes for files a Global Volume shows late
  (eventually consistent across pods).

Snapshots

- `build` copies between the GPUs of a PCIe host before the engine starts.
  Where the driver reports peer access but a copy does not finish (RunPod's
  2×L40S and 2×A40 hosts: ACS or an IOMMU between the GPUs), it turns vLLM's
  custom, FlashInfer and symmetric-memory all-reduce and NCCL P2P off for that
  engine and says so. With the peer path on, Qwen3-32B at TP=2 on such a host
  stalled at warmup, served 0.1–0.2 tokens/s, or faulted both GPUs until the
  pod was replaced. Hosts whose peer path works keep the profile's
  collectives; `up` does not probe.
- `build --compress` stores the process images and runtime trees as
  independent 32 MiB zstd frames, and BF16 weights in two byte planes, for
  snapshots restored from network storage; `up` decodes the frames on its
  workers while it stages. Qwen3-8B: 23.11 → 13.35 GiB (images 2.84×,
  weights 1.46×); first `up` from a RunPod network volume 20.2–22.9 s, where
  warm vLLM takes 83 s. `push` refuses an encoded directory; compressed
  registry blobs are #60.

Verified on 4×RTX PRO 6000 (Verda, driver 580.178.04)

- Each model baked and restored twice with each backend, DMTCP in a
  container with Docker's default privileges, restores on other GPUs than
  the bake's; weights fingerprints, canary and a quality probe each time:

  | Model | GPUs | CRIU up | DMTCP up |
  |---|---|---|---|
  | Qwen3-0.6B, cuInterpose | 2 | 3.7–4.1 s | 3.6–3.8 s |
  | Qwen3-0.6B, cuInterpose | 4 | 5.0–5.4 s | 5.2–5.3 s |
  | Qwen3-8B | 1 | 5.9 s | 5.3–5.8 s |
  | Qwen3-32B | 4 | 8.1–8.3 s | 7.7–8.0 s |
  | Qwen3.8-27B-FP8 (catalog profile) | 1 | 7.4–9.0 s | 7.4 s |
  | Gemma 4 31B, cuInterpose | 4 | 7.5–8.2 s | baked; dump in 14.5 s |
  | gpt-oss-20b | 1 | 5.3 s | 5.1–5.2 s |

- A restored engine serves as fast as a new one: Qwen3-8B greedy at 64
  concurrent requests, 2,503 tokens/s from vLLM, 2,498 after a CRIU
  restore, 2,495 after a DMTCP one. Time to first token varied as much
  between two runs of the same new engine.
- Compatible both ways: beta.15 restores snapshots of this release, and this
  release restores beta.15's.

Known issues

- A DMTCP bake of an engine whose vLLM spawns its processes (Qwen3.8-Flash-Next,
  profiles with `fuse_allreduce_rms`) hangs in DMTCP's socket drain in about
  1 bake of 5; it now fails after 3 minutes, and a second bake usually works
  (#62). Engines that fork, and every restore, were not affected.
- gpt-oss-20b's canary differs after a restore by up to 0.26 in a logprob,
  with either backend, while its weights match bit for bit and the quality
  probe passes. vLLM itself is not deterministic there: six identical greedy
  requests to a new engine differed by up to 0.08, so the canary's policy
  for this model should be `warn` or a wider tolerance.

## v2.0.0-beta.15 — 2026-10-30

Profiles

- `qwen38-flash-next-rtx6000-tep4` and `-tep8` keep the PLE n-gram table on
  the GPUs (`engram-config.cpu_offload: false`). In pinned host memory the
  CRIU dump carried it and restore copied it back through 4 KiB page faults:
  16.4 GiB per rank in 10 s on TEP4. On the GPU it is part of the weights
  pool, reloaded with them. TEP4: CRIU images 105 → 41 GiB, CRIU restore
  18–19 s → 7–9 s, `up` 33–34 s → 21–23 s with a warm page cache, the KV cache
  unchanged (4.3 M tokens); 85 GiB per GPU in use. TEP8: `up` 37.7 s →
  29.4 s, CRIU restore ~16 s → 9.8 s, the KV cache unchanged (6.8 M tokens).

Restore

- The weights reload fingerprints each chunk as it lands, on the copy's
  stream, instead of in a pass over the whole pool afterwards (#38). On
  Qwen3.8-Flash-Next 4×RTX PRO 6000 (135 GiB) the weights phase went from
  4.3 s to 3.0 s with a warm page cache. `WARMCTL_POOL_FUSED=0` in the engine
  keeps the separate pass.
- Snapshots record CRIU's network-lock method `skip` (CRIU 4 and later). With
  the default, iptables, restore ran `iptables -D` once per TCP connection
  against rules that existed only in the donor's network namespace, and
  every run failed: 280 of them, 0.8–1.7 s, for Qwen3.8-Flash-Next TEP4.
  Every TCP connection of the engine joins two processes of the frozen tree
  over the container's loopback, so the lock guarded nothing. Snapshots
  built before keep their method.

Profiles

- `qwen38-flash-next-rtx6000-tep4` and `-tep8` keep the PLE n-gram table on
  the GPUs (`engram-config.cpu_offload: false`). In pinned host memory the
  CRIU dump carried it and restore copied it back through 4 KiB page faults:
  16.4 GiB per rank in 10 s on TEP4. On the GPU it is part of the weights
  pool, reloaded with them. TEP4: CRIU images 105 → 41 GiB, CRIU restore
  18–19 s → 7–9 s, `up` 33–34 s → 21–23 s with a warm page cache, the KV cache
  unchanged (4.3 M tokens); 85 GiB per GPU in use. TEP8: `up` 37.7 s →
  29.4 s, CRIU restore ~16 s → 9.8 s, the KV cache unchanged (6.8 M tokens).

Compatibility

- Compatible both ways, checked on 8×RTX PRO 6000: v2.0.0-beta.13 and
  beta.14 restore the new snapshots (the PLE table on the GPUs, the
  network-lock method `skip`), and this release restores snapshots built by
  beta.8 and beta.14 and a dense DP8 engine; each restore matched its
  fingerprints and canary and answered.

## v2.0.0-beta.14 — 2026-10-30

Restore

- The CUDA restore runs everything concurrently when no collective links the
  processes (`--cuda-execution auto`): the state checks, the processes without
  a rank (API servers and engine cores; 18 of a DP8 engine's 26), then the
  ranks, then the unlock. Before, only the ranks overlapped. On Qwen3-8B DP8
  on 8×RTX PRO 6000 (26 processes) the CUDA restore went from 9.4 s to 8.9 s
  (the processes without a rank 1.85 s → 1.4 s); in all 6 restores the
  weights' fingerprints matched and the engine served. `--cuda-execution
  parallel` keeps the previous order (ranks concurrent, the rest serial).
- The `CUDA restored` line reports each phase: `CUDA restored: 26 owners (8
  in parallel) in 8.8s (restore first 1.4s, restore parallel 7.4s, unlock
  0.0s, check 0.0s)`.
- The agent moves CUDA state through libcuda's checkpoint API
  (`cuCheckpointProcess*`, loaded with purego) instead of starting
  `cuda-checkpoint` for every process and call (#8). It resolves the libcuda
  `cuda-checkpoint` would load (the agent's `LD_LIBRARY_PATH` and the driver's
  version-check override), never creates a context, and needs the CUDA 13.0
  driver API or newer (driver 580 and later). `--cuda-backend` on `build` and
  `up`: `auto` (the default) takes the driver API when its libcuda loads with
  a known argument layout, else falls back to `cuda-checkpoint` and says why
  in the agent log; `driver` and `cli` force one. The `CUDA checkpointed` and
  `CUDA restored` lines name the backend. On Qwen3-8B DP8 (8×RTX PRO 6000,
  26 processes) the driver API checkpointed in 21.2 s and restored as fast as
  the helper (8.8–9.6 s against 8.9–9.6 s): concurrent restores from the
  agent's threads do not serialize in libcuda.
- `tests/acceptance/gpu/cuda-ab.sh` and `cuda-ab-up.sh` alternate restores of
  one snapshot across `--cuda-execution` modes and other `up` flags, and
  resume after a reboot (a preempted VM).
- The weights reload is pipelined (#38): each thread owns two page-locked
  64 MiB slots and a stream of its own, and reads the next chunk of a part
  file while the previous one is copied to the GPU (`cudaMemcpyAsync`).
  `up --sync-weights` keeps the synchronous copies.
- The reload line splits the slowest rank's time: `weights reloaded and
  fingerprints match: 122.53 GiB, slowest rank 3.7s (rank 0: copy 3.0s at
  5.1 GiB/s, pipelined, 4 threads spent read 10.7s and copy wait 0.0s;
  fingerprint 0.8s)`. On Qwen3-8B DP8 on 8×RTX PRO 6000 (15.3 GiB per rank,
  warm page cache) the pipeline took the copy wait from 0.8–1.0 s to 0–0.1 s
  and the copy from 3.4 s to 3.1 s on average; the rest is the threads'
  reads from the page cache into the slots, bound by host memory bandwidth
  with eight ranks reading at once: 8 threads per rank made the copy 3.8 s
  and 16 threads 6.9 s, so 4 stays the default.

Engine

- Data-parallel engines of dense models build: the adapter numbers a
  replica by vLLM's `data_parallel_index`. vLLM sets `data_parallel_rank` to
  0 in every replica of a dense model (no expert parallelism, so the
  replicas share no process group), and every replica answered as rank 0:
  the build failed on its first RPC with `[Errno 17] File exists:
  …/warmctl_describe-…/0.json`. MoE profiles with expert parallelism were not
  affected; vLLM without the field keeps using `data_parallel_rank`.
- Profile `qwen3-8b-dp8`: eight replicas of Qwen3-8B on 8×H200, 8×B300 or
  8×RTX PRO 6000, the acceptance lane for dense data parallelism. It sets
  `gpu-memory-utilization` 0.6: its KV cache is sized in bytes, and every
  replica also holds a context of ~3.6 GiB on GPU 0, which made the 0.85
  default fail replica 0's free-memory check at startup.

Profiles

- `qwen38-flash-next-rtx6000-tep4` and `-tep8`: Qwen3.8-Flash-Next (Qwen's
  FP8 release of the 180B-A6B hybrid MoE) on 4× and 8×RTX PRO 6000, tensor and
  expert parallel as the vLLM recipe lays it out (plain TP does not fit the
  checkpoint's 128-wide FP8 blocks), FP8 KV cache and indexer keys, MTP with
  3 draft tokens, the native 262 144 context, FlashInfer's PCIe IPC
  all-reduce (no NVLink on these cards). With a warm page cache `up` serves
  in 34 s on 4× (vLLM starts in 388 s) and in 38 s on 8× (757 s, most of it
  FlashInfer autotuning the PCIe all-reduce, which the snapshot keeps).

## v2.0.0-beta.13 — 2026-10-25

Distribution

- `warmctl up NAME` restores while it pulls. The CRIU images and the runtime
  trees come first, and CRIU and the CUDA restore run on them while the
  weights still download; the engine wakes once the weights have arrived,
  reading them from memory while the disk still syncs them. The engine image
  is pulled at the same time on a host that lacks it. Every file is still
  checked against its SHA-256 before the restore reads it, and a pull that
  fails leaves no snapshot behind (#34).
- A pull syncs the disk once, after every blob is written, instead of after
  each blob: on ext4 every sync waited for all the others. From an empty
  store on a network disk, `up` reached its first token 17–21% sooner for
  Qwen3-8B (1×H200, 1×L40S), 12% for Qwen3-32B TP2 (2×L40S) and 7% for
  gpt-oss-120b (1×H200); on storage faster than the network the process
  restore runs inside the download (#36).

## v2.0.0-beta.12 — 2026-10-24

Kubernetes

- `warmctl up --tls-cert FILE --tls-key FILE` serves the gateway over HTTPS,
  from the first probe of an in-place restore on. The pair is read again
  when a file changes, so a rotated Kubernetes secret is picked up without a
  restart. KServe with `enableLLMInferenceServiceTLS` probes, scrapes and
  routes over HTTPS; the preset passes its certificate (#32, #33).
- `deploy/kubernetes/kserve.yaml`: warmctl as a KServe
  `LLMInferenceServiceConfig` preset.

## v2.0.0-beta.11 — 2026-10-24

Kubernetes

- In place, `--listen` accepts the pod's own IP on port 8000, the restored
  engine's port: KServe's LLMInferenceService sends its probes, InferencePool
  and workload Service there, so its pod runs `warmctl up --listen
  "${POD_IP}:8000"`. Port 8000 on every address or on loopback is still
  refused: it would take the engine's socket (#29).

Profiles

- `deepseek-v41-flash-1017-b300-dep8` captures graphs up to 8192 tokens
  (`extra_capture_sizes` from 1664 in steps of 128, warmed by
  `prefill_capture_sizes`), as the recipe's `max-cudagraph-capture-size 8190`
  does. Under load most steps mix decode with a prefill chunk; in DP every rank
  runs the size of the largest one, so with graphs only up to 1536 tokens
  those steps ran eagerly. Restored on 8×B300 at 1K/1K, 2048 concurrent:
  55K output tokens/s (was 37K), TPOT 29 ms (was 43 ms). The snapshot grows to
  851 GiB and restores in 88 s from the page cache.
- The hardware table has a `b300ac-275gb` row (NVIDIA B300 SXM6 AC); the
  B300 DEP8 profile accepts both B300 rows.

## v2.0.0-beta.10 — 2026-10-21

Engine

- Data-parallel profiles build and restore on vLLM's DP frontend, which runs a
  `/collective_rpc` call on every engine replica but answers with the first
  replica's workers only. With `dp > 1` warmctl calls its worker methods
  through the adapter's `warmctl_rpc`, which publishes each rank's result as a
  file in the agent's IO directory, and requires one file for each rank
  (#23). TP-only profiles and their snapshots keep the plain RPC.
- Engines run with `NCCL_GRAPH_REGISTER=0`: NCCL's registration of the user
  buffers of graph-captured collectives goes through cuInterpose's memory
  adapter, and on the r615 user-mode driver the first replay of a larger
  decode graph hung every rank (#27). Without the registration the DEP8
  engine runs, checkpoints and restores; the registration only matters for
  large buffers.

Profiles

- `deepseek-v41-flash-1017-b200-dep8`: the DEP8 recipe on 8×B200 (100 GiB of
  FP8 KV per GPU; 46 GiB of weights per rank). In the catalog for driver
  615: 809 GiB, restores in 84 s from the page cache, 38K output tokens/s at
  1K/1K once restored.
- `deepseek-v41-flash-1017-b300-tp8`: DeepSeek-V4.1-Flash-1017 on 8×B300, one
  TP8 engine with expert parallelism, 256 sequences, 16K prefill chunks, 128 GiB
  of FP8 KV per GPU and DSpark with 5 draft tokens.
- `deepseek-v41-flash-1017-b300-dep8`: the same model for throughput, after
  vLLM's B300 recipe: DEP8 (eight data-parallel attention replicas, EP with
  weight filtering), FlashMLA mega-attention with an MXFP4 sparse indexer,
  DeepGEMM mega-MoE, DSpark with block rejection sampling. Its image is the
  recipe's (vLLM 0.31) with libcuda 615 in place of 580
  (`registry.warmctl.io/warmctl/vllm-openai:0.31-dsv41-b300-cu13compat615`,
  `deploy/images/vllm-cu13compat615`): an r580 libcuda cannot restore the
  mega-MoE multicast buffers after cuda-checkpoint.

Docs

- `docs/interpose.md`: multicast objects restore only on a user-mode driver
  of r595 or newer (ai-dynamo/snapshot#510); the image's forward-compatible
  `libcuda` counts, the host kernel driver may stay on 580.
- The hardware table has a `b300-275gb` row (NVIDIA B300 SXM6, sm_103).

## v2.0.0-beta.9 — 2026-10-19

`warmctl hardware` shows which GPUs snapshots support, and `warmctl doctor`
checks that the host's GPU is one of them before a build fails on it.

CLI

- `warmctl hardware [--dir DIR]` lists the GPU models snapshots support: the
  shipped hardware table plus a `hardware.yaml` in each `--dir`, with id,
  nvidia-smi name, memory, arch, NVLink and topology, and marks the row of
  this host's GPUs.
- `warmctl doctor` has a `hardware` check: it names the host's hardware row,
  or warns with the GPU's nvidia-smi name when the table has none, before a
  `build` fails on it. `--profile-dir` adds the rows of a `hardware.yaml`
  there, as it does for `build`.

## v2.0.0-beta.8 — 2026-10-19

The NVIDIA RTX PRO 6000 Blackwell Server Edition joins the hardware table, and
Qwen3.8-27B gets a production profile and a catalog image for it.

Hardware

- `rtx-pro-6000-96gb`: RTX PRO 6000 Blackwell Server Edition, 96 GB, sm_120,
  PCIe. A `hardware.yaml` in a profile directory may now repeat a shipped row
  word for word, so a row written for an older release keeps working after a
  release ships it; a different row under a shipped id is still an error.

Profiles

- `qwen38-27b-rtx6000`: Qwen3.8-27B FP8 on one RTX PRO 6000 with 128K context,
  64 sequences, 48 GiB of KV cache and CUDA graphs up to batch 64. A vLLM cold
  start takes 215 s to engine ready; `warmctl up` from a warm page cache serves
  in 11 s. Published under `qwen38-27b` next to the B200 and H200 images.

## v2.0.0-beta.7 — 2026-10-17

Three models join the catalog: Ling-3.1-flash on 8×B200, DeepSeek-V4.1-Flash-1017
on 4×B200 and Nemotron 3.5 Super VL on 4×H100 and 2×B200. The profiles ship in
the binary, so `warmctl up NAME` and `warmctl build --profile ID` know them.

Profiles

- `deepseek-v41-flash-1017-b200-tp4`: DeepSeek-V4.1-Flash-1017, the 2026-10-17
  update of V4.1-Flash, on 4×B200. Its config is byte-identical to V4.1-Flash,
  so the profile is `deepseek-v41-flash-b200-tp4` with the new revision and the
  model card's sampling (top_p 1.0). A vLLM cold start takes 1,196 s to engine
  ready; `warmctl up` from a warm page cache serves in 78 s. Published as
  `deepseek-v41-flash-1017`, a repository of its own next to
  `deepseek-v41-flash`, and added to the catalog.
- `nemotron35-super-vl-h100-tp4`: NVIDIA Nemotron 3.5 Super VL 120B-A12B
  (BF16, hybrid Mamba MoE with vision) on 4×H100, TP4 as in NVIDIA's model
  card, MTP with 3 draft tokens, 128K context. A vLLM cold start takes 208 s
  to engine ready; `warmctl up` from a warm page cache serves in 23.6 s with a
  bitwise canary. Published as `nemotron35-super` and added to the catalog.
- `nemotron35-super-vl-b200-tp2`: the same model on 2×B200, TP2 as in the
  model card, with 16 GiB of KV cache per GPU.
- `ling31-flash-b200-tp8`: inclusionAI Ling-3.1-flash (572B MoE, FP8) on
  8×B200 with expert parallelism and MTP. FlashInfer's TRT-LLM MoE router
  accepts at most 32 experts per group and Ling has 64, so the profile sets
  `moe-backend: deep_gemm`. Both profiles pin a vLLM nightly with the
  BailingMoeV3 TP fix (vllm-project/vllm#61642) and Nemotron 3.5 Omni support.
  A vLLM cold start of Ling takes 854 s to engine ready; `warmctl up` from a
  warm page cache serves in 47 s. Published as `ling31-flash` (647 GiB) and
  added to the catalog. Benchmarks: [Benchmarking Ling-3.1-flash on 8×B200](https://warmctl.io/blog/benchmarking-ling-3-1-flash/).

Internal

- CI lints on Go 1.26 with golangci-lint v2.14.0.
- Five functions no command reaches are removed.

## v2.0.0-beta.6 — 2026-10-15

GPUs

- warmctl reads the GPUs, their compute processes and their topology from
  NVML (`libnvidia-ml.so.1`, loaded at run time) instead of running
  `nvidia-smi` three times and parsing its text. Whether GPUs are joined by
  NVLink comes from NVML's peer-to-peer status rather than the `topo -m`
  matrix; the classes (`nvlink`, `pcie`, `single`) are unchanged, so existing
  snapshots restore as before. `topology_sha256` in new manifests digests a
  matrix warmctl renders from NVML. A container needs the driver's
  `utility` capability, as it did for `nvidia-smi`.
- The agent asks the CUDA driver (`libcuda.so.1`, loaded at run time)
  whether every GPU supports VMM with POSIX handles, the check behind
  `ipc: auto`, instead of running `python3 -m warmctl_vllm.devices`; that
  module is gone, and the probe is one driver call in the agent rather than
  an interpreter start. A container needs the driver's `compute` capability
  for it, which an engine needs anyway.
- The linux binaries are now dynamically linked against glibc, which the
  NVML and CUDA loaders need; cgo stays off.

Releases

- `curl -fsSL https://warmctl.io/install.sh | sh` installs the newest
  release, pre-releases included, in `/opt/warmctl` and links
  `/usr/local/bin/warmctl`; run it again to upgrade. It checks the archive
  against the release checksums and, with cosign on PATH, their signature.
  `WARMCTL_VERSION`, `WARMCTL_PREFIX`, `WARMCTL_BIN_DIR` and
  `WARMCTL_DOWNLOAD` (a mirror) change what and where. The script is
  [scripts/install.sh](scripts/install.sh).
- Every release ships archives for linux/amd64 (with cuInterpose),
  linux/arm64 and macOS (amd64, arm64), built by GitHub Actions from the tag.
  The binary is `warmctl` in every archive (was `warmctl-linux-amd64`).
  linux/arm64 has no cuInterpose build yet and is not proven on a GPU; on
  macOS warmctl runs the registry side (`catalog`, `images`, `mirror`, `push`,
  `pull`, `profile`).
- `warmctl-<tag>-checksums.txt` is signed keylessly with cosign, every archive
  has an SBOM and build provenance (`gh attestation verify`); how to check
  them: [RELEASING.md](RELEASING.md#verify-a-release).
- CI also tests on arm64, cross-compiles every release platform and runs
  govulncheck; actions are pinned by commit and kept current by Dependabot.

## v2.0.0-beta.5 — 2026-10-12

The first public release. Restore in a Kubernetes pod with the same
`warmctl up NAME`, multi-GPU engines restore under NVIDIA driver 610, and a
cold restore from a file share reads the snapshot in parallel (GLM-5.3-Flash
on 8×H100: 75 s → 57 s).

Kubernetes (prototype)

- `up` picks where to restore. In the warmctl runtime image (marker
  `/opt/warmctl/RUNTIME`) it restores in place, in its own container; otherwise
  it asks Docker for a receiver container. With neither, it stops with an
  error. `--mode host|in-place` overrides the choice.
- In place, warmctl prepares its privileged container as a receiver: tmpfs at
  `/tmp` and `/dev/shm`, the snapshot's extension and cuInterpose mounted
  read-only, the GPUs the device plugin assigned. The agent runs in a UTS
  namespace of its own with the host name the engine had. The pod needs no
  volumes; a node-local `/var/lib/warmctl` only keeps pulled snapshots.
- The preflight refuses `hostNetwork` and `hostPID`, a missing capability or
  seccomp profile, a read-only `/proc/sys` and an image built from another
  vLLM base. warmctl empties `/workspace` and its run directory only when they
  are empty or marked by an earlier restore; foreign data stops the restore
  untouched.
- The gateway listens on `:8080` from the start: `/health` answers 503 while
  pulling and restoring and 200 after the canary, so a `readinessProbe` keeps
  traffic away until the engine is warm.
- The runtime image is `registry.warmctl.io/warmctl/runtime`, a tag per
  release and `:latest`; `make pod-image` builds it for another registry or
  vLLM base. `deploy/kubernetes` holds its Dockerfile, a Deployment and
  Service, a node-preparation DaemonSet and a KEDA ScaledObject on
  `vllm:num_requests_waiting`. Design and open risks:
  [docs/kubernetes.md](docs/kubernetes.md).
- Tested on CPU in pod-like containers (`make e2e-test`), not yet on a GPU
  node of a Kubernetes cluster.

Driver 610

- Multi-GPU engines under driver branch 595 and later run on the host's
  libcuda: `build` puts the host's library directory first in
  `LD_LIBRARY_PATH`, because the vLLM image's forward-compatible libcuda
  cannot checkpoint processes that share GPU memory under a 610 kernel
  module. Single-GPU engines keep the image's libcuda.
- Published for 610.57.04: eight single-GPU H100 snapshots, gpt-oss-120b on
  2×H100 and GLM-5.3-Flash on 8×H100.

Restore from a file share

- `up` reads the snapshot ahead from the start of the restore: the CRIU
  images first, then the weights round-robin across ranks, with 32 parallel
  readers capped by available memory (`WARMCTL_PREFETCH_WORKERS` overrides).
  Each range is also handed to the kernel with `posix_fadvise(WILLNEED)`, and
  `up` logs how the prefetch went. GLM-5.3-Flash on 8×H100 restored cold from
  a virtiofs share in 56.7 s instead of 75.1 s; a warm restore stays at
  40–44 s.

Known issues

- Under driver 610, MiMo-V2.6-Flash and DeepSeek-V4.1-Flash do not start on
  the host's libcuda: their kernels ship as CUDA 13.4 PTX, which needs a newer
  libcuda to compile.
- The first restore right after a host boots can fail in CRIU (the restored
  root task is killed after about a second); later restores pass.
- `warmctl pull` onto a virtiofs share writes at about 20 MB/s.
- GLM-5.3-Flash at TP4 on B200 fails in a Triton kernel of its linear
  attention under 32 users with 4K random-token prompts; TP8 and ordinary
  text work.

## Before beta.5

Earlier v2 releases were not published. What they brought:

- **v2.0.0-beta.4.** Snapshots restore under any release of their NVIDIA
  driver branch: `build` runs the engine with the driver's version check off
  and keeps the driver libraries the dump maps in the snapshot. GLM-5.3-Flash
  on 8×B200 (44 s) and 4×B200, DeepSeek-V4.1-Flash on 4×B200 (73 s).
- **v2.0.0-beta.3.** Models by name: `warmctl catalog`, `up NAME` pulling the
  snapshot for this host's platform from a registry, a mirror or a shared
  cache, `mirror`, resumable pulls, anonymous pulls from
  `registry.warmctl.io`. Commands renamed to `build`, `up`, `down`, `images`
  and `ps`, with the old names as aliases.
- **v2.0.0-beta.2.** Snapshots of any size through an OCI registry: large
  files as pieces, small ones as bundles, 64 parallel HTTP/1.1 connections,
  chunked uploads, retries. DeepSeek-V4.1-Flash on 8×H100 restores in
  75–86 s; B200 support.
- **v2.0.0-beta.1.** Cross-process CUDA memory through NVIDIA cuInterpose, so
  fast collectives (custom, FlashInfer and symmetric-memory all-reduce, NCCL
  NVLS) survive a snapshot. GLM-5.3-Flash prod TP8 restores in 37 s at stock
  serving speed.
- **v2.0.0-alpha.1.** The v2 rewrite: snapshot a warmed vLLM engine and
  restore it in seconds, profiles in YAML only, OCI distribution.
