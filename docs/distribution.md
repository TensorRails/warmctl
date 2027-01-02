# Snapshots in registries and caches

How `push`, `pull`, `up`, `catalog` and `mirror` move snapshots around.

## Names and platforms

A short name stands for a repository in the configured registry:
`warmctl up gpt-oss-120b` pulls `oci://registry.warmctl.io/warmctl/gpt-oss-120b`.
The registry comes from `/etc/warmctl/config.yaml`, then
`~/.config/warmctl/config.yaml`, then the environment (`WARMCTL_REGISTRY`,
`WARMCTL_MIRRORS`, `WARMCTL_CACHE`):

```yaml
registry: harbor.acme.internal/warmctl
```

A snapshot restores only on the hardware it was built on: the same GPU model
and count, the same driver branch, a CPU with the same features. So a model
has one snapshot per platform, all in one repository. `warmctl push SNAP NAME`
pushes a snapshot under its platform tag (`8xh100-80gb-sxm-580.95.05`) and
adds it to the repository's `latest`, an OCI image index. `up NAME` and
`pull NAME` work like a multi-arch image pull: they take the entry this host
can restore, on its hardware and with its backend (a pod without privileges
takes a DMTCP snapshot, docs/dmtcp.md), or say for each platform why it does
not fit. A tag
(`NAME:TAG`, `oci://…/REPO:TAG`) skips the index.

## Catalog

`warmctl catalog` lists the models a registry publishes, one row per platform
this host can restore: the snapshot `up NAME` takes. `--all` lists every
snapshot by its tag, with the reason `up` passes it over: it does not fit this
host, or another one of the same platform is newer. `--json` prints JSON.

```
MODEL               PLATFORM          SIZE     STATUS  LICENSE
gpt-oss-120b        2xh100-80gb-sxm   81 GiB   ready   Apache-2.0
qwen38-27b          1xh100-80gb-sxm   35 GiB   pulled  Apache-2.0
```

The list is the artifact `<namespace>/catalog:latest`, published from
[catalog/catalog.yaml](../catalog/catalog.yaml) by `make catalog-push`. A
model marked `gated` there is pulled by `up` only after `--accept-license`,
once per host.

## Caches and mirrors

GPU clouds put a fast shared file system next to their nodes (a managed NFS
or virtiofs share, Weka, VAST). warmctl uses one as a cache of OCI image layouts, one directory per model:

```yaml
# /etc/warmctl/config.yaml
registry: registry.warmctl.io/warmctl
mirrors: [harbor.acme.internal/warmctl]
cache: /mnt/shared/warmctl
```

`up NAME` and `pull NAME` try the cache, then each mirror, then the registry.
A snapshot downloaded from a registry is copied into the cache, so the next
node reads it at file system speed. The restore itself then runs from local
disk.

`up DIR` takes a snapshot directory on a share too. It reads NFS directly, and
virtiofs when the share fills the page cache, which `up` tests on a file of the
snapshot. From any other FUSE mount, such as an S3 bucket, it restores from a
copy it makes in the state directory meanwhile. A share faster than the local
disk is worth reading directly: Gemma 4 26B-A4B (56 GiB) from a Nebius shared
file system took 18 s with a cold page cache, and 38 s through a copy on a
2 GiB/s disk.

`up` does not wait for the whole download. It pulls the CRIU images and the
runtime trees first and the weights last, and restores the processes and the
GPU state while the weights still arrive; the engine wakes and reloads them
as soon as they are all there, so a fresh host spends the restore steps
inside the download. Every file appears in the snapshot directory once its
SHA-256 is checked, before the store syncs it to disk: on a disk slower than
the network, the engine reloads from memory while the disk catches up.
A snapshot that fits in memory is not written back before the engine is awake,
so that Docker and CRIU have the disk.
`manifest.json` comes last, once every blob is synced, so a pull that fails
leaves no snapshot behind: the restore stops, or, after the engine started
serving, the snapshot is not kept; the partial directory is removed, and the
next `up` resumes from the pieces already checked.

`warmctl mirror NAME DESTINATION` copies a model into a directory or another
registry, and `warmctl mirror --catalog DESTINATION` copies the whole catalog.
It goes blob by blob without touching the local disk and skips what the
destination already has. By default it copies only the platforms this host
can restore; `--all-platforms` copies all of them.

## Layout in a registry

`push` works with any OCI registry. A snapshot is one OCI artifact: its
`manifest.json` is the config, and its files are layers in order. A file
larger than `--piece-size` (64 MiB) goes as consecutive pieces, and a run of
files each under a quarter piece goes as one bundle, their bytes back to back.
A 667 GiB snapshot of 6974 files becomes about 10,700 layers and a 2.5 MB
manifest. Every layer then fits one request under the Cloudflare Workers
limit and one CDN cache object.

`pull` moves 128 layers at once over as many HTTP/1.1 connections (`push` uses
64; `--concurrency` overrides). `pull` checks each piece against its digest and
each file against the SHA-256 in `manifest.json`, writes in 4 MiB blocks,
interleaves pieces proportionally across files, uses `O_DIRECT` for large files
on virtiofs shares (outside streaming `up`) to avoid exclusive inode lock
contention and dirty page buildup, and unpacks bundles of small files in
parallel. When `pull --output DIR` targets a different file system than the
default state directory (such as a shared NFS or virtiofs mount) and
`--state-dir` is not given, `pull` writes directly to `DIR`'s file system
without routing blobs through `/var/lib/warmctl` or leaving a hidden blob store
behind. It downloads everything, also what the default state directory already
holds: give `--state-dir /var/lib/warmctl` to copy from there. Duplicate files
are hard links, or copies on a share without hard links. An interrupted pull
resumes: pieces and files already checked stay beside the store (or in
`DIR.pull` for a direct pull) and are hashed again in parallel instead of
downloaded.

A registry that rejects a whole blob as too large (HTTP 413) gets 64 MiB OCI
chunks from then on; `--chunk-size` asks for chunks up front. A chunk that
fails resumes from the offset the registry reports.
