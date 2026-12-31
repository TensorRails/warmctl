package snapshot

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/accel"
	"github.com/TensorRails/warmctl/v2/internal/agent"
	"github.com/TensorRails/warmctl/v2/internal/criu"
	"github.com/TensorRails/warmctl/v2/internal/host"
	"github.com/TensorRails/warmctl/v2/internal/interpose"
	"github.com/TensorRails/warmctl/v2/internal/manifest"
	"github.com/TensorRails/warmctl/v2/internal/rocm"
	"github.com/TensorRails/warmctl/v2/internal/run"
	"github.com/TensorRails/warmctl/v2/internal/store"
	"github.com/TensorRails/warmctl/v2/internal/zframes"
)

// source is one file to publish: where it is, where it goes in the
// snapshot, its role and, when the writer already hashed it, its digest.
type source struct {
	path, rel, role, digest string
}

// publish writes the snapshot: every file into the content-addressed store
// (a hard link when it is on the same filesystem), linked from there into
// the output directory, and manifest.json last.
func (b *bake) publish(ctx context.Context) error {
	started := time.Now()
	// A DMTCP restart maps the driver's libraries again from their files,
	// which must be the donor's, so its snapshot restores under its own
	// driver only and there is nothing to carry.
	if b.backend != agent.BackendDMTCP {
		paths, err := driverFiles(filepath.Join(b.dir, "io", "out", "criu"), b.gpus[0].Driver, filepath.Join(b.dir, "driver"))
		if err != nil {
			b.p.Printf("warning: the snapshot restores only under driver %s: %v", b.gpus[0].Driver, err)
		} else {
			b.driverPaths = paths
		}
	}
	sources, err := b.sources()
	if err != nil {
		return err
	}
	if err := os.MkdirAll(b.o.Output, 0o755); err != nil {
		return err
	}
	// A half-published output is not a snapshot: remove it on failure so
	// a rerun with the same output can proceed.
	published := false
	defer func() {
		if !published {
			_ = os.RemoveAll(b.o.Output)
		}
	}()
	files, err := Publish(ctx, store.Store{Root: b.o.StateDir}, sources, b.o.Output, 8)
	if err != nil {
		return err
	}
	if b.o.Compress {
		if err := compress(ctx, b.o.Output, files); err != nil {
			return fmt.Errorf("compress: %w", err)
		}
	}
	b.manifest = b.assemble(files)
	if err := b.manifest.Write(filepath.Join(b.o.Output, "manifest.json")); err != nil {
		return err
	}
	if err := run.SyncFS(b.o.Output); err != nil {
		return err
	}
	published = true
	stored := ""
	if b.manifest.Encoded() {
		stored = fmt.Sprintf(", %.2f GiB stored", float64(b.manifest.StoredBytes())/(1<<30))
	}
	b.p.Printf("published %s: %d files, %.2f GiB (weights %.2f GiB)%s in %.1fs", b.o.Output, len(files),
		float64(b.manifest.Bytes())/(1<<30), float64(b.manifest.WeightBytes())/(1<<30), stored,
		time.Since(started).Seconds())
	return nil
}

// compress stores the process images, runtime trees and weights in output
// as zstd frames, each file split into byte planes when that stores less
// (16-bit weights). The links to the store's blobs make way for the encoded
// files; the blobs, and each file's SHA256, stay the file's own bytes.
func compress(ctx context.Context, output string, files []manifest.File) error {
	return encode(ctx, output, output, files)
}

// Compress writes a copy of the snapshot in src to dst with its process
// images, runtime trees and weights stored as zstd frames, as a build with
// --compress would have: the same snapshot in fewer bytes, for network
// storage. src keeps its files as they are, so it can still be pushed.
func Compress(ctx context.Context, src, dst string) (manifest.Manifest, error) {
	m, err := manifest.Read(filepath.Join(src, "manifest.json"))
	if err != nil {
		return m, err
	}
	if m.Encoded() {
		return m, fmt.Errorf("%s is stored encoded already", src)
	}
	if _, err := os.Stat(dst); err == nil {
		return m, fmt.Errorf("%s already exists", dst)
	}
	if err := encode(ctx, src, dst, m.Files); err != nil {
		return m, err
	}
	// manifest.json last: a reader takes it as the copy's commit point.
	return m, m.Write(filepath.Join(dst, "manifest.json"))
}

// encode writes files from src to dst, the process images, runtime trees
// and weights as zstd frames and the rest linked or copied as they are, and
// records each encoding in files. With src and dst the same directory it
// re-encodes in place.
func encode(ctx context.Context, src, dst string, files []manifest.File) error {
	// Several files at once, a few frames each: one file's encoder reads,
	// compresses and writes in turn, which leaves the cores idle.
	sem := make(chan struct{}, max(2, runtime.NumCPU()/4))
	var wg sync.WaitGroup
	errs := make([]error, len(files))
	for i, f := range files {
		frames := f.Role == manifest.RoleCRIU || f.Role == manifest.RoleRuntimeFS || f.Role == manifest.RoleWeights
		if !frames && src == dst {
			continue
		}
		wg.Add(1)
		sem <- struct{}{}
		go func() {
			defer func() { <-sem; wg.Done() }()
			from := filepath.Join(src, filepath.FromSlash(f.Path))
			to := filepath.Join(dst, filepath.FromSlash(f.Path))
			if !frames {
				errs[i] = linkOrCopy(from, to)
				return
			}
			ends, split, err := encodeFile(ctx, from, to)
			if err != nil {
				errs[i] = err
				return
			}
			files[i].Encoding, files[i].Frames, files[i].Split = manifest.EncodingZframes, ends, split
		}()
	}
	wg.Wait()
	return errors.Join(errs...)
}

// encodeFile writes src to dst as zstd frames, with src's mode; dst may be
// src itself.
func encodeFile(ctx context.Context, src, dst string) ([]int64, int, error) {
	info, err := os.Stat(src)
	if err != nil {
		return nil, 0, err
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return nil, 0, err
	}
	ends, split, err := zframes.Encode(ctx, src, dst+".zst", 4, 0)
	if err == nil {
		err = os.Chmod(dst+".zst", info.Mode().Perm())
	}
	if err == nil {
		err = os.Rename(dst+".zst", dst)
	}
	if err != nil {
		_ = os.Remove(dst + ".zst")
	}
	return ends, split, err
}

// linkOrCopy makes dst the file src: a hard link on the same file system,
// else a copy with src's mode.
func linkOrCopy(src, dst string) error {
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	if err := os.Link(src, dst); err == nil {
		return nil
	}
	info, err := os.Stat(src)
	if err != nil {
		return err
	}
	return run.CopyFile(src, dst, info.Mode().Perm())
}

// tree is a directory published under prefix; role names each file's role
// from its path in the tree, "" leaves it out.
type tree struct {
	root, prefix string
	role         func(rel string) string
}

func fixed(role string) func(string) string { return func(string) string { return role } }

func fsRole(rel string) string {
	if strings.HasSuffix(rel, ".json") {
		return manifest.RoleFSMeta
	}
	return manifest.RoleRuntimeFS
}

func adapterRole(rel string) string {
	if strings.HasPrefix(rel, ".") {
		return ""
	}
	return manifest.RoleAdapter
}

func (b *bake) trees() []tree {
	out := filepath.Join(b.dir, "io", "out")
	trees := []tree{
		{filepath.Join(out, "criu"), "criu", fixed(manifest.RoleCRIU)},
		{filepath.Join(out, "fs"), "fs", fsRole},
		{b.adapter, "adapter", adapterRole},
	}
	if b.driverPaths != nil {
		trees = append(trees, tree{filepath.Join(b.dir, "driver"), "driver", fixed(manifest.RoleDriver)})
	}
	if b.ipc.Interposed {
		// The cuInterpose build the engine has mapped and the coordinator's state.
		trees = append(trees, tree{b.ipcDir, "ipc", fixed(manifest.RoleIPC)},
			tree{filepath.Join(out, "ipc"), "ipc", fixed(manifest.RoleIPC)})
	}
	return trees
}

func (t tree) sources() ([]source, error) {
	var list []source
	err := filepath.WalkDir(t.root, func(p string, d fs.DirEntry, err error) error {
		if err != nil || !d.Type().IsRegular() {
			return err
		}
		rel, _ := filepath.Rel(t.root, p)
		if role := t.role(rel); role != "" {
			list = append(list, source{path: p, rel: filepath.ToSlash(filepath.Join(t.prefix, rel)), role: role})
		}
		return nil
	})
	return list, err
}

func (b *bake) sources() ([]source, error) {
	var list []source
	for _, t := range b.trees() {
		files, err := t.sources()
		if err != nil {
			return nil, err
		}
		list = append(list, files...)
	}
	out := filepath.Join(b.dir, "io", "out")
	for _, x := range b.exports {
		for _, p := range x.Parts {
			list = append(list, source{path: filepath.Join(out, "weights", p.Path), rel: "weights/" + p.Path,
				role: manifest.RoleWeights, digest: p.SHA256})
		}
	}
	return list, nil
}

// Publish stores and links every source with up to workers files at once
// and returns the manifest's file list, sorted by path.
func Publish(ctx context.Context, s store.Store, sources []source, output string,
	workers int) ([]manifest.File, error) {
	files := make([]manifest.File, len(sources))
	errs := make([]error, len(sources))
	jobs := make(chan int)
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				files[i], errs[i] = publishOne(ctx, s, sources[i], output)
			}
		}()
	}
	for i := range sources {
		jobs <- i
	}
	close(jobs)
	wg.Wait()
	if err := errors.Join(errs...); err != nil {
		return nil, err
	}
	sort.Slice(files, func(i, j int) bool { return files[i].Path < files[j].Path })
	return files, nil
}

func publishOne(ctx context.Context, s store.Store, src source, output string) (manifest.File, error) {
	info, err := os.Stat(src.path)
	if err != nil {
		return manifest.File{}, err
	}
	digest := src.digest
	if digest == "" {
		if digest, _, err = s.Add(ctx, src.path); err != nil {
			return manifest.File{}, err
		}
	} else if err := s.AddHashed(ctx, src.path, digest); err != nil {
		return manifest.File{}, err
	}
	if err := s.Link(ctx, digest, filepath.Join(output, filepath.FromSlash(src.rel))); err != nil {
		return manifest.File{}, err
	}
	return manifest.File{Path: src.rel, Size: info.Size(), SHA256: digest, Role: src.role}, nil
}

func (b *bake) assemble(files []manifest.File) manifest.Manifest {
	ranks := make([]manifest.Rank, len(b.exports))
	for i, x := range b.exports {
		r := manifest.Rank{Rank: x.Rank, Allocations: x.Allocations}
		for _, p := range x.Parts {
			p.Path = "weights/" + p.Path
			r.Parts = append(r.Parts, p)
		}
		for _, a := range r.Allocations {
			for k := range a.Sum {
				r.Fingerprint.Sum[k] += a.Sum[k]
			}
			r.Fingerprint.Bytes += a.Bytes
		}
		r.Fingerprint.Allocations = len(r.Allocations)
		ranks[i] = r
	}
	schema := manifest.Schema
	if b.vendor == accel.AMD {
		schema = manifest.SchemaROCm
	}
	return manifest.Manifest{
		Schema: schema, ID: b.o.ID, CreatedAt: time.Now().UTC(), Tool: b.o.Version,
		Profile: b.launch.Profile,
		Launch: manifest.Launch{
			Image: b.launch.Profile.Image, Model: b.served, ModelDir: b.o.ModelDir, ModelSHA256: b.model,
			Argv: b.cfg.Argv, Env: b.launch.Env,
			CaptureSizes: b.launch.CaptureSizes, Ranks: len(b.workers), ReloadWaits: true,
		},
		Hardware: b.hardware(),
		Process:  b.process(),
		Files:    files,
		Weights:  manifest.Weights{PartBytes: b.partBytes(), Ranks: ranks},
		Canary:   &b.canary,
	}
}

func (b *bake) partBytes() int64 {
	if b.o.PartBytes > 0 {
		return b.o.PartBytes
	}
	return 1 << 30
}

func anyFabric(gpus []host.GPU) bool {
	for _, g := range gpus {
		if g.Fabric {
			return true
		}
	}
	return false
}

func (b *bake) hardware() manifest.Hardware {
	h := manifest.Hardware{
		Row: b.row, Topology: b.topology, TopologySHA256: b.topoSHA, Driver: b.gpus[0].Driver,
		Kernel: host.Kernel(), CPUFlags: host.CPUFlags(), VLLM: b.workers[0].VLLM, CRIU: b.dumped.Version,
		CUDA: b.cudaRes.CUDA, Fabric: anyFabric(b.gpus),
	}
	if len(b.gpus) == 1 && h.Fabric {
		b.p.Printf("warning: GPU %d has an active NVLink fabric (nvidia-fabricmanager); this snapshot "+
			"will not restore on single-GPU hosts without NVLink fabric", b.gpus[0].Index)
	}
	if b.driverPaths != nil && b.launch.Env[DriverCheckEnv] == "1" {
		h.DriverPortable, h.DriverFiles = true, b.driverPaths
	}
	for i, g := range b.gpus {
		gpu := manifest.GPU{Rank: i, Index: g.Index, UUID: g.UUID, PCIBusID: g.PCIBusID, Name: g.Name, MemoryMiB: g.MemoryMiB}
		if b.vendor == accel.AMD {
			h.GPUs = append(h.GPUs, gpu)
			continue
		}
		if dev, err := host.DevicePath(g.PCIBusID); err == nil {
			gpu.Device = dev
		} else if b.backend == agent.BackendDMTCP {
			b.p.Printf("warning: rank %d: %v; a pod whose GPU has another /dev/nvidiaN will not restore", i, err)
		}
		h.GPUs = append(h.GPUs, gpu)
	}
	if b.vendor == accel.AMD {
		rocm.Hardware(&h, b.gpus, b.workers[0], b.gpuLib)
	}
	return h
}

// modelOpen is whether the frozen tree holds files of the model open: the
// freeze step watches only the model's paths.
func (b *bake) modelOpen() bool {
	for _, n := range b.frozen.References {
		if n > 0 {
			return true
		}
	}
	return false
}

func (b *bake) process() manifest.Process {
	rankOf := map[int]int{}
	for _, w := range b.workers {
		rankOf[w.PID] = w.Rank
	}
	p := manifest.Process{
		Backend: b.backend,
		RootPID: b.frozen.Tree.Root, MaxID: b.frozen.Tree.MaxID(), PIDFloor: criu.PIDFloor,
		NeedsModel:          b.modelOpen(),
		CollectivesDetached: b.detached() || b.ipc.Interposed, EngineURL: EngineAddr,
	}
	if b.ipc.Interposed {
		// After the coordinator's prepare no process maps another's memory.
		p.IPC, p.IPCProcesses, p.IPCBuild = interpose.Interpose, b.ipc.Participants, b.cfg.IPCBuild
	}
	if len(b.prepared) > 0 {
		p.NCCLMode = b.prepared[0].NCCLMode
	}
	for _, g := range b.gpus {
		p.VisibleUUIDs = append(p.VisibleUUIDs, g.UUID)
	}
	owners := &p.Owners
	if b.vendor == accel.AMD {
		// No CUDA owner: an older warmctl that read this would move no state.
		lib := b.gpuLib
		p.GPUState, p.GPULib, p.GPUMaxWptr = manifest.GPUStateKFDReplay, &lib, b.gpuRes.MaxWptr()
		if b.coverage != nil {
			p.Mapped = b.coverage.Mapped
		}
		owners = &p.GPUOwners
	}
	for _, pid := range b.cudaRes.Owners {
		o := manifest.Owner{PID: pid, Rank: -1, Role: "engine"}
		if r, ok := rankOf[pid]; ok {
			o.Rank, o.Role = r, "worker"
		}
		*owners = append(*owners, o)
	}
	return p
}

// Describe is a one-line summary of a published snapshot.
func Describe(m manifest.Manifest) string {
	return fmt.Sprintf("%s: profile %s, %d ranks on %s, %.2f GiB", m.ID, m.Profile.ID, m.Launch.Ranks,
		m.Hardware.Row.ID, float64(m.Bytes())/(1<<30))
}
