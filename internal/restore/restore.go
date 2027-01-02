// Package restore brings a snapshot back to serving: a receiver container
// installs the archived trees, CRIU restores the process tree stopped, the
// agent thaws it and puts its CUDA state on this host's GPUs, the engine
// reloads its weights pool and checks it, and the host gateway opens.
package restore

import (
	"context"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/accel"
	"github.com/TensorRails/warmctl/v2/internal/agent"
	"github.com/TensorRails/warmctl/v2/internal/dmtcp"
	"github.com/TensorRails/warmctl/v2/internal/docker"
	"github.com/TensorRails/warmctl/v2/internal/gateway"
	"github.com/TensorRails/warmctl/v2/internal/host"
	"github.com/TensorRails/warmctl/v2/internal/manifest"
	"github.com/TensorRails/warmctl/v2/internal/oci"
	"github.com/TensorRails/warmctl/v2/internal/progress"
	"github.com/TensorRails/warmctl/v2/internal/run"
)

// Options of one restore.
type Options struct {
	Snapshot       string
	ID             string
	GPUs           string
	Listen         string
	StateDir       string
	DockerSocket   string
	CUDAExecution  string
	Canary         string
	ModelDir       string
	CRIU           string
	CUDACheckpoint string
	// CUDABackend is the agent's cuda.Select mode: auto, driver or cli.
	CUDABackend   string
	NoVerify      bool
	VerifyWeights bool
	// SyncWeights reloads the weights with synchronous copies instead of
	// the pipelined ones.
	SyncWeights bool
	Threads     int
	CPUTest     bool
	// Serve keeps the engine serving until ctx ends; otherwise Run returns
	// once serving started and leaves the receiver running.
	Serve bool
	// InPlace restores in this container, which Kubernetes made as the
	// receiver (docs/kubernetes.md): the agent runs as this process's
	// child instead of in a Docker container.
	InPlace bool
	// RunDir, in place, holds the agent's config, sockets and CRIU work.
	RunDir string
	// DMTCP restarts a snapshot the dmtcp backend took.
	DMTCP dmtcp.Tools
	// Gate, in place, is the gateway, opened before the pull.
	Gate *Gate
	// Arrival, when set, is the pull still filling Snapshot: the restore
	// starts on the files it reads first and waits for the weights before
	// the engine wakes, not for the pull to end.
	Arrival  Arrival
	Progress *progress.Log
	// TLSCert and TLSKey are --tls-cert and --tls-key; TLS is the pair
	// loaded from them, nil for plain HTTP.
	TLSCert string
	TLSKey  string
	TLS     *gateway.TLS
}

// Arrival is a snapshot still being pulled: its manifest is known, and its
// files appear in its directory as they are checked, manifest.json last.
type Arrival interface {
	Manifest() manifest.Manifest
	// ManifestJSON is the bytes manifest.json will hold.
	ManifestJSON() []byte
	// Wait returns once every file of paths is in place, or with the error
	// that ended the pull.
	Wait(ctx context.Context, paths []string) error
	// ReceiverRuns and EngineAwake tell the pull when it may have the disk.
	ReceiverRuns()
	EngineAwake()
}

type restore struct {
	o        Options
	p        *progress.Log
	m        manifest.Manifest
	snapshot string
	gpus     []host.GPU
	lease    *host.Lease
	dk       *docker.Client
	dir      string
	image    docker.Image
	c        *run.Container
	listener net.Listener
	gw       *gateway.Gateway
	prefetch context.CancelFunc
	pf       *prefetchStats
	// pulling is the engine image's pull that runs while the snapshot
	// still arrives.
	pulling chan imagePull
	// weights ends the wait for the weights lane while the engine already
	// reloads the parts that have arrived (Launch.ReloadWaits).
	weights chan error
	// pod makes this container a receiver, in place.
	pod podSetup
	// mounts are a pod restore's bind mounts.
	mounts []string
	// owns is a pod restore's hold on the container (run.LockContainer).
	owns *run.Lock
}

// Instance is <state>/restores/<id>/instance.json: what `warmctl stop`
// needs to find a running restore.
type Instance struct {
	ID        string    `json:"id"`
	Container string    `json:"container"`
	PID       int       `json:"pid"`
	Snapshot  string    `json:"snapshot"`
	Listen    string    `json:"listen"`
	Started   time.Time `json:"started"`
}

// Run restores and, with Serve, serves until ctx ends.
func Run(ctx context.Context, o Options) error {
	if err := run.CheckID(o.ID); err != nil {
		return err
	}
	r := &restore{o: o, p: o.Progress}
	defer r.cleanup()
	steps := []struct {
		name string
		fn   func(context.Context) error
	}{
		{"read snapshot", r.read}, {"preflight", r.preflight}, {"wait for launch files", r.launching},
		{"prepare", r.prepare}, {"start receiver", r.start}, {"wait for files", r.arrive},
		{"restore processes", r.processes}, {"wait for weights", r.arrived},
		{"wake engine", r.wake}, {"verify", r.verify}, {"admit", r.admit},
	}
	for _, s := range steps {
		if err := s.fn(ctx); err != nil {
			r.diagnose()
			r.freeDisk()
			return fmt.Errorf("%s: %w", s.name, err)
		}
	}
	r.freeDisk()
	if !o.Serve {
		r.c = nil
		return nil
	}
	return r.serve(ctx)
}

func (r *restore) read(ctx context.Context) error {
	if r.o.InPlace {
		// First: a run in place owns the container, and the stage below
		// would replace a copy another up of this snapshot restores from.
		var err error
		if r.owns, err = run.LockContainer(); err != nil {
			return err
		}
	}
	r.snapshot = r.o.Snapshot
	if r.o.Arrival != nil {
		r.m = r.o.Arrival.Manifest()
		r.p.Printf("snapshot %s: profile %s, %d ranks, %.2f GiB, restoring while it is pulled", r.m.ID,
			r.m.Profile.ID, r.m.Launch.Ranks, float64(r.m.Bytes())/(1<<30))
		return nil
	}
	var err error
	r.m, err = manifest.Read(filepath.Join(r.snapshot, "manifest.json"))
	if err != nil {
		return err
	}
	r.p.Printf("snapshot %s: profile %s, %d ranks, %.2f GiB", r.m.ID, r.m.Profile.ID, r.m.Launch.Ranks,
		float64(r.m.Bytes())/(1<<30))
	if r.m.Encoded() {
		return r.stage(ctx)
	}
	if onFUSE(r.snapshot) {
		if !directVirtiofs(r.snapshot, r.m.Files) {
			return r.stage(ctx)
		}
		r.p.Printf("virtiofs share keeps the page cache: restoring from %s without a local copy", r.snapshot)
	}
	return nil
}

// stage restores a snapshot on a FUSE file system that directVirtiofs does not
// take, or one stored encoded, from a local copy that Stage makes while the
// restore runs: the copy is the restore's Arrival, as a pull is, so the process
// restore starts once its files are in and the weights keep coming. A complete
// copy from an earlier up is reused.
func (r *restore) stage(ctx context.Context) error {
	if err := run.CheckID(r.m.ID); err != nil {
		return fmt.Errorf("snapshot id: %w", err)
	}
	dst := filepath.Join(r.o.StateDir, "staged", r.m.ID)
	raw, err := os.ReadFile(filepath.Join(r.snapshot, "manifest.json"))
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	// Every up of the snapshot on this host shares the copy: one makes it,
	// and another waits for it rather than removing it under the first.
	lock, err := run.WaitLock(ctx, dst+".lock", func() {
		r.p.Printf("another up is staging %s; waiting for its copy", dst)
	})
	if err != nil {
		return err
	}
	if staged(dst, raw) {
		lock.Release()
		r.p.Printf("snapshot staged: restoring from the complete copy in %s", dst)
		r.snapshot = dst
		return nil
	}
	if room, err := r.roomToStage(dst); err != nil || !room {
		lock.Release()
		return err
	}
	a := oci.NewArrivals()
	a.Begin(dst, r.m, raw)
	src, start := r.snapshot, time.Now()
	arrived, stop := r.trackStage(a.Arrived)
	go func() {
		n, err := Stage(ctx, src, dst, r.m, arrived)
		stop()
		if err != nil {
			err = fmt.Errorf("copy to %s: %w", dst, err)
		} else {
			seconds := time.Since(start).Seconds()
			decoded := ""
			if r.m.Encoded() {
				decoded = fmt.Sprintf(", %.2f GiB decoded", float64(r.m.Bytes())/(1<<30))
			}
			r.p.Printf("snapshot staged: read %.2f GiB in %.1fs (%.2f GiB/s)%s into %s", float64(n)/(1<<30), seconds,
				float64(n)/(1<<30)/seconds, decoded, dst)
		}
		lock.Release()
		a.End(err)
	}()
	r.p.Printf("snapshot staged in %s while it restores", dst)
	r.o.Arrival, r.snapshot = a, dst
	return nil
}

// trackStage shows how much is staged until stop is called: arrived counts a
// file and passes it on to next.
func (r *restore) trackStage(next func(path string)) (arrived func(path string), stop func()) {
	sizes := map[string]int64{}
	for _, f := range r.m.Files {
		sizes[f.Path] = f.Size
	}
	var copied atomic.Int64
	total := r.m.Bytes()
	stop = r.p.Track(func() progress.Status {
		n := copied.Load()
		return progress.Status{Done: n, Total: total, Text: fmt.Sprintf("staged %s of %s", gib(n), gib(total))}
	})
	return func(path string) {
		copied.Add(sizes[path])
		next(path)
	}, stop
}

// roomToStage says whether dst's file system holds the decoded snapshot,
// an incomplete copy there removed first.
func (r *restore) roomToStage(dst string) (bool, error) {
	if err := os.RemoveAll(dst); err != nil {
		return false, err
	}
	info, err := statTree(filepath.Dir(dst))
	if err != nil {
		return true, nil // no statfs here: let the copy find out
	}
	room, err := stageRoom(filepath.Dir(dst), info.Free, r.m.Bytes(), r.m.Encoded())
	if !room && err == nil {
		r.p.Printf("warning: %s has %s free, a local copy needs %s: restoring from %s as it is",
			filepath.Dir(dst), gib(info.Free), gib(r.m.Bytes()), r.snapshot)
	}
	return room, err
}

// stageRoom decides a stage into dir with free bytes of need. Without room,
// a snapshot stored as it is restores from where it is, as before staging
// (slower on FUSE), and an encoded one fails now rather than at ENOSPC
// minutes into the copy.
func stageRoom(dir string, free, need int64, encoded bool) (bool, error) {
	switch {
	case free >= need:
		return true, nil
	case encoded:
		return false, fmt.Errorf("%s has %s free and the snapshot decodes to %s there: free space, or give "+
			"--state-dir a larger disk", dir, gib(free), gib(need))
	}
	return false, nil
}

// CanRestore says whether this host brings back a tree m's backend dumped,
// in place or through Docker, before anything is pulled. A receiver
// container gets CRIU's capabilities from Docker; in place, CRIU needs a
// container that may checkpoint. A DMTCP snapshot restarts only in place,
// in a container like the one it was taken in, with DMTCP installed.
func CanRestore(m manifest.Manifest, inPlace bool, tools dmtcp.Tools) error {
	if err := canRestore(m, inPlace, tools, host.ProbeBackend); err != nil || !inPlace {
		return err
	}
	// Of a model's snapshots, the one taken in this image's base.
	return fitsRuntime(m, run.RuntimeFile)
}

// fitsRuntime refuses a snapshot taken in another image than the one the
// runtime image marked by file was built FROM. Without a marker checkBase
// warns.
func fitsRuntime(m manifest.Manifest, file string) error {
	rt, ok, err := run.ReadRuntime(file)
	if err != nil || !ok {
		return err
	}
	return checkImage(rt.Base, m.Launch.Image)
}

func canRestore(m manifest.Manifest, inPlace bool, tools dmtcp.Tools,
	probeHost func() (host.BackendProbe, error)) error {
	if err := canRestoreVendor(m, inPlace, accel.Host()); err != nil {
		return err
	}
	switch b := m.Process.BackendName(); b {
	case manifest.BackendCRIU:
		if !inPlace {
			return nil
		}
		probe, err := probeHost()
		if err != nil {
			return err
		}
		if why := probe.CRIUReason(); why != "" {
			// The guidance a pod gets from checkPod too (docs/kubernetes.md).
			return fmt.Errorf("a CRIU snapshot restores in place only in a privileged container (%s): "+
				"CRIU and the mounts need privileged: true", why)
		}
		return nil
	case manifest.BackendDMTCP:
		if !inPlace {
			return errors.New("a DMTCP snapshot restarts in place (--in-place), in a container like the " +
				"one it was taken in")
		}
		return tools.Check()
	default:
		return fmt.Errorf("unknown snapshot backend %q", b)
	}
}

func (r *restore) preflight(ctx context.Context) error {
	if err := CanRestore(r.m, r.o.InPlace, r.o.DMTCP); err != nil {
		return err
	}
	if err := r.amdFiles(); err != nil {
		return err
	}
	if r.o.InPlace {
		r.pod = r.podSetup()
		if err := r.pod.check(); err != nil {
			return err
		}
	}
	var err error
	locks := filepath.Join(r.o.StateDir, "locks")
	if r.gpus, err = CheckHost(ctx, r.m.Hardware, r.o.GPUs, locks); err != nil {
		return err
	}
	if r.lease, err = host.Acquire(locks, r.gpus); err != nil {
		return err
	}
	if r.o.InPlace {
		return nil
	}
	if r.dk, err = docker.New(ctx, r.o.DockerSocket); err != nil {
		return err
	}
	return r.dk.CheckInit(ctx)
}

// CheckHost chooses the GPUs a snapshot taken on h restores onto, the ones
// spec lists or else the first free ones of its model, and checks that it
// can restore there. It takes no lease, so it can run before a pull.
//
// A host that has just booted runs its fabric manager a moment before every
// GPU has joined NVLink: that moment is waited for.
func CheckHost(ctx context.Context, h manifest.Hardware, spec, locks string) ([]host.GPU, error) {
	return joined(ctx, fabricWait, func() ([]host.GPU, error) { return checkHost(ctx, h, spec, locks, true) })
}

// fabricWait is how long GPUs get to join NVLink.
const fabricWait = 15 * time.Second

// errNoFabric is in the error of a GPU that has not joined NVLink.
var errNoFabric = errors.New("no active NVLink fabric")

// joined repeats check while all it finds wrong is a GPU outside NVLink.
func joined(ctx context.Context, wait time.Duration, check func() ([]host.GPU, error)) ([]host.GPU, error) {
	for end := time.Now().Add(wait); ; {
		gpus, err := check()
		if !errors.Is(err, errNoFabric) || time.Now().After(end) {
			return gpus, err
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(wait / 50):
		}
	}
}

// Fits checks that this host has GPUs a snapshot taken on h restores onto,
// whether or not they are busy now: what a pull for later needs.
func Fits(ctx context.Context, h manifest.Hardware) error {
	_, err := checkHost(ctx, h, "", "", false)
	return err
}

func checkHost(ctx context.Context, h manifest.Hardware, spec, locks string, free bool) ([]host.GPU, error) {
	if len(h.GPUs) == 0 {
		return nil, errors.New("the snapshot records no GPUs")
	}
	all, err := host.Inventory(ctx)
	if err != nil {
		return nil, err
	}
	procs := map[string]int{}
	if free {
		if procs, err = host.Processes(ctx); err != nil {
			return nil, err
		}
	}
	var gpus []host.GPU
	if spec == "" {
		gpus, err = host.Pick(all, len(h.GPUs), h.GPUs[0].Name, procs, locks)
	} else {
		gpus, err = host.Select(all, spec)
	}
	if err != nil {
		return nil, err
	}
	topology, _, err := host.Topology(ctx, gpus)
	if err != nil {
		return nil, err
	}
	if err := compatible(h, gpus, topology, len(all)); err != nil {
		return nil, err
	}
	for _, g := range gpus {
		if procs[g.UUID] > 0 {
			return nil, fmt.Errorf("GPU %d runs %d other processes", g.Index, procs[g.UUID])
		}
	}
	return gpus, nil
}

// hgxGPUs is how many GPUs an NVSwitch baseboard has. A snapshot of all of
// them restores on another host whatever its libcuda (ai-dynamo/snapshot#1593).
const hgxGPUs = 8

// movable refuses other GPUs than the donor's to a snapshot of a part of an
// NVSwitch host whose engine ran a libcuda older than CUDA 13.4: its ranks
// cannot import each other's memory there (CUDA_ERROR_INVALID_DEVICE), and
// without shared memory the first request faults. Seen with 13.2; 13.4 and
// 13.5 restore. A snapshot that does not record its CUDA is let through.
func movable(h manifest.Hardware, gpus []host.GPU) error {
	if h.Row.TopologyClass != "nvswitch" || len(gpus) < 2 || len(gpus) >= hgxGPUs {
		return nil
	}
	var major, minor int
	if _, err := fmt.Sscanf(h.CUDA, "%d.%d", &major, &minor); err != nil || major > 13 || major == 13 && minor >= 4 {
		return nil
	}
	for i, g := range gpus {
		if g.UUID != h.GPUs[i].UUID {
			donors := make([]string, len(h.GPUs))
			for j, d := range h.GPUs {
				donors[j] = strconv.Itoa(d.Index)
			}
			return fmt.Errorf("the snapshot was built with CUDA %s, which cannot move %d GPUs of an NVSwitch host to "+
				"others: restore it on its own (--gpus %s on the host it was built on), or build it again in an image "+
				"with the libcuda of CUDA 13.4 or newer", h.CUDA, len(h.GPUs), strings.Join(donors, ","))
		}
	}
	return nil
}

// Compatible checks this host against the snapshot's: the same GPU model,
// memory and driver, as many GPUs, the same topology class, and every CPU
// feature the donor had.
func Compatible(h manifest.Hardware, gpus []host.GPU, topology string, flags []string) error {
	if len(gpus) != len(h.GPUs) {
		return fmt.Errorf("the snapshot has %d ranks, %d GPUs selected", len(h.GPUs), len(gpus))
	}
	for i, g := range gpus {
		want := h.GPUs[i]
		if g.Name != want.Name || g.MemoryMiB != want.MemoryMiB {
			return fmt.Errorf("GPU %d is %s with %d MiB, the snapshot needs %s with %d MiB",
				g.Index, g.Name, g.MemoryMiB, want.Name, want.MemoryMiB)
		}
		if g.Driver != h.Driver {
			if !h.DriverPortable {
				return fmt.Errorf("driver %s, the snapshot was taken on %s; cuda-checkpoint needs the same driver",
					g.Driver, h.Driver)
			}
			if manifest.DriverBranch(g.Driver) != manifest.DriverBranch(h.Driver) {
				return fmt.Errorf("driver %s, the snapshot was taken on %s; it restores under driver %s.x only",
					g.Driver, h.Driver, manifest.DriverBranch(h.Driver))
			}
		}
	}
	if h.Topology != "" && topology != h.Topology {
		return fmt.Errorf("GPU topology %s, the snapshot was taken on %s", topology, h.Topology)
	}
	if missing := host.MissingFlags(h.CPUFlags, flags); len(missing) > 0 {
		return fmt.Errorf("this CPU lacks %v that the donor's had", missing)
	}
	if err := fabricCompatible(h, gpus); err != nil {
		return err
	}
	return movable(h, gpus)
}

// fabricCompatible refuses a snapshot built on an active NVLink fabric
// (nvidia-fabricmanager) when the receiver has no active fabric: CUDA
// restores the process's fabric memory handles, then cuMemMap / wake_up
// fails with "operation not supported" (dmesg: "Fabric vaspace object not
// available"). A non-fabric snapshot restores on both.
func fabricCompatible(h manifest.Hardware, gpus []host.GPU) error {
	if !h.Fabric {
		return nil
	}
	for _, g := range gpus {
		if !g.Fabric {
			return fmt.Errorf("GPU %d has %w (nvidia-fabricmanager), which the donor host had: "+
				"restore on a fabric-enabled host, or rebuild the snapshot without NVLink fabric", g.Index, errNoFabric)
		}
	}
	return nil
}

func (r *restore) diagnose() {
	if r.c == nil {
		return
	}
	if tail := r.c.EngineLog(30); tail != "" {
		r.p.Printf("engine log tail:\n%s", tail)
	}
	if tail := r.c.Tail(30); tail != "" {
		r.p.Printf("agent log tail:\n%s", tail)
	}
}

// cleanup stops and removes the receiver, keeps the logs under
// <state>/logs/<id>, removes the instance and releases the GPUs. A pod's
// logs are its container's: the agent's output went there.
func (r *restore) cleanup() {
	if r.prefetch != nil {
		r.prefetch()
	}
	if r.listener != nil {
		r.listener.Close()
	}
	logs := filepath.Join(r.o.StateDir, "logs", r.o.ID)
	if r.c != nil {
		grace := agent.Grace
		if r.o.InPlace {
			// No container's teardown ends the engine: the agent must.
			grace = agent.StopGrace
		}
		_ = r.c.Stop(grace)
		if !r.o.InPlace {
			_ = os.MkdirAll(logs, 0o755)
			r.c.SaveLogs(filepath.Join(logs, "agent.log"))
		}
		r.c.Remove()
	}
	if r.o.InPlace {
		if r.pod != nil {
			r.pod.undo()
		}
		if r.dir != "" {
			_ = claimDir(r.dir)
		}
		r.owns.Release()
	} else if r.dir != "" {
		_ = os.MkdirAll(logs, 0o755)
		_ = run.CopyFile(filepath.Join(r.dir, "workspace/logs/engine.log"), filepath.Join(logs, "engine.log"), 0o644)
		_ = run.CopyFile(filepath.Join(r.dir, "io/work/restore.log"), filepath.Join(logs, "restore.log"), 0o644)
		_ = os.RemoveAll(r.dir)
	}
	if r.lease != nil {
		r.lease.Release()
	}
}

// ErrStopped is returned when the engine exits while serving.
var ErrStopped = errors.New("engine exited")
