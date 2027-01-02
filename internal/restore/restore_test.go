package restore

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/dmtcp"
	"github.com/TensorRails/warmctl/v2/internal/host"
	"github.com/TensorRails/warmctl/v2/internal/manifest"
	"github.com/TensorRails/warmctl/v2/internal/profile"
	"github.com/TensorRails/warmctl/v2/internal/progress"
	"github.com/TensorRails/warmctl/v2/internal/vllm"
)

func donor() manifest.Hardware {
	return manifest.Hardware{
		Driver: "580.173.02", Topology: "nvlink", CPUFlags: []string{"avx2", "avx512f", "sse4_2"},
		GPUs: []manifest.GPU{
			{Rank: 0, UUID: "GPU-d0", Name: "NVIDIA H100 80GB HBM3", MemoryMiB: 81559, PCIBusID: "0000:18:00.0"},
			{Rank: 1, UUID: "GPU-d1", Name: "NVIDIA H100 80GB HBM3", MemoryMiB: 81559, PCIBusID: "0000:2a:00.0"},
		},
	}
}

func receiver() []host.GPU {
	return []host.GPU{
		{Index: 0, UUID: "GPU-r0", Name: "NVIDIA H100 80GB HBM3", MemoryMiB: 81559, Driver: "580.173.02", PCIBusID: "0000:18:00.0"},
		{Index: 1, UUID: "GPU-r1", Name: "NVIDIA H100 80GB HBM3", MemoryMiB: 81559, Driver: "580.173.02", PCIBusID: "0000:2a:00.0"},
	}
}

func TestCompatible(t *testing.T) {
	flags := []string{"avx2", "avx512f", "sse4_2", "sha_ni"}
	if err := Compatible(donor(), receiver(), "nvlink", flags); err != nil {
		t.Fatal(err)
	}
	cases := map[string]func(g []host.GPU) ([]host.GPU, string, []string){
		"count": func(g []host.GPU) ([]host.GPU, string, []string) { return g[:1], "nvlink", flags },
		"model": func(g []host.GPU) ([]host.GPU, string, []string) {
			g[1].Name = "NVIDIA L40S"
			return g, "nvlink", flags
		},
		"memory": func(g []host.GPU) ([]host.GPU, string, []string) { g[0].MemoryMiB = 95000; return g, "nvlink", flags },
		"driver": func(g []host.GPU) ([]host.GPU, string, []string) {
			g[0].Driver = "580.95.05"
			return g, "nvlink", flags
		},
		"topology": func(g []host.GPU) ([]host.GPU, string, []string) { return g, "pcie", flags },
		"cpu":      func(g []host.GPU) ([]host.GPU, string, []string) { return g, "nvlink", []string{"avx2", "sse4_2"} },
	}
	for name, mutate := range cases {
		g, topo, f := mutate(receiver())
		if err := Compatible(donor(), g, topo, f); err == nil {
			t.Errorf("%s mismatch accepted", name)
		}
	}
	if err := Compatible(donor(), receiver(), "nvlink", []string{"avx2"}); err == nil || !strings.Contains(err.Error(), "avx512f") {
		t.Errorf("missing flags not named: %v", err)
	}
}

// A snapshot built with the driver's version check off restores under
// another release of the same branch, never under another branch.
func TestCompatibleDriverBranch(t *testing.T) {
	flags := []string{"avx2", "avx512f", "sse4_2"}
	h := donor()
	h.DriverPortable = true
	for driver, ok := range map[string]bool{"580.178.04": true, "580.95.05": true, "595.91.07": false, "570.195.03": false} {
		g := receiver()
		for i := range g {
			g[i].Driver = driver
		}
		if err := Compatible(h, g, "nvlink", flags); (err == nil) != ok {
			t.Errorf("driver %s: %v, want ok=%v", driver, err, ok)
		}
	}
}

// Ranks on a part of an NVSwitch host cannot import each other's memory on
// other GPUs under a libcuda older than CUDA 13.4.
func TestCompatibleOtherGPUs(t *testing.T) {
	flags := []string{"avx2", "avx512f", "sse4_2"}
	h := donor()
	h.Row.TopologyClass = "nvswitch"
	own := receiver()
	for i := range own {
		own[i].UUID = h.GPUs[i].UUID
	}
	for version, ok := range map[string]bool{"13.0": false, "13.2": false, "13.4": true, "13.5": true, "14.0": true, "": true} {
		h.CUDA = version
		if err := Compatible(h, receiver(), "nvlink", flags); (err == nil) != ok {
			t.Errorf("CUDA %q on other GPUs: %v, want ok=%v", version, err, ok)
		}
		if err := Compatible(h, own, "nvlink", flags); err != nil {
			t.Errorf("CUDA %q on its own GPUs: %v", version, err)
		}
	}
	h.CUDA = "13.2"
	if err := Compatible(h, append(own[:1:1], receiver()[1]), "nvlink", flags); err == nil || !strings.Contains(err.Error(), "--gpus") {
		t.Errorf("one other GPU: %v", err)
	}
	h.Row.TopologyClass = "pcie"
	if err := Compatible(h, receiver(), "nvlink", flags); err != nil {
		t.Errorf("not an NVSwitch host: %v", err)
	}
	h.Row.TopologyClass = "nvswitch"
	var whole []host.GPU
	h.GPUs = nil
	for i := range hgxGPUs {
		g := donor().GPUs[0]
		g.UUID = fmt.Sprint("GPU-d", i)
		h.GPUs = append(h.GPUs, g)
		r := receiver()[0]
		r.UUID = fmt.Sprint("GPU-r", i)
		whole = append(whole, r)
	}
	if err := Compatible(h, whole, "nvlink", flags); err != nil {
		t.Errorf("a whole NVSwitch host: %v", err)
	}
}

// P149: ranks follow PCI order, never the order GPUs were listed in, and
// the device map pairs donor rank i with receiver rank i.
func TestDeviceMapFollowsRanks(t *testing.T) {
	all := receiver()
	permuted, err := host.Select(all, "1,0")
	if err != nil {
		t.Fatal(err)
	}
	r := &restore{o: Options{CUDAExecution: "auto"}, gpus: permuted, m: manifest.Manifest{Hardware: donor(),
		Process: manifest.Process{CollectivesDetached: true, Owners: []manifest.Owner{
			{PID: 32768, Rank: -1, Role: "engine"}, {PID: 32790, Rank: 0, Role: "worker"}, {PID: 32791, Rank: 1, Role: "worker"},
		}}}}
	args, err := r.cudaArgs()
	if err != nil {
		t.Fatal(err)
	}
	if args.DeviceMap != "GPU-d0=GPU-r0,GPU-d1=GPU-r1" {
		t.Fatalf("device map %s", args.DeviceMap)
	}
	if len(args.Owners) != 3 || len(args.Parallel) != 2 || args.Parallel[0] != 32790 {
		t.Fatalf("owners %v parallel %v", args.Owners, args.Parallel)
	}
	if !args.Concurrent {
		t.Fatal("auto with detached collectives restores the owners without a rank serially")
	}
	r.o.CUDAExecution = "parallel"
	if args, _ := r.cudaArgs(); len(args.Parallel) != 2 || args.Concurrent {
		t.Fatalf("parallel: parallel %v concurrent %t", args.Parallel, args.Concurrent)
	}
	r.o.CUDAExecution = "serial-v1"
	if args, _ := r.cudaArgs(); len(args.Parallel) != 0 {
		t.Fatal("serial-v1 ran workers in parallel")
	}
	r.o.CUDAExecution = "parallel-all"
	r.m.Process.CollectivesDetached = false
	if args, _ := r.cudaArgs(); len(args.Parallel) != 2 || !args.Concurrent {
		t.Fatalf("parallel-all: parallel %v concurrent %t", args.Parallel, args.Concurrent)
	}
	r.o.CUDAExecution = "auto"
	if args, _ := r.cudaArgs(); len(args.Parallel) != 0 || args.Concurrent {
		t.Fatal("linked collectives ran workers in parallel")
	}
}

func TestPhases(t *testing.T) {
	got := phases(map[string]float64{"check": 0.21, "unlock": 1.04, "restore_first": 9.1, "restore_parallel": 10})
	if got != " (restore first 9.1s, restore parallel 10.0s, unlock 1.0s, check 0.2s)" {
		t.Fatalf("%q", got)
	}
	if phases(nil) != "" {
		t.Fatal("phases without a report")
	}
}

func TestModelDir(t *testing.T) {
	m := manifest.Manifest{Profile: profile.Profile{Model: profile.Model{ContainerPath: "/model"}}}
	if dir, err := ModelDir("", m); err != nil || dir != "" {
		t.Fatalf("no reference needs no model: %q %v", dir, err)
	}
	m.Process.NeedsModel = true
	m.Launch.ModelDir = t.TempDir()
	if dir, err := ModelDir("", m); err != nil || dir != m.Launch.ModelDir {
		t.Fatalf("same-host fallback: %q %v", dir, err)
	}
	if dir, err := ModelDir("/given", m); err != nil || dir != "/given" {
		t.Fatalf("operator's dir: %q %v", dir, err)
	}
	os.RemoveAll(m.Launch.ModelDir)
	if _, err := ModelDir("", m); err == nil || !strings.Contains(err.Error(), "--model-dir") {
		t.Fatalf("missing model accepted: %v", err)
	}
}

// fakeNVML is a host of NVLinked H100s on driver 580.173.02, with busy[i]
// compute processes on GPU i.
type fakeNVML struct {
	uuids []string
	busy  map[int]int
}

func (f fakeNVML) Driver() (string, error) { return "580.173.02", nil }
func (f fakeNVML) Count() (int, error)     { return len(f.uuids), nil }
func (f fakeNVML) GPU(i int) (host.GPU, error) {
	return host.GPU{UUID: f.uuids[i], Name: "NVIDIA H100 80GB HBM3", MemoryMiB: 81559,
		PCIBusID: fmt.Sprintf("00000000:%02X:00.0", 0x18+16*i)}, nil
}
func (f fakeNVML) Processes(i int) (int, error)  { return f.busy[i], nil }
func (f fakeNVML) NVLink(int, int) (bool, error) { return true, nil }
func (f fakeNVML) Path(int, int) (string, error) { return "SYS", nil }
func (f fakeNVML) Close() error                  { return nil }

func useNVML(t *testing.T, f fakeNVML) {
	t.Helper()
	old := host.Open
	host.Open = func() (host.Session, error) { return f, nil }
	t.Cleanup(func() { host.Open = old })
}

// CheckHost picks the first free GPUs of the snapshot's model and names
// what is missing when the host cannot restore it.
func TestCheckHost(t *testing.T) {
	useNVML(t, fakeNVML{uuids: []string{"GPU-r0", "GPU-r1", "GPU-r2"}, busy: map[int]int{0: 1}})
	h := donor()
	h.Topology, h.CPUFlags = "nvlink", nil
	gpus, err := CheckHost(context.Background(), h, "", t.TempDir())
	if err != nil || len(gpus) != 2 || gpus[0].Index != 1 || gpus[1].Index != 2 {
		t.Fatalf("picked %+v, %v", gpus, err)
	}
	if _, err := CheckHost(context.Background(), h, "0,1", t.TempDir()); err == nil ||
		!strings.Contains(err.Error(), "GPU 0 runs 1 other processes") {
		t.Fatalf("busy GPU listed explicitly: %v", err)
	}
	h.Driver = "580.95.05"
	if _, err := CheckHost(context.Background(), h, "", t.TempDir()); err == nil ||
		!strings.Contains(err.Error(), "cuda-checkpoint needs the same driver") {
		t.Fatalf("driver mismatch: %v", err)
	}
}

type fakeArrival struct {
	m        manifest.Manifest
	waited   []string
	err      error
	released bool
}

func (a *fakeArrival) Manifest() manifest.Manifest { return a.m }
func (a *fakeArrival) ManifestJSON() []byte        { return []byte(`{"id":"s"}`) }
func (a *fakeArrival) ReceiverRuns()               { a.released = true }
func (a *fakeArrival) EngineAwake()                {}
func (a *fakeArrival) Wait(_ context.Context, paths []string) error {
	a.waited = append(a.waited, paths...)
	return a.err
}

// During a pull the process restore waits for all but the weights lane,
// and the engine wakes once the weights lane has arrived.
func TestArrival(t *testing.T) {
	a := &fakeArrival{m: manifest.Manifest{ID: "s", Files: []manifest.File{
		{Path: "adapter/warmctl_vllm/worker.py", Role: manifest.RoleAdapter},
		{Path: "criu/core-1.img", Role: manifest.RoleCRIU},
		{Path: "fs/workspace.tar", Role: manifest.RoleRuntimeFS},
		{Path: "weights/rank-000/part-00000.bin", Role: manifest.RoleWeights},
		{Path: "weights/rank-000/table-emb.bin", Role: manifest.RoleHostTable},
	}}}
	r := &restore{o: Options{Arrival: a, Snapshot: "/snap"}, p: progress.New(io.Discard, "plain")}
	ctx := context.Background()
	if err := r.read(ctx); err != nil || r.m.ID != "s" || r.snapshot != "/snap" {
		t.Fatalf("read %v: %+v", err, r.m)
	}
	r.o.InPlace = true // no image to pull
	if err := r.launching(ctx); err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(a.waited, " "); got != "adapter/warmctl_vllm/worker.py" {
		t.Fatalf("waited for %s", got)
	}
	if !a.released {
		t.Fatal("the pull waits for a receiver that in place never starts")
	}
	r.o.InPlace = false
	a.waited = nil
	if err := r.arrive(ctx); err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(a.waited, " "); got != "adapter/warmctl_vllm/worker.py criu/core-1.img fs/workspace.tar" {
		t.Fatalf("waited for %s", got)
	}
	a.waited = nil
	if err := r.arrived(ctx); err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(a.waited, " "); got != "weights/rank-000/part-00000.bin weights/rank-000/table-emb.bin" {
		t.Fatalf("waited for %s", got)
	}
	if r.manifestPath() != "/work/manifest.json" {
		t.Fatalf("the reload reads %s", r.manifestPath())
	}
	a.err = fmt.Errorf("pull failed")
	if err := r.arrived(ctx); err == nil {
		t.Fatal("woke after a failed pull")
	}
	// Without a pull in progress neither step waits.
	r.o.Arrival = nil
	if r.launching(ctx) != nil || r.arrive(ctx) != nil || r.arrived(ctx) != nil ||
		r.manifestPath() != "/capture/manifest.json" {
		t.Fatal("a pulled snapshot waited")
	}
}

func TestReloadSummary(t *testing.T) {
	old := []vllm.Reloaded{{Rank: 0, Bytes: 1 << 30, Seconds: 2}, {Rank: 1, Bytes: 1 << 30, Seconds: 3}}
	if got := reloadSummary(old); got != "2.00 GiB, slowest rank 3.0s" {
		t.Fatalf("%q", got)
	}
	split := []vllm.Reloaded{
		{Rank: 0, Bytes: 40 << 30, Seconds: 5, Reload: 4, Fingerprint: 1, Read: 9, Copy: 6, Threads: 4, Pipelined: true},
		{Rank: 1, Bytes: 40 << 30, Seconds: 6, Reload: 5, Fingerprint: 1, Read: 12, Copy: 7, Threads: 4, Pipelined: true},
	}
	want := "80.00 GiB, slowest rank 6.0s (rank 1: copy 5.0s at 8.0 GiB/s, pipelined, 4 threads spent read 12.0s " +
		"and copy wait 7.0s; fingerprint 1.0s)"
	if got := reloadSummary(split); got != want {
		t.Fatalf("%q", got)
	}
	split[1].Fused = true
	if got := reloadSummary(split); !strings.Contains(got, "pipelined, fingerprinted as it landed, 4 threads") {
		t.Fatalf("%q", got)
	}
}

// A host restores the snapshots its backend can bring back: CRIU's through
// Docker or in a container that may checkpoint, DMTCP's in place only.
func TestCanRestore(t *testing.T) {
	privileged := func() (host.BackendProbe, error) {
		return host.BackendProbe{CapEff: 1<<21 | 1<<40, LastPIDWritable: true}, nil
	}
	runpod := func() (host.BackendProbe, error) { return host.ParseStatus("CapEff:\ta80425fb\nSeccomp:\t2\n"), nil }
	dir := t.TempDir()
	plugin := dir + "/libdmtcp_fdkeep.so"
	if err := os.WriteFile(plugin, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"dmtcp_launch", "dmtcp_command", "dmtcp_restart", "dmtcp_coordinator"} {
		if err := os.WriteFile(dir+"/"+name, []byte("#!/bin/sh\n"), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	installed, missing := dmtcp.Tools{Dir: dir, Plugin: plugin}, dmtcp.Tools{Dir: dir + "/none", Plugin: plugin}
	criuSnap, dmtcpSnap := manifest.Manifest{}, manifest.Manifest{Process: manifest.Process{Backend: "dmtcp"}}
	for _, c := range []struct {
		name    string
		m       manifest.Manifest
		inPlace bool
		tools   dmtcp.Tools
		probe   func() (host.BackendProbe, error)
		ok      bool
	}{
		{"criu through Docker", criuSnap, false, missing, runpod, true},
		{"criu in a privileged pod", criuSnap, true, missing, privileged, true},
		{"criu in a RunPod pod", criuSnap, true, installed, runpod, false},
		{"dmtcp in a RunPod pod", dmtcpSnap, true, installed, runpod, true},
		{"dmtcp without DMTCP", dmtcpSnap, true, missing, runpod, false},
		{"dmtcp through Docker", dmtcpSnap, false, installed, privileged, false},
	} {
		if err := canRestore(c.m, c.inPlace, c.tools, c.probe); (err == nil) != c.ok {
			t.Errorf("%s: %v", c.name, err)
		}
	}
	// A pod gets the guidance docs/kubernetes.md names (and the e2e pod leg expects).
	if err := canRestore(criuSnap, true, installed, runpod); err == nil ||
		!strings.Contains(err.Error(), "need privileged: true") {
		t.Errorf("criu in an unprivileged pod: %v", err)
	}
}

func TestFitsRuntime(t *testing.T) {
	base := "example.com/vllm:x@sha256:" + strings.Repeat("a", 64)
	marker := t.TempDir() + "/RUNTIME"
	if err := os.WriteFile(marker, []byte("warmctl=v1\nbase="+base+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	var m manifest.Manifest
	m.Launch.Image = base
	if err := fitsRuntime(m, marker); err != nil {
		t.Fatal(err)
	}
	m.Launch.Image = "example.com/vllm:y@sha256:" + strings.Repeat("b", 64)
	if err := fitsRuntime(m, marker); err == nil {
		t.Fatal("a snapshot of another image fits")
	}
	if err := fitsRuntime(m, marker+".none"); err != nil {
		t.Fatalf("without a marker: %v", err)
	}
}

// A snapshot built on an active NVLink fabric (nvidia-fabricmanager) needs an
// active fabric on restore; a non-fabric snapshot restores on both.
func TestCompatibleNVLinkFabric(t *testing.T) {
	flags := []string{"avx2", "avx512f", "sse4_2"}
	for _, tc := range []struct {
		name           string
		donorFabric    bool
		receiverFabric bool
		ok             bool
	}{
		{"fabric to fabric", true, true, true},
		{"fabric to non-fabric", true, false, false},
		{"non-fabric to fabric", false, true, true},
		{"non-fabric to non-fabric", false, false, true},
	} {
		h := donor()
		h.Fabric = tc.donorFabric
		g := receiver()
		for i := range g {
			g[i].Fabric = tc.receiverFabric
		}
		err := Compatible(h, g, "nvlink", flags)
		if (err == nil) != tc.ok {
			t.Errorf("%s: got %v, want ok=%v", tc.name, err, tc.ok)
		}
		if !tc.ok && err != nil && !strings.Contains(err.Error(), "NVLink fabric") {
			t.Errorf("%s: error %q should mention NVLink fabric", tc.name, err)
		}
	}
}

func TestWakeErrorFabricHint(t *testing.T) {
	base := fmt.Errorf("POST /wake_up: 500: CUDA Error: operation not supported")
	r := &restore{
		m:    manifest.Manifest{Hardware: manifest.Hardware{Row: profile.Hardware{TopologyClass: "nvswitch"}}},
		gpus: []host.GPU{{Index: 0, Fabric: false}},
	}
	if err := r.wakeError(base); !strings.Contains(err.Error(), "NVLink fabric") {
		t.Errorf("legacy nvswitch snapshot on non-fabric GPU: %v", err)
	}
	// When the receiver has active fabric, do not add a misleading hint.
	r.gpus[0].Fabric = true
	if err := r.wakeError(base); err != base {
		t.Errorf("fabric receiver should pass through error: %v", err)
	}
	// Unrelated errors or PCIe GPUs pass through unchanged.
	r.gpus[0].Fabric = false
	other := fmt.Errorf("POST /wake_up: 500: out of memory")
	if err := r.wakeError(other); err != other {
		t.Errorf("unrelated error should pass through: %v", err)
	}
	r.m.Hardware.Row.TopologyClass = "pcie"
	if err := r.wakeError(base); err != base {
		t.Errorf("pcie GPU should pass through: %v", err)
	}
}

// GPUs that join NVLink a moment later are waited for; another fault, and a
// fabric that never comes, are not.
func TestJoined(t *testing.T) {
	other := errors.New("other")
	for name, c := range map[string]struct {
		answers []error // the last one repeats
		want    error
		calls   int // 0: any
	}{
		"at once":     {[]error{nil}, nil, 1},
		"in a moment": {[]error{errNoFabric, errNoFabric, nil}, nil, 3},
		"another":     {[]error{errNoFabric, other}, other, 2},
		"never":       {[]error{errNoFabric}, errNoFabric, 0},
	} {
		calls := 0
		_, err := joined(context.Background(), 50*time.Millisecond, func() ([]host.GPU, error) {
			calls++
			if err := c.answers[min(calls, len(c.answers))-1]; err != nil {
				return nil, fmt.Errorf("GPU 1 has %w", err)
			}
			return nil, nil
		})
		if !errors.Is(err, c.want) || c.calls > 0 && calls != c.calls || c.calls == 0 && calls < 3 {
			t.Errorf("%s: %v after %d calls", name, err, calls)
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := joined(ctx, time.Hour, func() ([]host.GPU, error) { return nil, errNoFabric }); !errors.Is(err, context.Canceled) {
		t.Errorf("canceled: %v", err)
	}
}
