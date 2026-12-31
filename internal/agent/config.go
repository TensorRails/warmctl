package agent

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"strings"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/criu"
	"github.com/TensorRails/warmctl/v2/internal/dmtcp"
	"github.com/TensorRails/warmctl/v2/internal/interpose"
	"github.com/TensorRails/warmctl/v2/internal/rocm"
)

// Modes of the agent.
const (
	ModeSnapshot = "snapshot"
	ModeRestore  = "restore"
)

// Grace is how long a stopping engine gets before the container goes.
const Grace = 20 * time.Second

// StopGrace is how long the host gives an agent it runs as a child, in
// place, to stop: Grace for the engine, then the backend's release (DMTCP's
// coordinator), which no container's teardown does for it.
const StopGrace = Grace + 20*time.Second

// Process snapshot backends: CRIU where the container may run it, DMTCP in
// containers without the privileges (docs/dmtcp.md).
const (
	BackendCRIU  = "criu"
	BackendDMTCP = "dmtcp"
)

// GPUAMD is Config.GPU of an AMD engine.
const GPUAMD = "amd"

// Tree is a directory the snapshot carries as a runtimefs archive.
type Tree struct {
	Name string `json:"name"`
	Path string `json:"path"`
}

// DefaultTrees are what an engine writes after the image: compile and JIT
// caches under /workspace, scratch in /tmp, shared memory in /dev/shm.
var DefaultTrees = []Tree{
	{Name: "workspace", Path: "/workspace"},
	{Name: "tmp", Path: "/tmp"},
	{Name: "shm", Path: "/dev/shm"},
}

// Config is the agent's whole input, written by the host into the
// read-only control directory.
type Config struct {
	Mode string `json:"mode"`
	// Control is the unix socket the host drives the agent through.
	Control string `json:"control"`
	// Inference, when set, is a unix socket bridged to EngineAddr: the
	// container has no network, the engine listens on its loopback.
	Inference  string `json:"inference,omitempty"`
	EngineAddr string `json:"engine_addr,omitempty"`
	CRIU       string `json:"criu"`
	// CUDACheckpoint is NVIDIA's cuda-checkpoint.
	CUDACheckpoint string `json:"cuda_checkpoint"`
	// CUDABackend moves CUDA state through libcuda's checkpoint API in the
	// agent (driver), cuda-checkpoint (cli), or the first that works here
	// (auto, the default).
	CUDABackend string `json:"cuda_backend,omitempty"`
	Trees       []Tree `json:"trees"`
	// Watch are paths the freeze step looks for among the tree's open
	// files and mappings, so the host knows which mounts a restore needs.
	Watch []string `json:"watch,omitempty"`
	// IPC is the profile's resolved ipc: native, interpose or auto. Under
	// interpose or auto the snapshot agent may start the engine under
	// cuInterpose (docs/interpose.md); IPCCoordinator runs its checkpoints.
	// IPCBuild is the build the engine maps, interpose.GuestDir when empty.
	IPC            string `json:"ipc,omitempty"`
	IPCCoordinator string `json:"ipc_coordinator,omitempty"`
	IPCBuild       string `json:"ipc_build,omitempty"`
	// Hostname, when set, is the host name the agent gives the UTS
	// namespace of its own it was started in, before anything runs: a
	// restore in place, where the container's host name is the pod's (or,
	// with hostNetwork, the node's) and the engine ran under a receiver's.
	Hostname string `json:"hostname,omitempty"`
	// Backend snapshots the process tree: criu (the default) or dmtcp. Under
	// dmtcp the engine runs under dmtcp_launch from the start, the tree's
	// PIDs in results and arguments are DMTCP's virtual ones, and there is no
	// freeze: DMTCP stops the tree itself.
	Backend string      `json:"backend,omitempty"`
	DMTCP   dmtcp.Tools `json:"dmtcp,omitempty"`
	// GPU is "amd" for an AMD engine: its processes preload GPULib
	// (libkfdreplay) and move their GPU state themselves, asked through the
	// engine by the host; the cuda steps check that they did. Empty for
	// NVIDIA, whose state the cuda steps move.
	GPU    string `json:"gpu,omitempty"`
	GPULib string `json:"gpu_lib,omitempty"`

	// Snapshot: the engine to start and where results go.
	Argv []string `json:"argv,omitempty"`
	Env  []string `json:"env,omitempty"`
	Dir  string   `json:"dir,omitempty"`
	Log  string   `json:"log,omitempty"`
	Out  string   `json:"out,omitempty"`

	// Restore: where the snapshot is and which tree to expect.
	Images string `json:"images,omitempty"`
	FS     string `json:"fs,omitempty"`
	Work   string `json:"work,omitempty"`
	Root   int    `json:"root,omitempty"`
	MaxID  int    `json:"max_id,omitempty"`
}

// ReadConfig loads and checks a config file.
func ReadConfig(name string) (Config, error) {
	var c Config
	raw, err := os.ReadFile(name)
	if err != nil {
		return c, err
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return c, fmt.Errorf("%s: %w", name, err)
	}
	return c, c.Validate()
}

// Write stores the config.
func (c Config) Write(name string) error {
	if err := c.Validate(); err != nil {
		return err
	}
	raw, err := json.MarshalIndent(c, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(name, append(raw, '\n'), 0o644)
}

func abs(paths ...string) bool {
	for _, p := range paths {
		if !path.IsAbs(p) || path.Clean(p) != p {
			return false
		}
	}
	return true
}

// Validate checks the fields the mode needs.
func (c Config) Validate() error {
	if !abs(c.Control) || len(c.Trees) == 0 {
		return errors.New("agent: control socket and trees are required")
	}
	if err := c.validateBackend(); err != nil {
		return err
	}
	if c.Inference != "" && (!abs(c.Inference) || c.EngineAddr == "") {
		return errors.New("agent: inference socket needs an absolute path and an engine address")
	}
	for _, t := range c.Trees {
		if t.Name == "" || !abs(t.Path) {
			return fmt.Errorf("agent: invalid tree %+v", t)
		}
	}
	if c.IPC != "" && c.IPC != interpose.Native && !abs(c.IPCCoordinator) {
		return fmt.Errorf("agent: ipc %s needs the coordinator's path", c.IPC)
	}
	if c.IPCBuild != "" && !abs(c.IPCBuild) {
		return errors.New("agent: the cuInterpose build needs an absolute path")
	}
	switch c.GPU {
	case "":
	case GPUAMD:
		if c.Backend != BackendDMTCP || !abs(c.GPULib) {
			return errors.New("agent: an AMD engine runs under the dmtcp backend with libkfdreplay's absolute path")
		}
	default:
		return fmt.Errorf("agent: unknown GPU vendor %q", c.GPU)
	}
	return c.validateMode()
}

// validateBackend checks what the process tree's backend needs.
func (c Config) validateBackend() error {
	switch c.Backend {
	case "", BackendCRIU:
		if c.CRIU == "" {
			return errors.New("agent: the criu backend needs criu")
		}
	case BackendDMTCP:
		// TmpDir holds the coordinator's port, where the host finds a
		// coordinator this agent could not end (dmtcp.Tools.QuitLeft).
		if !abs(c.DMTCP.Plugin, c.DMTCP.TmpDir) {
			return errors.New("agent: the dmtcp backend needs the fdkeep plugin's and its TmpDir's absolute paths")
		}
	default:
		return fmt.Errorf("agent: unknown backend %q", c.Backend)
	}
	return nil
}

// validateMode checks what a snapshot or a restore needs.
func (c Config) validateMode() error {
	switch c.Mode {
	case ModeSnapshot:
		if len(c.Argv) == 0 || !abs(c.Log, c.Out) {
			return errors.New("agent: snapshot needs argv, log and out")
		}
	case ModeRestore:
		if !abs(c.Images, c.FS, c.Work) || c.Root < criu.PIDFloor || c.MaxID < c.Root {
			return errors.New("agent: restore needs images, fs, work, root and max_id")
		}
	default:
		return fmt.Errorf("agent: unknown mode %q", c.Mode)
	}
	return nil
}

// Results of the steps, shared with the host.
type (
	// Status answers "status" at any time.
	Status struct {
		Mode      string `json:"mode"`
		Step      string `json:"step"`
		EnginePID int    `json:"engine_pid"`
		Running   bool   `json:"running"`
		Exit      string `json:"exit,omitempty"`
		Failed    string `json:"failed,omitempty"`
	}
	// CUDAResult lists the processes whose CUDA state moved.
	CUDAResult struct {
		Owners  []int              `json:"owners"`
		Seconds float64            `json:"seconds"`
		Phases  map[string]float64 `json:"phases,omitempty"`
		Backend string             `json:"backend,omitempty"`
		// CUDA is the engine's libcuda version, when the driver API moved
		// the state (manifest.Hardware.CUDA).
		CUDA string `json:"cuda,omitempty"`
	}
	// FreezeResult is the stopped tree and how many of its open files and
	// mappings sit under each watched path.
	FreezeResult struct {
		Tree       criu.Tree      `json:"tree"`
		References map[string]int `json:"references"`
		// Coverage is what an AMD tree maps outside the snapshot
		// (rocm.Cover); the freeze fails when a file is not carried.
		Coverage *rocm.Coverage `json:"coverage,omitempty"`
	}
	// CUDARestoreArgs drive the restore's cuda step.
	CUDARestoreArgs struct {
		Owners     []int  `json:"owners"`
		Parallel   []int  `json:"parallel,omitempty"`
		Concurrent bool   `json:"concurrent,omitempty"`
		DeviceMap  string `json:"device_map"`
	}
	// DumpResult reports the CRIU dump.
	DumpResult struct {
		Seconds float64 `json:"seconds"`
		Version string  `json:"criu_version"`
	}
	// FSTree is one archived or installed tree.
	FSTree struct {
		Name    string `json:"name"`
		Path    string `json:"path"`
		Entries int    `json:"entries"`
		Bytes   int64  `json:"bytes"`
	}
	// FSResult reports the trees.
	FSResult struct {
		Trees   []FSTree `json:"trees"`
		Seconds float64  `json:"seconds"`
	}
	// IPCResult reports the cross-process memory step: whether the engine
	// runs under cuInterpose and why.
	IPCResult struct {
		Interposed bool   `json:"interposed"`
		Reason     string `json:"reason,omitempty"`
		// Participants are the processes the coordinator prepared.
		Participants []int   `json:"participants,omitempty"`
		Seconds      float64 `json:"seconds"`
	}
	// IPCRestoreArgs drive the restore's ipc step: the processes the
	// coordinator prepared, and the directory with its state,
	// interpose.GuestDir when empty.
	IPCRestoreArgs struct {
		Processes []int  `json:"processes"`
		Dir       string `json:"dir,omitempty"`
	}
	// RestoreResult reports the process restore, CRIU's or DMTCP's.
	RestoreResult struct {
		Tree    criu.Tree `json:"tree"`
		Seconds float64   `json:"seconds"`
	}
)

// Steps are the agent's fixed sequences. A step may be skipped, never
// repeated or run out of order; "status" is allowed at any time.
var Steps = map[string][]string{
	ModeSnapshot: {"ipc", "cuda", "freeze", "dump", "fs", "finish"},
	ModeRestore:  {"install-fs", "criu", "thaw", "cuda", "ipc"},
}

// Tool resolves a bare tool name through PATH and then the sbin
// directories images keep CRIU and cuda-checkpoint in (vLLM's image:
// /usr/local/sbin), which a container's PATH may lack.
func Tool(name string) string {
	if name == "" || strings.Contains(name, "/") {
		return name
	}
	if p, err := exec.LookPath(name); err == nil {
		return p
	}
	for _, dir := range []string{"/usr/local/sbin", "/usr/sbin", "/sbin"} {
		if info, err := os.Stat(filepath.Join(dir, name)); err == nil && info.Mode()&0o111 != 0 {
			return filepath.Join(dir, name)
		}
	}
	return name
}
