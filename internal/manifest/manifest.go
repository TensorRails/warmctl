// Package manifest defines manifest.json, the one description of a snapshot.
// A restore reads everything it needs from it and never derives a launch
// from code: the effective profile, the argv and environment the donor ran,
// the hardware it ran on, the processes that own CUDA state, the files of
// the snapshot and, per rank, how the weights pool was exported.
package manifest

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/profile"
)

// Schema identifies manifest.json. A snapshot of AMD GPUs carries
// SchemaROCm instead: releases before AMD support refuse to read it, so that
// one of them, choosing among a repository's snapshots, skips the AMD ones
// rather than picks one it cannot restore.
const (
	Schema     = "warmctl.snapshot/v2"
	SchemaROCm = "warmctl.snapshot/v2-rocm"
)

// Manifest is manifest.json.
type Manifest struct {
	Schema    string          `json:"schema"`
	ID        string          `json:"id"`
	CreatedAt time.Time       `json:"created_at"`
	Tool      string          `json:"warmctl"`
	Profile   profile.Profile `json:"profile"`
	Launch    Launch          `json:"launch"`
	Hardware  Hardware        `json:"hardware"`
	Process   Process         `json:"process"`
	Files     []File          `json:"files"`
	Weights   Weights         `json:"weights"`
	Canary    *Canary         `json:"canary,omitempty"`
}

// Launch is the engine launch exactly as the donor ran it.
type Launch struct {
	Image string `json:"image"`
	// Model is the served name requests use.
	Model string `json:"model"`
	// ModelDir is the donor host's model directory.
	ModelDir     string            `json:"model_dir"`
	ModelSHA256  string            `json:"model_sha256"`
	Argv         []string          `json:"argv"`
	Env          map[string]string `json:"env"`
	CaptureSizes []int             `json:"capture_sizes"`
	Ranks        int               `json:"ranks"`
	// ReloadWaits says the engine's adapter waits for a weights part whose
	// file is not there yet, so up wakes it while the snapshot still arrives.
	ReloadWaits bool `json:"reload_waits,omitempty"`
}

// GPU is one device of the donor, in rank order.
type GPU struct {
	Rank      int    `json:"rank"`
	Index     int    `json:"index"`
	UUID      string `json:"uuid"`
	PCIBusID  string `json:"pci_bus_id"`
	Name      string `json:"name"`
	MemoryMiB int64  `json:"memory_mib"`
	// Device is the node the donor's processes opened, /dev/nvidiaN (on AMD
	// the render node, /dev/dri/renderDN); a receiver's GPU of the same rank
	// may have another number.
	Device string `json:"device,omitempty"`
	// An AMD GPU's ISA (gfx950), the kernel's gpu_id for it and its
	// firmware (MEC and SDMA versions), which a restore must match.
	Arch     string `json:"arch,omitempty"`
	KFDGPUID uint64 `json:"kfd_gpu_id,omitempty"`
	Firmware string `json:"firmware,omitempty"`
}

// Hardware is what a restore host has to match.
type Hardware struct {
	Row            profile.Hardware `json:"row"`
	GPUs           []GPU            `json:"gpus"`
	Topology       string           `json:"topology"`
	TopologySHA256 string           `json:"topology_sha256"`
	Driver         string           `json:"driver"`
	Kernel         string           `json:"kernel"`
	CPUFlags       []string         `json:"cpu_flags"`
	VLLM           string           `json:"vllm"`
	CRIU           string           `json:"criu"`
	CUDACheckpoint string           `json:"cuda_checkpoint"`
	// CUDA is the version of the libcuda the engine ran, "13.5": the host's
	// or the image's forward-compatible one. Empty in snapshots older than
	// the field and in those moved with the cuda-checkpoint program.
	CUDA string `json:"cuda,omitempty"`
	// Fabric is true when the donor GPUs had an active NVLink fabric
	// (nvidia-fabricmanager). A snapshot built with an active fabric fails
	// on a host without one (Fabric vaspace object not available on wake);
	// a snapshot built without it restores on both.
	Fabric bool `json:"fabric,omitempty"`
	// DriverPortable: built with the driver's version check off, so the
	// snapshot restores under any release of the same driver branch.
	// DriverFiles are the host driver libraries the dump maps, kept under
	// driver/ and mounted back at these paths under another release.
	DriverPortable bool     `json:"driver_portable,omitempty"`
	DriverFiles    []string `json:"driver_files,omitempty"`
	// Vendor is VendorAMD for a snapshot of AMD GPUs; empty is NVIDIA, as
	// every snapshot before AMD support. GPUCheckpoint names what moved an
	// AMD process's GPU state ("libkfdreplay 0.1.1"), as CUDACheckpoint
	// does for NVIDIA; ROCm is the GPU runtime the engine ran.
	Vendor        string `json:"vendor,omitempty"`
	GPUCheckpoint string `json:"gpu_checkpoint,omitempty"`
	ROCm          *ROCm  `json:"rocm,omitempty"`
}

// GPU vendors, as Hardware.Vendor names them.
const (
	VendorNVIDIA = "nvidia"
	VendorAMD    = "amd"
)

// VendorName is the vendor of the snapshot's GPUs; snapshots older than the
// field are NVIDIA's.
func (h Hardware) VendorName() string {
	if h.Vendor == "" {
		return VendorNVIDIA
	}
	return h.Vendor
}

// ROCm is the AMD GPU runtime the donor's engine ran, as its workers
// reported it.
type ROCm struct {
	// HIP is torch.version.hip; Runtime the ROCm userspace's version (the
	// TheRock wheels' or /opt/rocm's).
	HIP     string `json:"hip,omitempty"`
	Runtime string `json:"runtime,omitempty"`
}

// DriverBranch is the branch of an NVIDIA driver version: 580 of 580.173.02.
func DriverBranch(v string) string {
	if i := strings.IndexByte(v, '.'); i > 0 {
		return v[:i]
	}
	return v
}

// Owner is a process of the dumped tree that holds CUDA state. Rank is -1
// for the engine core and the API server.
type Owner struct {
	PID        int    `json:"pid"`
	StartTicks uint64 `json:"start_ticks"`
	Rank       int    `json:"rank"`
	Role       string `json:"role"`
}

// Process describes the dumped process tree.
type Process struct {
	// Backend dumped the tree: criu (empty in older snapshots) or dmtcp, whose
	// PIDs here are DMTCP's virtual ones.
	Backend             string   `json:"backend,omitempty"`
	RootPID             int      `json:"root_pid"`
	MaxID               int      `json:"max_id"`
	PIDFloor            int      `json:"pid_floor"`
	NeedsModel          bool     `json:"needs_model"`
	Owners              []Owner  `json:"cuda_owners"`
	VisibleUUIDs        []string `json:"visible_uuids"`
	CollectivesDetached bool     `json:"collectives_detached"`
	NCCLMode            string   `json:"nccl_mode"`
	EngineURL           string   `json:"engine_url"`
	// IPC is "interpose" when the engine ran under cuInterpose: the restore
	// mounts the snapshot's ipc/ where the donor had the build and runs the
	// coordinator after the CUDA restore.
	IPC string `json:"ipc,omitempty"`
	// IPCProcesses are the processes the coordinator prepared and restores.
	IPCProcesses []int `json:"ipc_processes,omitempty"`
	// IPCBuild is where a DMTCP engine mapped the cuInterpose build from:
	// nothing mounts the snapshot's copy for it, so the restoring pod must
	// have the same build there.
	IPCBuild string `json:"ipc_build,omitempty"`
	// On AMD: GPUState is what moved the GPU state (GPUStateKFDReplay), in
	// the engine's processes themselves; GPULib the library they mapped,
	// which a restart maps again from the same file; GPUOwners the
	// processes that held the GPU; GPUMaxWptr the most packets any GPU
	// queue had taken, which the restore replays to bring the queue back.
	GPUState   string      `json:"gpu_state,omitempty"`
	GPULib     *MappedFile `json:"gpu_lib,omitempty"`
	GPUOwners  []Owner     `json:"gpu_owners,omitempty"`
	GPUMaxWptr uint64      `json:"gpu_max_wptr,omitempty"`
	// Mapped are files outside the snapshot that DMTCP reopens from the receiver
	// filesystem, including model shards and external volume files.
	Mapped []MappedFile `json:"mapped,omitempty"`
}

// GPUStateKFDReplay is Process.GPUState of an AMD snapshot.
const GPUStateKFDReplay = "libkfdreplay"

// MappedFile is a file a restore needs at the same path with the same size
// and modification time (DMTCP maps unmodified file areas from the file).
type MappedFile struct {
	Path    string `json:"path"`
	Size    int64  `json:"size"`
	MtimeNS int64  `json:"mtime_ns"`
	SHA256  string `json:"sha256,omitempty"`
	Version string `json:"version,omitempty"`
}

// Snapshot backends, as Process.Backend names them.
const (
	BackendCRIU  = "criu"
	BackendDMTCP = "dmtcp"
)

// BackendName is the backend that dumped the tree; snapshots older than the
// field are CRIU's.
func (p Process) BackendName() string {
	if p.Backend == "" {
		return BackendCRIU
	}
	return p.Backend
}

// File is one member of the snapshot directory, relative to it.
type File struct {
	Path   string `json:"path"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256"`
	Role   string `json:"role"`
	Root   string `json:"root,omitempty"`
	// Encoding is how the snapshot directory stores the file: "" as it is,
	// or EncodingZframes, zstd frames (internal/zframes) whose end offsets
	// are Frames, their bytes in Split planes (2 for 16-bit weights). Size
	// and SHA256 are always the file's own.
	Encoding string  `json:"encoding,omitempty"`
	Frames   []int64 `json:"frames,omitempty"`
	Split    int     `json:"split,omitempty"`
}

// EncodingZframes stores a file as independent zstd frames of zframes.Size
// bytes of it each.
const EncodingZframes = "zstd-frames-32m"

// Stored is how many bytes the snapshot directory holds of f.
func (f File) Stored() int64 {
	if f.Encoding == "" || len(f.Frames) == 0 {
		return f.Size
	}
	return f.Frames[len(f.Frames)-1]
}

// File roles.
const (
	RoleCRIU      = "criu"
	RoleRuntimeFS = "runtimefs"
	RoleFSMeta    = "runtimefs-meta"
	RoleRemaps    = "remaps"
	RoleJITCache  = "jitcache"
	RoleWeights   = "weights"
	RoleHostTable = "host-table"
	RoleAdapter   = "adapter"
	RoleIPC       = "ipc"
	RoleDriver    = "driver"
)

// Allocation is one entry of the sleep-mode allocator's weights pool: the
// virtual address it must come back at, its size and where its bytes sit in
// the rank's part stream.
type Allocation struct {
	Index  int    `json:"index"`
	Ptr    string `json:"ptr"`
	Bytes  int64  `json:"bytes"`
	Tag    string `json:"tag"`
	Part   int    `json:"part"`
	Offset int64  `json:"offset"`
	// Sum is the allocation's fingerprint read from donor device memory:
	// sum, sum of squares and position-weighted sum of its bytes.
	Sum [3]int64 `json:"sum"`
}

// Part is one exported file. The parts of a rank, concatenated in order,
// are its pool stream: every allocation's bytes in address order.
type Part struct {
	Index  int    `json:"index"`
	Path   string `json:"path"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256"`
}

// Fingerprint totals a rank's allocation fingerprints, for the record.
type Fingerprint struct {
	Sum         [3]int64 `json:"sum"`
	Allocations int      `json:"allocations"`
	Bytes       int64    `json:"bytes"`
}

// HostTable is a pinned host table released before the dump.
type HostTable struct {
	Name  string `json:"name"`
	Bytes int64  `json:"bytes"`
	Parts []Part `json:"parts"`
}

// Rank is one worker's export.
type Rank struct {
	Rank        int          `json:"rank"`
	Allocations []Allocation `json:"allocations"`
	Parts       []Part       `json:"parts"`
	Fingerprint Fingerprint  `json:"fingerprint"`
	HostTables  []HostTable  `json:"host_tables,omitempty"`
}

// Weights is the whole export.
type Weights struct {
	PartBytes int64  `json:"part_bytes"`
	Ranks     []Rank `json:"ranks"`
}

// Row is one generated sequence: token IDs and their logprobs.
type Row struct {
	Tokens   []int     `json:"tokens"`
	Logprobs []float64 `json:"logprobs"`
}

// Canary is a miss and a hit of the same token-ID prompt: the donor's
// baseline, and what a restored engine must reproduce.
type Canary struct {
	PromptTokens int     `json:"prompt_tokens"`
	MaxTokens    int     `json:"max_tokens"`
	Miss         Row     `json:"miss"`
	Hit          Row     `json:"hit"`
	MissCached   int     `json:"miss_cached_tokens"`
	HitCached    int     `json:"hit_cached_tokens"`
	MissSeconds  float64 `json:"miss_seconds"`
	HitSeconds   float64 `json:"hit_seconds"`
}

var digestPattern = regexp.MustCompile(`^[0-9a-f]{64}$`)

// IsDigest reports a lowercase hex SHA-256.
func IsDigest(s string) bool { return digestPattern.MatchString(s) }

// Read loads and validates manifest.json.
func Read(name string) (Manifest, error) {
	var m Manifest
	raw, err := os.ReadFile(name)
	if err != nil {
		return m, err
	}
	if err := json.Unmarshal(raw, &m); err != nil {
		return m, fmt.Errorf("%s: %w", name, err)
	}
	return m, m.Validate()
}

// Write stores the manifest atomically.
func (m Manifest) Write(name string) error {
	if err := m.Validate(); err != nil {
		return err
	}
	raw, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(name), ".manifest-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	_, err = tmp.Write(append(raw, '\n'))
	if err == nil {
		err = tmp.Sync()
	}
	if closeErr := tmp.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		return err
	}
	if err := os.Chmod(tmp.Name(), 0o644); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), name)
}

// Validate checks what a restore depends on.
func (m Manifest) Validate() error {
	switch {
	case m.Schema == Schema && m.Hardware.Vendor == "":
	case m.Schema == SchemaROCm && m.Hardware.Vendor == VendorAMD:
	case m.Schema == Schema || m.Schema == SchemaROCm:
		return fmt.Errorf("manifest schema %s does not go with GPU vendor %q", m.Schema, m.Hardware.Vendor)
	default:
		return fmt.Errorf("manifest schema %q, want %s or %s", m.Schema, Schema, SchemaROCm)
	}
	if m.ID == "" || m.Launch.Ranks < 1 || len(m.Launch.Argv) < 3 || m.Process.RootPID < 1 {
		return errors.New("manifest: id, launch and process are required")
	}
	files := map[string]File{}
	for _, f := range m.Files {
		if f.Path == "" || path.IsAbs(f.Path) || path.Clean(f.Path) != f.Path || f.Path == "." {
			return fmt.Errorf("manifest: file path %q is not clean and relative", f.Path)
		}
		if _, dup := files[f.Path]; dup {
			return fmt.Errorf("manifest: file %s listed twice", f.Path)
		}
		if !IsDigest(f.SHA256) || f.Size < 0 {
			return fmt.Errorf("manifest: file %s has no digest", f.Path)
		}
		files[f.Path] = f
	}
	if len(m.Weights.Ranks) != m.Launch.Ranks {
		return fmt.Errorf("manifest: %d weight ranks for %d launch ranks", len(m.Weights.Ranks), m.Launch.Ranks)
	}
	for i, r := range m.Weights.Ranks {
		if err := r.validate(i, files); err != nil {
			return err
		}
	}
	return nil
}

func (r Rank) validate(index int, files map[string]File) error {
	if r.Rank != index {
		return fmt.Errorf("manifest: rank %d at position %d", r.Rank, index)
	}
	if err := r.validateParts(files); err != nil {
		return err
	}
	if err := r.validateAllocations(); err != nil {
		return err
	}
	return r.validateHostTables(files)
}

func (r Rank) validateParts(files map[string]File) error {
	for i, p := range r.Parts {
		if p.Index != i {
			return fmt.Errorf("manifest: rank %d part %d at position %d", r.Rank, p.Index, i)
		}
		listed, ok := files[p.Path]
		if !ok || listed.SHA256 != p.SHA256 || listed.Size != p.Size {
			return fmt.Errorf("manifest: rank %d part %s is not a listed file", r.Rank, p.Path)
		}
	}
	return nil
}

func (r Rank) validateAllocations() error {
	var stream int64
	for _, p := range r.Parts {
		stream += p.Size
	}
	for i, a := range r.Allocations {
		if a.Index != i || a.Bytes < 0 || a.Offset < 0 || a.Part < 0 || a.Part >= len(r.Parts) {
			return fmt.Errorf("manifest: rank %d allocation %d is malformed", r.Rank, i)
		}
		if a.Bytes > 0 && a.Offset >= r.Parts[a.Part].Size {
			return fmt.Errorf("manifest: rank %d allocation %s starts outside its part", r.Rank, a.Ptr)
		}
		if r.streamStart(a)+a.Bytes > stream {
			return fmt.Errorf("manifest: rank %d allocation %s runs past the pool stream", r.Rank, a.Ptr)
		}
	}
	return nil
}

func (r Rank) validateHostTables(files map[string]File) error {
	for _, t := range r.HostTables {
		for _, p := range t.Parts {
			if listed, ok := files[p.Path]; !ok || listed.SHA256 != p.SHA256 {
				return fmt.Errorf("manifest: rank %d host table %s part %s is not a listed file", r.Rank, t.Name, p.Path)
			}
		}
	}
	return nil
}

func (r Rank) streamStart(a Allocation) int64 {
	var start int64
	for _, p := range r.Parts[:a.Part] {
		start += p.Size
	}
	return start + a.Offset
}

// File finds a listed file.
func (m Manifest) File(name string) (File, bool) {
	for _, f := range m.Files {
		if f.Path == name {
			return f, true
		}
	}
	return File{}, false
}

// Bytes is the size of every listed file.
func (m Manifest) Bytes() int64 {
	var n int64
	for _, f := range m.Files {
		n += f.Size
	}
	return n
}

// StoredBytes is how many bytes the snapshot directory holds.
func (m Manifest) StoredBytes() int64 {
	var n int64
	for _, f := range m.Files {
		n += f.Stored()
	}
	return n
}

// Encoded says whether any file is stored encoded: such a snapshot restores
// from a decoded local copy (restore.Stage).
func (m Manifest) Encoded() bool {
	for _, f := range m.Files {
		if f.Encoding != "" {
			return true
		}
	}
	return false
}

// WeightBytes is the size of the exported pools.
func (m Manifest) WeightBytes() int64 {
	var n int64
	for _, r := range m.Weights.Ranks {
		for _, p := range r.Parts {
			n += p.Size
		}
	}
	return n
}

// LaunchLane are the files a restore reads before its receiver starts: the
// adapter and the cuInterpose build it mounts, the donor's driver libraries.
func (m Manifest) LaunchLane() []File {
	var out []File
	for _, f := range m.Files {
		if f.Role == RoleAdapter || f.Role == RoleIPC || f.Role == RoleDriver {
			out = append(out, f)
		}
	}
	return out
}

// FirstLane are the files a restore needs before the weights: everything
// but the exported parts.
func (m Manifest) FirstLane() []File {
	var out []File
	for _, f := range m.Files {
		if f.Role != RoleWeights && f.Role != RoleHostTable {
			out = append(out, f)
		}
	}
	return out
}

// WeightLane are the exported parts and host tables, in rank order.
func (m Manifest) WeightLane() []File {
	var out []File
	for _, f := range m.Files {
		if f.Role == RoleWeights || f.Role == RoleHostTable {
			out = append(out, f)
		}
	}
	return out
}
