package cli

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strings"
	"syscall"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/accel"
	"github.com/TensorRails/warmctl/v2/internal/agent"
	"github.com/TensorRails/warmctl/v2/internal/cuda"
	"github.com/TensorRails/warmctl/v2/internal/dmtcp"
	"github.com/TensorRails/warmctl/v2/internal/docker"
	"github.com/TensorRails/warmctl/v2/internal/host"
	"github.com/TensorRails/warmctl/v2/internal/kfdreplay"
	"github.com/TensorRails/warmctl/v2/internal/restore"
	"github.com/TensorRails/warmctl/v2/internal/rocm"
	"github.com/TensorRails/warmctl/v2/internal/run"
)

// runDoctor checks what snapshots need from this host and prints one line
// per check.
func runDoctor(ctx context.Context, args []string, stdout, _ io.Writer) error {
	fs := newFlags("doctor")
	sock := fs.String("docker", docker.DefaultSocket, "Docker socket")
	var dirs list
	inPlace := fs.Bool("in-place", false, "check what build --in-place and up --in-place need in this container, "+
		"not Docker (the default without a Docker socket)")
	fs.Var(&dirs, "profile-dir", "extra directory of profile YAML files and a hardware.yaml (repeatable)")
	if err := flagsOnly(fs, args); err != nil {
		return err
	}
	failed := examine(ctx, *sock, *inPlace, dirs, stdout, func(mark, name, detail string) {
		fmt.Fprintf(stdout, "%s %-16s %s\n", mark, name, detail)
	})
	if failed > 0 {
		return fmt.Errorf("%d checks failed: see above", failed)
	}
	return nil
}

// examine runs doctor's checks, hands each to line and returns how many
// failed. The mode it checks goes to stdout.
func examine(ctx context.Context, sock string, inPlace bool, dirs []string, stdout io.Writer,
	line func(mark, name, detail string)) int {
	ctx, cancel := context.WithTimeout(ctx, time.Minute)
	defer cancel()
	failed := 0
	check := func(name string, ok bool, detail string) {
		mark := "ok  "
		if !ok {
			mark, failed = "FAIL", failed+1
		}
		line(mark, name, detail)
	}
	if accel.Host() == accel.AMD {
		doctorAMD(ctx, dirs, check, line)
		return failed
	}
	if inPlace || noSocket(sock) {
		doctorInPlace(ctx, sock, inPlace, dirs, stdout, check, line)
	} else {
		doctorDocker(ctx, sock, dirs, stdout, check, line)
	}
	check("kernel", true, host.Kernel())
	return failed
}

// noSocket is whether nothing is at sock. A socket no daemon answers on is
// a stopped Docker's: the Docker mode is checked, and fails.
func noSocket(sock string) bool {
	if sock == "" {
		sock = docker.DefaultSocket
	}
	_, err := os.Stat(sock)
	return errors.Is(err, os.ErrNotExist)
}

// doctorDocker checks the mode with Docker: CRIU in containers warmctl makes.
func doctorDocker(ctx context.Context, sock string, dirs []string, stdout io.Writer,
	check func(string, bool, string), line func(string, string, string)) {
	fmt.Fprintln(stdout, "mode: Docker")
	dk, err := docker.New(ctx, sock)
	switch {
	case err == nil:
		check("docker", true, fmt.Sprintf("%s (API %s)", dk.Version.Version, dk.Version.APIVersion))
	case errors.Is(err, syscall.ECONNREFUSED):
		check("docker", false, err.Error()+": start Docker, or check the mode without it with --in-place")
	default:
		check("docker", false, err.Error())
	}
	checkGPUs(ctx, dirs, check, line)
	disabled, err := host.IOUringDisabled()
	check("io_uring", err == nil && disabled == 2, fmt.Sprintf("kernel.io_uring_disabled=%d (snapshots need 2)", disabled))
	_, err = exec.LookPath("nvidia-ctk")
	check("nvidia-runtime", err == nil, "nvidia-ctk on PATH: "+fmt.Sprint(err == nil))
}

// container is what doctor looks at for the in-place mode besides the GPUs.
type container struct {
	// init is PID 1's name.
	init string
	// trees are what a run claims; free is whether no run has them now.
	trees []agent.Tree
	free  func() error
	dmtcp dmtcp.Tools
	// cuda names what moves the CUDA state.
	cuda    func() (string, error)
	ioUring func() (int, error)
}

// thisContainer is the container doctor runs in; tests replace it.
var thisContainer = func() container {
	comm, _ := os.ReadFile("/proc/1/comm")
	return container{
		init: strings.TrimSpace(string(comm)), trees: agent.DefaultTrees, free: run.CheckContainer,
		dmtcp: dmtcp.DefaultTools(), cuda: findCUDA, ioUring: host.IOUringDisabled,
	}
}

// findCUDA finds what the agent would checkpoint CUDA with (cuda.Select).
func findCUDA() (string, error) {
	d, err := cuda.NewDriver()
	if err == nil {
		return d.Name(), nil
	}
	helper := agent.Tool("cuda-checkpoint")
	if _, lookErr := exec.LookPath(helper); lookErr != nil {
		return "", fmt.Errorf("%w; and no cuda-checkpoint on PATH", err)
	}
	return helper, nil
}

// doctorInPlace checks the mode without Docker, build --in-place and up
// --in-place: DMTCP in this container (docs/dmtcp.md). It changes
// nothing here.
func doctorInPlace(ctx context.Context, sock string, asked bool, dirs []string, stdout io.Writer,
	check func(string, bool, string), line func(string, string, string)) {
	fmt.Fprintln(stdout, "mode: in place, without Docker (build --in-place, up --in-place)")
	c := thisContainer()
	if asked {
		line("skip", "docker", "not used in place")
	} else {
		mark, detail := noDocker(sock)
		line(mark, "docker", detail)
	}
	checkGPUs(ctx, dirs, check, line)
	result := func(name, ok string, err error) {
		if err != nil {
			ok = err.Error()
		}
		check(name, err == nil, ok)
	}
	result("dmtcp", "installed", c.dmtcp.Check())
	backend, err := c.cuda()
	result("cuda-checkpoint", backend, err)
	vllm, err := exec.LookPath("vllm")
	if err != nil {
		err = fmt.Errorf("%w: use an image with vLLM, such as the warmctl runtime image, "+
			"or put its environment on PATH", err)
	}
	result("vllm", vllm, err)
	for _, t := range c.trees {
		result("tree", t.Path+" can be claimed", run.CheckClaim(t.Path))
	}
	if err := c.free(); err != nil {
		line("warn", "in-place-run", err.Error())
	}
	if restore.IsInit(c.init) {
		check("init", true, "PID 1 is "+c.init)
	} else {
		line("warn", "init", fmt.Sprintf("PID 1 is %q, not a container init such as tini: a DMTCP snapshot does not "+
			"need one, a CRIU snapshot restored in place does", c.init))
	}
	if disabled, err := c.ioUring(); err == nil && disabled == 2 {
		check("io_uring", true, "kernel.io_uring_disabled=2")
	} else {
		line("warn", "io_uring", fmt.Sprintf("kernel.io_uring_disabled=%d: warmctl works around it, the engine runs "+
			"with UV_USE_IO_URING=0", disabled))
	}
	line("skip", "nvidia-runtime", "not used in place")
}

// noDocker is the docker line of an in-place check nobody asked for: a host
// where Docker is only stopped should not take it for the Docker mode.
func noDocker(sock string) (mark, detail string) {
	for _, name := range []string{"dockerd", "docker"} {
		if _, err := exec.LookPath(name); err == nil {
			return "warn", fmt.Sprintf("%s is installed, but there is no socket at %s: to use Docker, start it "+
				"(systemctl start docker) and run doctor again", name, sock)
		}
	}
	return "skip", fmt.Sprintf("no socket at %s: to use Docker, install and start it, or name its socket "+
		"with --docker", sock)
}

// checkGPUs lists the NVIDIA GPUs and finds their hardware row.
func checkGPUs(ctx context.Context, dirs []string, check func(string, bool, string),
	line func(string, string, string)) {
	gpus, err := host.Inventory(ctx)
	if err == nil {
		check("gpus", true, fmt.Sprintf("%d x %s, driver %s", len(gpus), gpus[0].Name, gpus[0].Driver))
		checkHardware(dirs, gpus, check, line)
	} else {
		check("gpus", false, err.Error())
	}
}

// checkHardware finds the hardware row of each GPU model of the host, as
// build does. A model without one only warns: a hardware.yaml next to the
// profile adds it.
func checkHardware(dirs []string, gpus []host.GPU, check func(string, bool, string),
	line func(string, string, string)) {
	table, err := profileLoader(dirs).Hardware()
	if err != nil {
		check("hardware", false, err.Error())
		return
	}
	for _, m := range hostModels(table, gpus) {
		if m.err != nil {
			line("warn", "hardware", m.err.Error()+"; add a row to a hardware.yaml next to the profile and pass "+
				"its directory with --profile-dir")
			continue
		}
		check("hardware", true, fmt.Sprintf("%s (%d x %s)", m.row.ID, m.count, m.name))
	}
}

// doctorAMD checks what AMD snapshots need: they run in place under DMTCP in
// the ROCm runtime image, without Docker, CRIU or the NVIDIA runtime.
func doctorAMD(ctx context.Context, dirs []string, check func(string, bool, string),
	line func(string, string, string)) {
	gpus, err := host.Inventory(ctx)
	if err == nil {
		check("gpus", true, fmt.Sprintf("%d x %s (%s), amdgpu %s", len(gpus), gpus[0].Name, gpus[0].Arch, gpus[0].Driver))
		checkHardware(dirs, gpus, check, line)
		note, err := rocm.Supported(gpus)
		switch {
		case err != nil:
			check("amd-support", false, err.Error())
		case note != "":
			line("warn", "amd-support", note)
		default:
			check("amd-support", true, "verified platform (docs/amd.md)")
		}
	} else {
		check("gpus", false, err.Error())
	}
	_, inImage, err := run.ReadRuntime(run.RuntimeFile)
	check("runtime-image", err == nil && inImage, "ROCm runtime image marker "+run.RuntimeFile+": "+fmt.Sprint(inImage))
	if err := dmtcp.DefaultTools().Check(); err != nil {
		check("dmtcp", false, err.Error())
	} else {
		check("dmtcp", true, "installed")
	}
	if lib, err := kfdreplay.Locate(); err != nil {
		check("libkfdreplay", false, err.Error())
	} else {
		check("libkfdreplay", true, fmt.Sprintf("%s at %s", orResearch(lib.Version), lib.Path))
	}
	check("kernel", true, host.Kernel())
}

func orResearch(v string) string {
	if v == "" {
		return "research build"
	}
	return v
}
