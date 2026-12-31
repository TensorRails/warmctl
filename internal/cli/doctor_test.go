package cli

import (
	"bytes"
	"context"
	"errors"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/TensorRails/warmctl/v2/internal/agent"
	"github.com/TensorRails/warmctl/v2/internal/dmtcp"
	"github.com/TensorRails/warmctl/v2/internal/runtimefs"
)

func program(t *testing.T, dir, name string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, name), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
}

// usePod makes doctor see a container where the in-place mode works, with
// io_uring on as on a RunPod host, but for PID 1 and what change changes.
// It returns the directory that is the whole PATH.
func usePod(t *testing.T, init string, change func(*container)) string {
	t.Helper()
	bin, tools := t.TempDir(), t.TempDir()
	program(t, bin, "vllm")
	for _, name := range []string{"dmtcp_launch", "dmtcp_command", "dmtcp_restart", "dmtcp_coordinator", "fdkeep.so"} {
		program(t, tools, name)
	}
	t.Setenv("PATH", bin)
	root := t.TempDir()
	c := container{
		init:    init,
		free:    func() error { return nil },
		dmtcp:   dmtcp.Tools{Dir: tools, Plugin: filepath.Join(tools, "fdkeep.so")},
		cuda:    func() (string, error) { return "driver (CUDA 13.0)", nil },
		ioUring: func() (int, error) { return 0, nil },
	}
	for _, name := range []string{"workspace", "tmp", "shm"} {
		dir := filepath.Join(root, name)
		if err := os.Mkdir(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		c.trees = append(c.trees, agent.Tree{Name: name, Path: dir})
	}
	if change != nil {
		change(&c)
	}
	old := thisContainer
	thisContainer = func() container { return c }
	t.Cleanup(func() { thisContainer = old })
	return bin
}

func doctor(args ...string) (int, string, string) {
	var stdout, stderr bytes.Buffer
	code := Run(context.Background(), append([]string{"doctor"}, args...), &stdout, &stderr, "test")
	return code, stdout.String(), stderr.String()
}

// Without a Docker socket doctor checks the in-place mode and fails only on
// what that mode cannot run without.
func TestDoctorInPlace(t *testing.T) {
	for _, c := range []struct {
		name, init string
		change     func(*container)
		code       int
		want       []string
	}{
		{"a RunPod pod", "docker-init", nil, 0, []string{"ok   init             PID 1 is docker-init",
			"warn io_uring         kernel.io_uring_disabled=0: warmctl works around it", "ok   dmtcp ", "ok   vllm "}},
		{"io_uring disabled", "tini", func(c *container) { c.ioUring = func() (int, error) { return 2, nil } }, 0,
			[]string{"ok   io_uring "}},
		{"no container init", "bash", nil, 0, []string{`warn init             PID 1 is "bash"`}},
		{"another run", "tini", func(c *container) { c.free = func() error { return errors.New("another run") } }, 0,
			[]string{"warn in-place-run     another run"}},
		{"no DMTCP", "tini", func(c *container) { c.dmtcp.Dir = "/none" }, 1, []string{"FAIL dmtcp "}},
		{"no CUDA checkpoint", "tini", func(c *container) {
			c.cuda = func() (string, error) { return "", errors.New("no libcuda") }
		}, 1, []string{"FAIL cuda-checkpoint  no libcuda"}},
		{"a volume at /workspace", "tini", func(c *container) {
			_ = os.Mkdir(filepath.Join(c.trees[0].Path, ".cache"), 0o755)
		}, 1, []string{"FAIL tree ", "holds files no warmctl run left there (.cache;", "error: 1 checks failed"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			useGPUs(t, "NVIDIA L40S")
			usePod(t, c.init, c.change)
			code, out, errs := doctor("--docker", filepath.Join(t.TempDir(), "none.sock"))
			if code != c.code {
				t.Errorf("exit %d, want %d:\n%s%s", code, c.code, out, errs)
			}
			for _, want := range append(c.want, "mode: in place", "skip docker ", "skip nvidia-runtime ") {
				if !strings.Contains(out+errs, want) {
					t.Errorf("want %q in\n%s%s", want, out, errs)
				}
			}
			for _, tree := range thisContainer().trees {
				if _, err := os.Stat(filepath.Join(tree.Path, runtimefs.Mark)); err == nil {
					t.Errorf("doctor claimed %s", tree.Path)
				}
			}
		})
	}
}

func TestDoctorNoVLLM(t *testing.T) {
	useGPUs(t, "NVIDIA L40S")
	bin := usePod(t, "tini", nil)
	os.Remove(filepath.Join(bin, "vllm"))
	if code, out, _ := doctor("--in-place"); code != 1 || !strings.Contains(out, "FAIL vllm ") {
		t.Errorf("exit %d:\n%s", code, out)
	}
}

// Docker installed but without its socket is likely a stopped one: the
// in-place check says so. A socket nobody answers on is one surely.
func TestDoctorDockerStopped(t *testing.T) {
	useGPUs(t, "NVIDIA L40S")
	bin := usePod(t, "systemd", nil)
	program(t, bin, "dockerd")
	sock := shortSocket(t)
	code, out, _ := doctor("--docker", sock)
	if code != 0 || !strings.Contains(out, "mode: in place") ||
		!strings.Contains(out, "warn docker           dockerd is installed, but there is no socket at "+sock) {
		t.Errorf("no socket: exit %d\n%s", code, out)
	}
	l, err := net.ListenUnix("unix", &net.UnixAddr{Name: sock, Net: "unix"})
	if err != nil {
		t.Fatal(err)
	}
	l.SetUnlinkOnClose(false)
	l.Close()
	code, out, _ = doctor("--docker", sock)
	if code != 1 || !strings.HasPrefix(out, "mode: Docker\nFAIL docker ") ||
		!strings.Contains(out, "start Docker, or check the mode without it with --in-place") {
		t.Errorf("a dead socket: exit %d\n%s", code, out)
	}
}

// A host where Docker answers gets the Docker checks, unless --in-place asks.
func TestDoctorDocker(t *testing.T) {
	useGPUs(t, "NVIDIA L40S")
	bin := usePod(t, "systemd", nil)
	program(t, bin, "nvidia-ctk")
	sock := shortSocket(t)
	l, err := net.Listen("unix", sock)
	if err != nil {
		t.Fatal(err)
	}
	srv := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"Version":"28.0.0","ApiVersion":"1.48","MinAPIVersion":"1.24","Os":"linux"}`))
	})}
	go func() { _ = srv.Serve(l) }()
	t.Cleanup(func() { srv.Close() })
	_, out, _ := doctor("--docker", sock)
	for _, want := range []string{"mode: Docker\n", "ok   docker           28.0.0 (API 1.48)", "(snapshots need 2)",
		"ok   nvidia-runtime "} {
		if !strings.Contains(out, want) {
			t.Errorf("want %q in\n%s", want, out)
		}
	}
	if strings.Contains(out, "dmtcp") || strings.Contains(out, "tree") {
		t.Errorf("in-place checks in the Docker mode:\n%s", out)
	}
	code, out, _ := doctor("--docker", sock, "--in-place")
	if code != 0 || !strings.Contains(out, "mode: in place") || !strings.Contains(out, "skip docker           not used") {
		t.Errorf("--in-place: exit %d\n%s", code, out)
	}
}

// shortSocket is a socket path within the 104 bytes macOS allows.
func shortSocket(t *testing.T) string {
	t.Helper()
	dir, err := os.MkdirTemp("", "wd")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(dir) })
	return filepath.Join(dir, "d.sock")
}
