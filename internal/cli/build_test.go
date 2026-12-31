package cli

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/TensorRails/warmctl/v2/internal/run"
)

func smallModel(t *testing.T) string {
	t.Helper()
	dir := filepath.Join(t.TempDir(), "My-Llama")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// The profile printed for a model's directory is a profile file: it resolves
// to the same launch, and prints the same again.
func TestBuildPrintProfile(t *testing.T) {
	code, printed, stderr := cli("build", smallModel(t), "--print-profile", "--set", "env.A=1", "--",
		"--max-model-len", "32768", "--tensor-parallel-size", "2", "--trust-remote-code")
	if code != 0 || strings.Contains(printed, "no-trust") {
		t.Fatalf("exit %d: %s%s", code, stderr, printed)
	}
	file := filepath.Join(t.TempDir(), "my.yaml")
	if err := os.WriteFile(file, []byte(printed), 0o644); err != nil {
		t.Fatal(err)
	}
	code, argv, stderr := cli("profile", "argv", file)
	if code != 0 || !strings.Contains(argv, "--max-model-len 32768") || !strings.Contains(argv, "--tensor-parallel-size 2") ||
		strings.Contains(argv, "kv-cache-memory-bytes") {
		t.Fatalf("exit %d: %s%s\n%s", code, argv, stderr, printed)
	}
	if _, again, _ := cli("build", file, "--print-profile"); again != printed {
		t.Errorf("printed again:\n%s\nwas:\n%s", again, printed)
	}
}

func TestBuildUnknownProfile(t *testing.T) {
	useGPUs(t, "NVIDIA L40S")
	t.Chdir(t.TempDir())
	if err := os.Mkdir("local", 0o755); err != nil {
		t.Fatal(err)
	}
	for what, want := range map[string]string{
		"qwen3-8b":      "for this host's NVIDIA L40S: qwen3-8b-l40s-tp1",
		"Qwen/Qwen3-8B": "for this host's NVIDIA L40S: qwen3-8b-l40s-tp1",
		"nosuch":        "a model's directory needs none",
		"local":         "write ./local",
		"./local":       "no config.json",
	} {
		if code, _, stderr := cli("build", what); code != 1 || !strings.Contains(stderr, want) {
			t.Errorf("%s: exit %d, %q", what, code, stderr)
		}
	}
}

// What build can see at once stops it before Docker or a GPU is used.
func TestBuildChecksFirst(t *testing.T) {
	model, state := smallModel(t), t.TempDir()
	if err := os.MkdirAll(filepath.Join(state, "snapshots", "my-llama"), 0o755); err != nil {
		t.Fatal(err)
	}
	if code, _, stderr := cli("build", model, "--mode", "host", "--state-dir", state); code != 1 ||
		!strings.Contains(stderr, "snapshots/my-llama already exists") {
		t.Errorf("exit %d, %q", code, stderr)
	}
	blob := filepath.Join(t.TempDir(), "blob")
	if err := os.WriteFile(blob, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("config.json", filepath.Join(model, "inside")); err != nil {
		t.Fatal(err)
	}
	if err := run.CheckLinks(model); err != nil {
		t.Errorf("a link inside the directory: %v", err)
	}
	if err := os.Symlink(blob, filepath.Join(model, "w.safetensors")); err != nil {
		t.Fatal(err)
	}
	if code, _, stderr := cli("build", model, "--mode", "host", "--state-dir", state); code != 1 ||
		!strings.Contains(stderr, "outside the model directory") {
		t.Errorf("exit %d, %q", code, stderr)
	}
}

func TestBuildImageFlag(t *testing.T) {
	model := smallModel(t)
	pinned := "vllm/vllm-openai:v0.36.0@sha256:" + strings.Repeat("a", 64)
	code, printed, stderr := cli("build", model, "--image", pinned, "--print-profile")
	if code != 0 || !strings.Contains(printed, "image: "+pinned) {
		t.Fatalf("pinned --image: exit %d, stdout=%q stderr=%q", code, printed, stderr)
	}
	if code, _, stderr := cli("build", model, "--image", "vllm/vllm-openai:v0.36.0", "--print-profile"); code == 0 ||
		!strings.Contains(stderr, "pinned") {
		t.Errorf("unpinned --image: exit %d, %q", code, stderr)
	}
	if code, _, stderr := cli("build", model, "--image", pinned, "--in-place", "--output", filepath.Join(t.TempDir(), "s")); code == 0 ||
		!strings.Contains(stderr, "in this container") {
		t.Errorf("--image in place: exit %d, %q", code, stderr)
	}
}
