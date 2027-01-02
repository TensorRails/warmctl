package cli

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/TensorRails/warmctl/v2/internal/manifest"
	"github.com/TensorRails/warmctl/v2/internal/oci"
)

func TestParseSize(t *testing.T) {
	for in, want := range map[string]int64{"0": 0, "1048576": 1 << 20, "64MiB": 64 << 20, "512 KiB": 512 << 10, "2GiB": 2 << 30} {
		if got, err := parseSize(in); err != nil || got != want {
			t.Errorf("parseSize(%q) = %d, %v; want %d", in, got, err, want)
		}
	}
	for _, in := range []string{"", "64MB", "-1", "1.5GiB", "MiB", "9223372036854775807GiB"} {
		if _, err := parseSize(in); err == nil {
			t.Errorf("parseSize(%q) accepted", in)
		}
	}
}

// up checks a DMTCP snapshot behind a reference with the DMTCP the flags
// name, warmctl's own by default, not one on PATH. The missing directory
// stops up at that check, on any host.
func TestUpReferenceDMTCPTools(t *testing.T) {
	src, repo := t.TempDir(), "dir:"+filepath.Join(t.TempDir(), "q06")
	body := []byte("launch")
	if err := os.WriteFile(filepath.Join(src, "launch.json"), body, 0o644); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(body)
	m := manifest.Manifest{
		Schema: manifest.Schema, ID: "v1",
		Launch:  manifest.Launch{Ranks: 1, Argv: []string{"vllm", "serve", "/models/m"}},
		Process: manifest.Process{RootPID: 40000, Backend: manifest.BackendDMTCP},
		Weights: manifest.Weights{Ranks: []manifest.Rank{{}}},
		Files:   []manifest.File{{Path: "launch.json", Size: int64(len(body)), SHA256: hex.EncodeToString(sum[:])}},
	}
	m.Hardware.Row.ID, m.Hardware.Driver = "l40s-48gb", "580.196.11"
	if err := m.Write(filepath.Join(src, "manifest.json")); err != nil {
		t.Fatal(err)
	}
	var stdout, stderr bytes.Buffer
	if code := Run(context.Background(), []string{"push", src, repo}, &stdout, &stderr, "test"); code != 0 {
		t.Fatalf("push: exit %d, %q", code, stderr.String())
	}
	tools := filepath.Join(t.TempDir(), "dmtcp")
	args := []string{"up", "--mode", "in-place", "--listen", "127.0.0.1:0", "--run-dir", t.TempDir(),
		"--state-dir", t.TempDir(), "--dmtcp-dir", tools, repo}
	if code := Run(context.Background(), args, &stdout, &stderr, "test"); code != 1 ||
		!strings.Contains(stderr.String(), filepath.Join(tools, "dmtcp_launch")) {
		t.Fatalf("exit %d, %q", code, stderr.String())
	}
}

func TestSameFSAndDirectPull(t *testing.T) {
	base := t.TempDir()
	if !sameFS(filepath.Join(base, "nonexistent", "out"), filepath.Join(base, "state")) {
		t.Fatal("paths in the same TempDir reported different file systems")
	}
	src := filepath.Join(base, "src")
	smallSnapshot(t, src, "launch")
	ref := "dir:" + filepath.Join(base, "layout") + ":v1"
	if code, _, stderr := cli("push", src, ref, "--progress", "plain"); code != 0 {
		t.Fatalf("push: %d %s", code, stderr)
	}
	target, tag, err := openSource(context.Background(), ref, ociOptionsForTest())
	if err != nil {
		t.Fatal(err)
	}
	state, out := filepath.Join(base, "state"), filepath.Join(base, "out")
	got, pulled, err := pullFrom(context.Background(), target, tag, out, state, true, ociOptionsForTest())
	if err != nil || !pulled || got != out {
		t.Fatalf("direct pullFrom: %q %t %v", got, pulled, err)
	}
	if _, err := os.Stat(filepath.Join(out, "manifest.json")); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(state, "blobs")); !os.IsNotExist(err) {
		t.Fatalf("direct pull created blobs in state: %v", err)
	}
}

func ociOptionsForTest() oci.Options {
	return oci.Options{Log: func(string, ...any) {}}
}
