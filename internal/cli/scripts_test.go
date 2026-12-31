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
	"github.com/TensorRails/warmctl/v2/internal/store"
)

// smallSnapshot writes a snapshot of one file and returns the file's digest.
func smallSnapshot(t *testing.T, dir, content string) string {
	t.Helper()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "launch.json"), []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256([]byte(content))
	digest := hex.EncodeToString(sum[:])
	m := manifest.Manifest{
		Schema: manifest.Schema, ID: "small",
		Launch:  manifest.Launch{Ranks: 1, Argv: []string{"vllm", "serve", "/models/m"}},
		Process: manifest.Process{RootPID: 40000},
		Weights: manifest.Weights{Ranks: []manifest.Rank{{}}},
		Files:   []manifest.File{{Path: "launch.json", Size: int64(len(content)), SHA256: digest}},
	}
	if err := m.Write(filepath.Join(dir, "manifest.json")); err != nil {
		t.Fatal(err)
	}
	return digest
}

func cli(args ...string) (int, string, string) {
	var stdout, stderr bytes.Buffer
	code := Run(context.Background(), args, &stdout, &stderr, "test")
	return code, stdout.String(), stderr.String()
}

// DIR=$(warmctl pull REF) gets the directory and nothing else.
func TestPullStdout(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	base := t.TempDir()
	snap, ref, out := filepath.Join(base, "snap"), "dir:"+filepath.Join(base, "layout")+":v1", filepath.Join(base, "out")
	smallSnapshot(t, snap, "launch")
	if code, stdout, stderr := cli("push", snap, ref, "--progress", "plain"); code != 0 {
		t.Fatalf("push: exit %d: %s%s", code, stdout, stderr)
	}
	code, stdout, stderr := cli("pull", ref, "--state-dir", filepath.Join(base, "state"), "--output", out,
		"--progress", "jsonl")
	if code != 0 || stdout != out+"\n" {
		t.Fatalf("pull: exit %d, stdout %q, stderr %s", code, stdout, stderr)
	}
	if !strings.HasPrefix(stderr, "{") {
		t.Errorf("no JSON progress on stderr: %q", stderr)
	}
}

func TestProgressRefused(t *testing.T) {
	for _, args := range [][]string{{"pull", "m"}, {"push", "s", "m"}, {"mirror", "m", "dir:/nosuch"}} {
		if code, _, stderr := cli(append(args, "--progress", "fancy")...); code != 2 ||
			!strings.Contains(stderr, "fancy") {
			t.Errorf("%v: exit %d, %q", args, code, stderr)
		}
	}
}

// gc keeps the blobs of a snapshot whose path has spaces, and images lists it.
func TestSnapshotPathWithSpace(t *testing.T) {
	state, snap := t.TempDir(), filepath.Join(t.TempDir(), "my  models", "small")
	kept, loose := smallSnapshot(t, snap, "launch"), strings.Repeat("ab", 32)
	blobs := store.Store{Root: state}.Blobs()
	if err := os.MkdirAll(blobs, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{kept, loose} {
		if err := os.WriteFile(filepath.Join(blobs, name), []byte("launch"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for range 2 {
		if err := recordSnapshot(state, snap); err != nil {
			t.Fatal(err)
		}
	}
	if code, stdout, _ := cli("images", "--state-dir", state); code != 0 || strings.Count(stdout, snap+"\t") != 1 {
		t.Errorf("images: exit %d, %q", code, stdout)
	}
	if code, _, stderr := cli("gc", "--state-dir", state); code != 0 {
		t.Fatalf("gc: exit %d: %s", code, stderr)
	}
	if _, err := os.Stat(filepath.Join(blobs, kept)); err != nil {
		t.Errorf("gc removed a blob in use: %v", err)
	}
	if _, err := os.Stat(filepath.Join(blobs, loose)); err == nil {
		t.Error("gc kept a loose blob")
	}
}

func TestInstancesWithoutDocker(t *testing.T) {
	sock := filepath.Join(t.TempDir(), "none.sock")
	for _, args := range [][]string{{"ps"}, {"down", "x"}} {
		if code, _, stderr := cli(append(args, "--docker", sock)...); code != 1 ||
			!strings.Contains(stderr, "--in-place") {
			t.Errorf("%v: exit %d, %q", args, code, stderr)
		}
	}
}
