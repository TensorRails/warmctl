package cli

import (
	"bytes"
	"context"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/TensorRails/warmctl/v2/internal/manifest"
)

func TestRemoveSnapshot(t *testing.T) {
	state := t.TempDir()
	b := backend{state: state}
	dir := filepath.Join(state, "snap")
	smallSnapshot(t, dir, "x")
	if err := b.RemoveSnapshot(context.Background(), dir); err == nil {
		t.Error("removed a directory that is not recorded")
	}
	if err := recordSnapshot(state, dir); err != nil {
		t.Fatal(err)
	}
	mine := filepath.Join(dir, "notes.txt")
	if err := os.WriteFile(mine, []byte("mine"), 0o600); err != nil {
		t.Fatal(err)
	}
	m, err := manifest.Read(filepath.Join(dir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := b.RemoveSnapshot(context.Background(), dir); err != nil {
		t.Fatal(err)
	}
	for _, f := range append(m.Files, manifest.File{Path: "manifest.json"}) {
		if _, err := os.Stat(filepath.Join(dir, f.Path)); err == nil {
			t.Errorf("%s is left", f.Path)
		}
	}
	if _, err := os.Stat(mine); err != nil {
		t.Errorf("a file of the user's: %v", err)
	}
}

func TestRemoveModel(t *testing.T) {
	state := t.TempDir()
	b := backend{state: state}
	dir := filepath.Join(state, "models", "a", "b")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, bad := range []string{dir, state, filepath.Join(state, "models"), filepath.Join(state, "models", "a"),
		filepath.Join(state, "models", "a", "..", "..", "snapshots"), "/"} {
		if err := b.RemoveModel(bad); err == nil {
			t.Errorf("removed %s", bad)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, ".warmctl-hf.json"), []byte(`{"repo":"a/b"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if got := b.Models(); len(got) != 1 || got[0].Repo != "a/b" || got[0].Complete {
		t.Errorf("models %+v", got)
	}
	if err := b.RemoveModel(dir); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(dir); err == nil {
		t.Error("the model is left")
	}
}

func TestAnnounce(t *testing.T) {
	for addr, want := range map[string]string{
		"127.0.0.1:8088": "ssh -L 8088:127.0.0.1:8088", "0.0.0.0:80": "http://HOST:80/#token=t", "10.0.0.1:80": "unencrypted",
	} {
		a, err := net.ResolveTCPAddr("tcp", addr)
		if err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		announce(&out, "http", a, "t")
		if !strings.Contains(out.String(), want) {
			t.Errorf("%s: %s", addr, out.String())
		}
	}
}
