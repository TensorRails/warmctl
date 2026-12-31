package oci

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/store"
)

// An interrupted pull syncs what it wrote and keeps it; interrupted again
// while a slow disk holds the sync, it drops that and returns.
func TestAbortInterrupted(t *testing.T) {
	bin, sha := t.TempDir(), strings.Repeat("a", 64)
	t.Setenv("PATH", bin+":"+os.Getenv("PATH"))
	for _, c := range []struct {
		name, sync string
		again      bool
	}{{"once", "exit 0", false}, {"twice", "exec sleep 20", true}} {
		if err := os.WriteFile(filepath.Join(bin, "sync"), []byte("#!/bin/sh\n"+c.sync+"\n"), 0o755); err != nil {
			t.Fatal(err)
		}
		s := store.Store{Root: t.TempDir()}
		if err := os.MkdirAll(s.Blobs(), 0o700); err != nil {
			t.Fatal(err)
		}
		name := filepath.Join(s.Blobs(), ".ingest-1")
		if err := os.WriteFile(name, []byte("x"), 0o444); err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		dl := &downloader{ctx: ctx, s: s, written: map[string]string{sha: name}}
		start, said := time.Now(), false
		dl.abort(Options{Log: func(string, ...any) {
			said = true
			if c.again {
				if err := syscall.Kill(os.Getpid(), syscall.SIGINT); err != nil {
					t.Error(err)
				}
			}
		}})
		if took := time.Since(start); took > 5*time.Second || !said || s.Has(sha) == c.again {
			t.Errorf("%s: %s, said %t, blob kept %t", c.name, took, said, s.Has(sha))
		}
		if _, err := os.Stat(name); err == nil {
			t.Errorf("%s: %s is left", c.name, name)
		}
	}
}
