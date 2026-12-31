package store

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// Sync leaves a sync(1) that a slow disk holds behind once ctx ends, and
// makes the call itself where sync(1) fails.
func TestSyncInterrupted(t *testing.T) {
	s, bin := Store{Root: t.TempDir()}, t.TempDir()
	if err := os.MkdirAll(s.Blobs(), 0o700); err != nil {
		t.Fatal(err)
	}
	fake := func(script string) {
		if err := os.WriteFile(filepath.Join(bin, "sync"), []byte("#!/bin/sh\n"+script+"\n"), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("PATH", bin+":"+os.Getenv("PATH"))
	fake("exec sleep 20")
	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()
	start := time.Now()
	if err := s.Sync(ctx); !errors.Is(err, context.DeadlineExceeded) || time.Since(start) > 5*time.Second {
		t.Fatalf("%v after %s", err, time.Since(start))
	}
	fake("exit 1")
	if err := s.Sync(context.Background()); err != nil {
		t.Fatal(err)
	}
	if err := (Store{Root: "/nonexistent"}).Sync(context.Background()); err == nil {
		t.Fatal("a store that is not there was synced")
	}
}
