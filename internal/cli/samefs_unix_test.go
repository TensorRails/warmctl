//go:build unix

package cli

import (
	"path/filepath"
	"testing"
)

func TestDeviceIDWalksAncestors(t *testing.T) {
	base := t.TempDir()
	want, ok := deviceID(base)
	if !ok {
		t.Fatalf("deviceID(%q) failed", base)
	}
	got, ok := deviceID(filepath.Join(base, "does-not-exist", "nested", "leaf"))
	if !ok || got != want {
		t.Fatalf("deviceID nested = (%d, %t), want (%d, true)", got, ok, want)
	}
}
