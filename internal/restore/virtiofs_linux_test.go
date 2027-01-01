package restore

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/TensorRails/warmctl/v2/internal/manifest"
)

func TestKeepsPages(t *testing.T) {
	dir := t.TempDir()
	write := func(name string, size int) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, make([]byte, size), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	// Larger than the probe, and smaller with a last page that is not full.
	for _, size := range []int{3 * cacheProbe, 5000} {
		if !keepsPages(write("weights.bin", size)) {
			t.Errorf("%d bytes on a local file system: not in the page cache after a read", size)
		}
	}
	if keepsPages(write("empty", 0)) || keepsPages(filepath.Join(dir, "missing")) {
		t.Error("an empty or a missing file counts as cached")
	}
	if directVirtiofs(dir, []manifest.File{{Path: "weights.bin", Size: 5000}}) {
		t.Error("a local directory counts as a virtiofs share")
	}
}

// WARMCTL_TEST_VIRTIOFS and WARMCTL_TEST_FUSE are writable directories on a
// virtiofs share that caches, and on another FUSE mount that does not keep a
// file's pages from one open to the next, as bindfs.
func TestDirectVirtiofsMounts(t *testing.T) {
	for env, want := range map[string]bool{"WARMCTL_TEST_VIRTIOFS": true, "WARMCTL_TEST_FUSE": false} {
		dir := os.Getenv(env)
		if dir == "" {
			continue
		}
		f, err := os.CreateTemp(dir, "warmctl-probe-*")
		if err != nil {
			t.Fatal(err)
		}
		defer os.Remove(f.Name())
		if _, err := f.Write(make([]byte, 2*cacheProbe)); err != nil {
			t.Fatal(err)
		}
		f.Close()
		files := []manifest.File{{Path: filepath.Base(f.Name()), Size: 2 * cacheProbe}}
		if got := directVirtiofs(dir, files); !onFUSE(dir) || got != want {
			t.Errorf("%s=%s: FUSE %t, direct %t, want %t", env, dir, onFUSE(dir), got, want)
		}
		if got := keepsPages(f.Name()); got != want {
			t.Errorf("%s=%s: keeps pages %t, want %t", env, dir, got, want)
		}
	}
}
