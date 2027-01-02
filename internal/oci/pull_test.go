package oci

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	ocispec "github.com/opencontainers/image-spec/specs-go/v1"
	"oras.land/oras-go/v2/content/memory"

	"github.com/TensorRails/warmctl/v2/internal/manifest"
	"github.com/TensorRails/warmctl/v2/internal/store"
)

// interleave schedules pieces in proportion to each file's length within each
// wave so large files finish alongside smaller ones instead of straggling.
func TestInterleave(t *testing.T) {
	var got []string
	mk := func(file string, count int) []func() error {
		q := make([]func() error, count)
		for i := range count {
			label := fmt.Sprintf("%s:%d", file, i)
			q[i] = func() error { got = append(got, label); return nil }
		}
		return q
	}
	queues := [][]func() error{mk("B", 1), mk("A", 3), mk("C", 2)}
	for _, fn := range interleave(queues, 3, true) {
		_ = fn()
	}
	// Sorted longest first: A(3) at 1/6, 3/6, 5/6; C(2) at 1/4, 3/4; B(1) at 1/2.
	want := "A:0 C:0 A:1 B:0 C:1 A:2"
	if strings.Join(got, " ") != want {
		t.Fatalf("interleave = %q, want %q", strings.Join(got, " "), want)
	}
}

// Direct pull (empty store.Root) writes bundled, whole, pieced and duplicate
// files straight into output without leaving a blob store or staging junk.
func TestPullDirect(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	src := filepath.Join(root, "src")
	snapshotFiles(t, src, map[string]testFile{
		"criu/core-1.img":                 {"core", manifest.RoleCRIU},
		"criu/fdinfo-1.img":               {"dup-small", manifest.RoleCRIU},
		"criu/fdinfo-2.img":               {"dup-small", manifest.RoleCRIU},
		"criu/pages-1.img":                {"0123456789abcdefghij-pages-data", manifest.RoleCRIU},
		"criu/pages-2.img":                {"0123456789abcdefghij-pages-data", manifest.RoleCRIU},
		"fs/workspace.tar":                {"whole-file-body", manifest.RoleRuntimeFS},
		"weights/rank-000/part-00000.bin": {"weights-bytes-of-thirty-chars", manifest.RoleWeights},
	})
	reg := memory.New()
	o := Options{PieceSize: 20, Concurrency: 4}
	if _, err := Push(ctx, reg, src, "v1", o); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(root, "nfs", "snap")
	m, err := Pull(ctx, reg, "v1", out, store.Store{}, o)
	if err != nil {
		t.Fatal(err)
	}
	checkFiles(t, out, m.Files)
	for _, f := range m.Files {
		info, err := os.Stat(filepath.Join(out, f.Path))
		if err != nil || info.Mode().Perm() != 0o444 {
			t.Fatalf("%s mode: %v %v", f.Path, info, err)
		}
	}
	// Duplicate files share one inode via hard link.
	a, _ := os.Stat(filepath.Join(out, "criu/pages-1.img"))
	b, _ := os.Stat(filepath.Join(out, "criu/pages-2.img"))
	if !os.SameFile(a, b) {
		t.Fatal("duplicate piece files do not share an inode")
	}
	for _, leftover := range []string{
		out + ".pull", out + ".pulling",
		filepath.Join(out, directPiecesDir), filepath.Join(out, directRefFile),
	} {
		if _, err := os.Stat(leftover); !os.IsNotExist(err) {
			t.Fatalf("leftover %s stayed", leftover)
		}
	}
	if _, err := Pull(ctx, reg, "v1", out, store.Store{}, o); err == nil {
		t.Fatal("direct pull overwrote an existing snapshot")
	}
}

type failOnceTarget struct {
	*memory.Store
	failWeights atomic.Bool
	fetches     atomic.Int64
}

func (f *failOnceTarget) Fetch(ctx context.Context, d ocispec.Descriptor) (io.ReadCloser, error) {
	if f.failWeights.Load() && weightsLayer(d) && d.Annotations[AnnotationPieceOffset] != "0" {
		return nil, errors.New("connection reset")
	}
	f.fetches.Add(1)
	return f.Store.Fetch(ctx, d)
}

// An interrupted direct pull keeps its staging directory and resumes already
// verified files and pieces without re-downloading them; pulling a different
// tag into the same output replaces the stale staging directory cleanly.
func TestPullDirectResume(t *testing.T) {
	defer func(b time.Duration) { chunkBackoff = b }(chunkBackoff)
	chunkBackoff = time.Millisecond
	ctx := context.Background()
	root := t.TempDir()
	o := Options{PieceSize: 8, Concurrency: 3}
	reg := &failOnceTarget{Store: memory.New()}
	src1 := filepath.Join(root, "s1")
	snapshotFiles(t, src1, map[string]testFile{
		"criu/core-1.img":                 {"core", manifest.RoleCRIU},
		"criu/fdinfo-2.img":               {"fd", manifest.RoleCRIU},
		"criu/pages-1.img":                {"0123456789abcdefghij-pages", manifest.RoleCRIU},
		"weights/rank-000/part-00000.bin": {"weights-bytes-of-thirty-chars", manifest.RoleWeights},
	})
	if _, err := Push(ctx, reg.Store, src1, "v1", o); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(root, "nfs", "snap")
	reg.failWeights.Store(true)
	if _, err := Pull(ctx, reg, "v1", out, store.Store{}, o); err == nil {
		t.Fatal("failing weights went unnoticed")
	}
	if _, err := os.Stat(out + ".pull"); err != nil {
		t.Fatalf("staging dir removed after failed direct pull: %v", err)
	}
	// Completed piece files drop their journal; only the partial weights file keeps one.
	journals, err := os.ReadDir(filepath.Join(out+".pull", directPiecesDir))
	if err != nil || len(journals) != 1 {
		t.Fatalf("expected 1 partial piece journal, got %d (%v)", len(journals), err)
	}
	// Resume v1: CRIU files, completed CRIU pieces, and piece 0 of weights are on disk;
	// only the 3 remaining weight pieces (+ 2 resolve fetches) download.
	reg.failWeights.Store(false)
	reg.fetches.Store(0)
	var logs []string
	o.Log = func(f string, a ...any) { logs = append(logs, fmt.Sprintf(f, a...)) }
	m, err := Pull(ctx, reg, "v1", out, store.Store{}, o)
	if err != nil {
		t.Fatalf("resume failed: %v", err)
	}
	checkFiles(t, out, m.Files)
	if got := reg.fetches.Load(); got != 5 {
		t.Fatalf("resume fetched %d descriptors, want 5 (manifest + config + 3 remaining pieces)", got)
	}
	if !strings.Contains(strings.Join(logs, "\n"), "resuming:") {
		t.Fatalf("expected resume log, got %v", logs)
	}
	// Different digest replaces a stale .pull directory cleanly.
	src2 := filepath.Join(root, "s2")
	snapshotDir(t, src2, "brand-new-weights-content-v2")
	if _, err := Push(ctx, reg.Store, src2, "v2", o); err != nil {
		t.Fatal(err)
	}
	out2 := filepath.Join(root, "nfs", "snap2")
	reg.failWeights.Store(true)
	_, _ = Pull(ctx, reg, "v1", out2, store.Store{}, o)
	reg.failWeights.Store(false)
	m2, err := Pull(ctx, reg, "v2", out2, store.Store{}, o)
	if err != nil {
		t.Fatalf("pull v2 over v1 staging: %v", err)
	}
	checkFiles(t, out2, m2.Files)
}

// Many small files in one bundle extract concurrently without losing or
// corrupting a single file.
func TestFetchBundleParallel(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	files := map[string]testFile{
		"weights/rank-000/part-00000.bin": {"weights-payload", manifest.RoleWeights},
	}
	for i := range 200 {
		body := fmt.Sprintf("small-criu-file-%03d", i)
		if i%10 == 0 {
			body = "shared-small-file"
		}
		files[fmt.Sprintf("criu/f-%03d.img", i)] = testFile{body, manifest.RoleCRIU}
	}
	src := filepath.Join(root, "src")
	snapshotFiles(t, src, files)
	reg := memory.New()
	if _, err := Push(ctx, reg, src, "v1", Options{PieceSize: 64 << 20, Concurrency: 4}); err != nil {
		t.Fatal(err)
	}
	for name, s := range map[string]store.Store{
		"store":  {Root: filepath.Join(root, "state")},
		"direct": {},
	} {
		out := filepath.Join(root, "out-"+name)
		m, err := Pull(ctx, reg, "v1", out, s, Options{Concurrency: 8})
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		for _, f := range m.Files {
			raw, err := os.ReadFile(filepath.Join(out, f.Path))
			sum := sha256.Sum256(raw)
			if err != nil || hex.EncodeToString(sum[:]) != f.SHA256 {
				t.Fatalf("%s %s mismatch: %v", name, f.Path, err)
			}
		}
	}
}

// Some shares have no hard links (SMB, many FUSE file systems) or cap them per
// file (EFS): a direct pull copies a snapshot's duplicate files there, also
// over the copies an interrupted pull left.
func TestPullDirectWithoutHardLinks(t *testing.T) {
	defer func(l func(string, string) error, b time.Duration) { hardLink, chunkBackoff = l, b }(hardLink, chunkBackoff)
	chunkBackoff = time.Millisecond
	hardLink = func(src, dst string) error {
		err := error(syscall.ENOTSUP)
		if _, statErr := os.Lstat(dst); statErr == nil {
			err = syscall.EEXIST
		}
		return &os.LinkError{Op: "link", Old: src, New: dst, Err: err}
	}
	ctx := context.Background()
	root := t.TempDir()
	src := filepath.Join(root, "src")
	snapshotFiles(t, src, map[string]testFile{
		"criu/fdinfo-1.img":               {"dup", manifest.RoleCRIU},
		"criu/fdinfo-2.img":               {"dup", manifest.RoleCRIU},
		"criu/fdinfo-3.img":               {"dup", manifest.RoleCRIU},
		"criu/pages-1.img":                {"0123456789abcdefghij-pages-data", manifest.RoleCRIU},
		"criu/pages-2.img":                {"0123456789abcdefghij-pages-data", manifest.RoleCRIU},
		"weights/rank-000/part-00000.bin": {"weights-bytes-of-thirty-chars", manifest.RoleWeights},
	})
	reg := &failOnceTarget{Store: memory.New()}
	o := Options{PieceSize: 20, Concurrency: 4}
	if _, err := Push(ctx, reg.Store, src, "v1", o); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(root, "share", "snap")
	reg.failWeights.Store(true)
	if _, err := Pull(ctx, reg, "v1", out, store.Store{}, o); err == nil {
		t.Fatal("failing weights went unnoticed")
	}
	reg.failWeights.Store(false)
	m, err := Pull(ctx, reg, "v1", out, store.Store{}, o)
	if err != nil {
		t.Fatal(err)
	}
	checkFiles(t, out, m.Files)
	for _, f := range m.Files {
		if info, err := os.Stat(filepath.Join(out, f.Path)); err != nil || info.Mode().Perm() != 0o444 {
			t.Fatalf("%s mode: %v %v", f.Path, info, err)
		}
	}
}

// An output that holds something else fails a pull before its download.
func TestPullIntoOccupiedOutput(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	src := filepath.Join(root, "src")
	snapshotDir(t, src, "weights-of-the-snapshot")
	reg := &failOnceTarget{Store: memory.New()}
	o := Options{PieceSize: 8, Concurrency: 2}
	if _, err := Push(ctx, reg.Store, src, "v1", o); err != nil {
		t.Fatal(err)
	}
	for name, s := range map[string]store.Store{
		"store":  {Root: filepath.Join(root, "state")},
		"direct": {},
	} {
		out := filepath.Join(root, "out-"+name)
		stray := filepath.Join(out, "notes.txt")
		if err := os.MkdirAll(out, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(stray, []byte("mine"), 0o644); err != nil {
			t.Fatal(err)
		}
		reg.fetches.Store(0)
		if _, err := Pull(ctx, reg, "v1", out, s, o); err == nil {
			t.Fatalf("%s: pulled over a directory in use", name)
		}
		if got := reg.fetches.Load(); got != 2 {
			t.Errorf("%s: fetched %d descriptors, want 2 (manifest + config)", name, got)
		}
		if raw, err := os.ReadFile(stray); err != nil || string(raw) != "mine" {
			t.Fatalf("%s: notes.txt: %q %v", name, raw, err)
		}
	}
}

// occupyTarget puts a file into output while the pull downloads, so that the
// final rename fails.
type occupyTarget struct {
	failOnceTarget
	once   sync.Once
	output string
}

func (o *occupyTarget) Fetch(ctx context.Context, d ocispec.Descriptor) (io.ReadCloser, error) {
	if weightsLayer(d) {
		o.once.Do(func() {
			_ = os.MkdirAll(o.output, 0o755)
			_ = os.WriteFile(filepath.Join(o.output, "notes.txt"), []byte("mine"), 0o644)
		})
	}
	return o.failOnceTarget.Fetch(ctx, d)
}

// A direct pull that downloaded everything but could not move it into place
// does not download it again.
func TestPullDirectResumesAfterFailedRename(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	src, out := filepath.Join(root, "src"), filepath.Join(root, "share", "snap")
	snapshotDir(t, src, "weights-of-the-snapshot")
	reg := &occupyTarget{failOnceTarget: failOnceTarget{Store: memory.New()}, output: out}
	o := Options{PieceSize: 8, Concurrency: 2}
	if _, err := Push(ctx, reg.Store, src, "v1", o); err != nil {
		t.Fatal(err)
	}
	if _, err := Pull(ctx, reg, "v1", out, store.Store{}, o); err == nil {
		t.Fatal("pulled over a directory in use")
	}
	if err := os.RemoveAll(out); err != nil {
		t.Fatal(err)
	}
	reg.fetches.Store(0)
	m, err := Pull(ctx, reg, "v1", out, store.Store{}, o)
	if err != nil {
		t.Fatal(err)
	}
	checkFiles(t, out, m.Files)
	if got := reg.fetches.Load(); got != 2 {
		t.Fatalf("fetched %d descriptors again, want 2 (manifest + config)", got)
	}
	if _, err := os.Stat(filepath.Join(out, directRefFile)); !os.IsNotExist(err) {
		t.Fatalf("%s stayed in the snapshot: %v", directRefFile, err)
	}
}

// A directory named like the staging one that no pull made is not touched.
func TestPullDirectKeepsForeignDirectory(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	src, out := filepath.Join(root, "src"), filepath.Join(root, "snap")
	snapshotDir(t, src, "weights-of-the-snapshot")
	reg := memory.New()
	o := Options{PieceSize: 8, Concurrency: 2}
	if _, err := Push(ctx, reg, src, "v1", o); err != nil {
		t.Fatal(err)
	}
	stray := filepath.Join(out+".pull", "notes.txt")
	if err := os.MkdirAll(filepath.Dir(stray), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(stray, []byte("mine"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Pull(ctx, reg, "v1", out, store.Store{}, o); err == nil {
		t.Error("pulled through a directory of someone else")
	}
	if raw, err := os.ReadFile(stray); err != nil || string(raw) != "mine" {
		t.Fatalf("notes.txt: %q %v", raw, err)
	}
}
