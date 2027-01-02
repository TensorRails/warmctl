// Package store keeps snapshot blobs content-addressed under
// <state>/blobs/sha256/<digest>. Snapshot and instance directories hold hard
// links into it, so a part shared by two snapshots exists once on disk and
// pulling a snapshot that shares parts with one already present copies
// nothing. GC removes the blobs no snapshot refers to.
package store

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"sync"
)

// Store is a blob directory.
type Store struct {
	Root string
	// Lazy leaves what Write wrote to the kernel, or to Sync, instead of
	// starting to write it to disk at once.
	Lazy bool
}

var digestPattern = regexp.MustCompile(`^[0-9a-f]{64}$`)

// Blobs is the blob directory.
func (s Store) Blobs() string { return filepath.Join(s.Root, "blobs", "sha256") }

// BlobPath is where digest lives.
func (s Store) BlobPath(digest string) (string, error) {
	if !digestPattern.MatchString(digest) {
		return "", fmt.Errorf("store: invalid digest %q", digest)
	}
	return filepath.Join(s.Blobs(), digest), nil
}

// Has reports whether the blob is present.
func (s Store) Has(digest string) bool {
	name, err := s.BlobPath(digest)
	if err != nil {
		return false
	}
	info, err := os.Stat(name)
	return err == nil && info.Mode().IsRegular()
}

// Add hashes the file and makes it a blob: a hard link when the file is on
// the store's filesystem, a copy otherwise. The blob, and through the link
// the file itself, becomes read-only.
func (s Store) Add(ctx context.Context, name string) (string, int64, error) {
	digest, size, err := HashFile(ctx, name)
	if err != nil {
		return "", 0, err
	}
	return digest, size, s.AddHashed(ctx, name, digest)
}

// AddHashed records a file whose digest the caller already computed while
// writing it, without reading it again.
func (s Store) AddHashed(ctx context.Context, name, digest string) error {
	blob, err := s.BlobPath(digest)
	if err != nil {
		return err
	}
	if s.Has(digest) {
		return nil
	}
	if err := os.MkdirAll(s.Blobs(), 0o700); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(s.Blobs(), ".add-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	tmp.Close()
	os.Remove(tmpName)
	if err := os.Link(name, tmpName); err != nil {
		got, _, err := CopyFile(ctx, name, tmpName)
		if err != nil {
			return err
		}
		if got != digest {
			os.Remove(tmpName)
			return fmt.Errorf("store: %s hashed to %s while copying, expected %s", name, got, digest)
		}
	}
	if err := os.Chmod(tmpName, 0o444); err != nil {
		os.Remove(tmpName)
		return err
	}
	return claim(tmpName, blob)
}

// claim makes tmp the blob unless another writer got there first: a link
// never replaces an existing name, so every path linked from a blob keeps
// pointing at the one copy (rename would swap the inode under them).
func claim(tmp, blob string) error {
	defer os.Remove(tmp)
	if err := os.Link(tmp, blob); err != nil && !errors.Is(err, fs.ErrExist) {
		return err
	}
	return nil
}

// link is os.Link; a test makes it fail as another filesystem does.
var link = os.Link

// Link materializes the blob at dst: a hard link, or a verified copy of
// the same mode when dst is on another filesystem.
func (s Store) Link(ctx context.Context, digest, dst string) error {
	blob, err := s.BlobPath(digest)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o700); err != nil {
		return err
	}
	err = link(blob, dst)
	if err == nil || errors.Is(err, fs.ErrExist) {
		return err
	}
	return CopyAs(ctx, blob, digest, dst)
}

// CopyAs creates dst as a read-only copy of src, whose bytes must hash to
// digest.
func CopyAs(ctx context.Context, src, digest, dst string) error {
	got, _, err := CopyFile(ctx, src, dst)
	if err != nil {
		return err
	}
	if got != digest {
		os.Remove(dst)
		return fmt.Errorf("store: blob %s is corrupt (%s)", digest, got)
	}
	// The mode a hard link would have: CRIU maps a library back only onto a
	// file of the mode it was dumped with.
	return os.Chmod(dst, 0o444)
}

// List returns every blob digest.
func (s Store) List() ([]string, error) {
	entries, err := os.ReadDir(s.Blobs())
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var out []string
	for _, e := range entries {
		if digestPattern.MatchString(e.Name()) {
			out = append(out, e.Name())
		}
	}
	return out, nil
}

// GC removes blobs not in keep and returns the bytes freed. A blob still
// linked from a snapshot directory keeps its data there; only the store's
// name goes.
func (s Store) GC(ctx context.Context, keep map[string]bool) (int64, error) {
	digests, err := s.List()
	if err != nil {
		return 0, err
	}
	var freed int64
	for _, d := range digests {
		if keep[d] {
			continue
		}
		if err := ctx.Err(); err != nil {
			return freed, err
		}
		name := filepath.Join(s.Blobs(), d)
		info, err := os.Stat(name)
		if err != nil {
			continue
		}
		if err := os.Remove(name); err != nil {
			return freed, err
		}
		freed += info.Size()
	}
	return freed, nil
}

// HashFile is the SHA-256 and size of a file.
func HashFile(ctx context.Context, name string) (string, int64, error) {
	f, err := os.Open(name)
	if err != nil {
		return "", 0, err
	}
	defer f.Close()
	h := sha256.New()
	n, err := copyChecked(ctx, h, f)
	if err != nil {
		return "", 0, err
	}
	return hex.EncodeToString(h.Sum(nil)), n, nil
}

// CopyFile creates dst (exclusively) from src, hashing the bytes as they
// pass and syncing the result.
func CopyFile(ctx context.Context, src, dst string) (string, int64, error) {
	in, err := os.Open(src)
	if err != nil {
		return "", 0, err
	}
	defer in.Close()
	out, err := os.OpenFile(dst, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return "", 0, err
	}
	h := sha256.New()
	n, err := copyChecked(ctx, io.MultiWriter(out, h), in)
	if err == nil {
		err = out.Sync()
	}
	if closeErr := out.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		os.Remove(dst)
		return "", 0, err
	}
	return hex.EncodeToString(h.Sum(nil)), n, nil
}

// copyBuffers holds the 4 MiB buffers for blob writes and copies: filling
// each buffer before writing keeps network filesystems from stalling on 16 KiB
// TLS reads, and pooling avoids heap churn across thousands of small files.
var copyBuffers = sync.Pool{New: func() any { b := make([]byte, 4<<20); return &b }}

func copyChecked(ctx context.Context, w io.Writer, r io.Reader) (int64, error) {
	buf := copyBuffers.Get().(*[]byte)
	defer copyBuffers.Put(buf)
	var total int64
	for {
		n, err := fill(ctx, r, *buf)
		if err != nil && !errors.Is(err, io.EOF) {
			return total, err
		}
		if n > 0 {
			if _, werr := w.Write((*buf)[:n]); werr != nil {
				return total, werr
			}
			total += int64(n)
		}
		if errors.Is(err, io.EOF) {
			return total, nil
		}
	}
}

// fill reads until p is full or r fails, with io.EOF at the end of r.
func fill(ctx context.Context, r io.Reader, p []byte) (int, error) {
	n := 0
	for n < len(p) {
		if err := ctx.Err(); err != nil {
			return n, err
		}
		k, err := r.Read(p[n:])
		n += k
		if err != nil {
			return n, err
		}
	}
	return n, nil
}

// Ingest streams r into the store as digest, checking the bytes hash to it
// and number size. A blob already present is not read again.
func (s Store) Ingest(ctx context.Context, r io.Reader, digest string, size int64) error {
	if s.Has(digest) {
		return nil
	}
	name, err := s.Write(ctx, r, digest, size)
	if err != nil {
		return err
	}
	if err := syncFile(name); err != nil {
		os.Remove(name)
		return err
	}
	return s.Claim(name, digest)
}

// Write streams r into a new file next to the blobs, checking that its
// bytes hash to digest and number size, and returns its name. The file is
// read-only already, as a blob is (CRIU checks the mode of a file a restored
// process maps), but not a blob yet, nor synced: Claim makes it one once it
// is on disk.
func (s Store) Write(ctx context.Context, r io.Reader, digest string, size int64) (string, error) {
	if _, err := s.BlobPath(digest); err != nil {
		return "", err
	}
	create := func() (*os.File, error) {
		f, err := os.CreateTemp(s.Blobs(), ".ingest-*")
		if errors.Is(err, fs.ErrNotExist) {
			if mkErr := os.MkdirAll(s.Blobs(), 0o700); mkErr != nil {
				return nil, mkErr
			}
			f, err = os.CreateTemp(s.Blobs(), ".ingest-*")
		}
		return f, err
	}
	return writeChecked(ctx, create, r, digest, size, s.Lazy)
}

// WriteFile streams r directly into dst (read-only once complete), checking
// that its bytes hash to digest and number size. Any existing dst is replaced
// without truncating a shared inode.
func WriteFile(ctx context.Context, dst string, r io.Reader, digest string, size int64) error {
	if !digestPattern.MatchString(digest) {
		return fmt.Errorf("store: invalid digest %q", digest)
	}
	create := func() (*os.File, error) {
		f, err := os.OpenFile(dst, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
		if errors.Is(err, fs.ErrExist) {
			if rmErr := os.Remove(dst); rmErr != nil {
				return nil, rmErr
			}
			f, err = os.OpenFile(dst, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
		}
		return f, err
	}
	_, err := writeChecked(ctx, create, r, digest, size, false)
	return err
}

func writeChecked(ctx context.Context, create func() (*os.File, error),
	r io.Reader, digest string, size int64, lazy bool) (string, error) {
	if size >= 0 && size < 4<<20 {
		return writeSmall(ctx, create, r, digest, size)
	}
	f, err := create()
	if err != nil {
		return "", err
	}
	h := sha256.New()
	n, err := copyChecked(ctx, io.MultiWriter(f, h), r)
	if err == nil {
		if got := hex.EncodeToString(h.Sum(nil)); got != digest || n != size {
			err = fmt.Errorf("store: blob %s arrived as %s (%d of %d bytes)", digest, got, n, size)
		}
	}
	if err == nil {
		if !lazy {
			flushFile(f)
		}
		err = f.Chmod(0o444)
	}
	if closeErr := f.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		os.Remove(f.Name())
		return "", err
	}
	return f.Name(), nil
}

// writeSmall verifies a file smaller than one buffer in memory and writes it
// in a single syscall, keeping metadata and write RPCs to a minimum on a share.
func writeSmall(ctx context.Context, create func() (*os.File, error),
	r io.Reader, digest string, size int64) (string, error) {
	buf := copyBuffers.Get().(*[]byte)
	defer copyBuffers.Put(buf)
	n, err := fill(ctx, r, (*buf)[:size+1])
	if err != nil && !errors.Is(err, io.EOF) {
		return "", err
	}
	sum := sha256.Sum256((*buf)[:n])
	if got := hex.EncodeToString(sum[:]); got != digest || int64(n) != size || !errors.Is(err, io.EOF) {
		return "", fmt.Errorf("store: blob %s arrived as %s (%d of %d bytes)", digest, got, n, size)
	}
	f, err := create()
	if err != nil {
		return "", err
	}
	if n > 0 {
		_, err = f.Write((*buf)[:n])
	}
	if err == nil {
		err = f.Chmod(0o444)
	}
	if closeErr := f.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		os.Remove(f.Name())
		return "", err
	}
	return f.Name(), nil
}

// Claim makes name, which Write returned read-only and which is on disk now
// (synced, or written before Sync), the blob of digest. Its name goes; hard
// links to it stay.
func (s Store) Claim(name, digest string) error {
	blob, err := s.BlobPath(digest)
	if err != nil {
		return err
	}
	return claim(name, blob)
}

// Sync writes everything on the store's filesystem to disk, the files
// Write left among it. It returns as soon as ctx ends.
func (s Store) Sync(ctx context.Context) error { return SyncDir(ctx, s.Blobs()) }

// SyncDir writes everything on dir's filesystem to disk, returning as soon as
// ctx ends.
//
// syncfs(2) cannot be interrupted and may take minutes: a process with a
// thread in it does not exit, not even killed. So sync(1) makes the call
// where the host has it, and is left behind when ctx ends.
func SyncDir(ctx context.Context, dir string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if tool, err := exec.LookPath("sync"); err == nil && runtime.GOOS == "linux" {
		cmd := exec.Command(tool, "-f", dir)
		if cmd.Start() == nil {
			done := make(chan error, 1)
			go func() { done <- cmd.Wait() }()
			select {
			case <-ctx.Done():
				_ = cmd.Process.Kill()
				return ctx.Err()
			case err := <-done:
				if err == nil {
					return nil
				}
			}
		}
	}
	return syncFS(dir)
}

func syncFile(name string) error {
	f, err := os.Open(name)
	if err != nil {
		return err
	}
	defer f.Close()
	return f.Sync()
}
