package store

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"syscall"
	"testing"
)

const abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

func TestAddLinkGC(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	s := Store{Root: root}
	src := filepath.Join(root, "in", "abc.txt")
	if err := os.MkdirAll(filepath.Dir(src), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(src, []byte("abc"), 0o644); err != nil {
		t.Fatal(err)
	}
	digest, size, err := s.Add(ctx, src)
	if err != nil || digest != abc || size != 3 {
		t.Fatalf("add: %s %d %v", digest, size, err)
	}
	if !s.Has(abc) {
		t.Fatal("blob missing")
	}
	blob, _ := s.BlobPath(abc)
	info, _ := os.Stat(blob)
	if info.Mode().Perm() != 0o444 {
		t.Fatalf("blob mode %v", info.Mode())
	}
	if _, _, err := s.Add(ctx, src); err != nil {
		t.Fatal(err)
	}
	dst := filepath.Join(root, "out", "copy.txt")
	if err := s.Link(ctx, abc, dst); err != nil {
		t.Fatal(err)
	}
	a, _ := os.Stat(blob)
	b, _ := os.Stat(dst)
	if !os.SameFile(a, b) {
		t.Fatal("link is not a hard link")
	}
	if err := s.Link(ctx, abc, dst); err == nil {
		t.Fatal("linking over an existing file succeeded")
	}
	list, _ := s.List()
	if len(list) != 1 || list[0] != abc {
		t.Fatalf("list %v", list)
	}
	freed, err := s.GC(ctx, map[string]bool{abc: true})
	if err != nil || freed != 0 || !s.Has(abc) {
		t.Fatalf("gc with keep: %d %v", freed, err)
	}
	freed, err = s.GC(ctx, nil)
	if err != nil || freed != 3 || s.Has(abc) {
		t.Fatalf("gc: %d %v", freed, err)
	}
	if raw, err := os.ReadFile(dst); err != nil || string(raw) != "abc" {
		t.Fatal("linked copy lost its data")
	}
}

func TestCopyFile(t *testing.T) {
	root := t.TempDir()
	src := filepath.Join(root, "a")
	if err := os.WriteFile(src, []byte("abc"), 0o644); err != nil {
		t.Fatal(err)
	}
	digest, n, err := CopyFile(context.Background(), src, filepath.Join(root, "b"))
	if err != nil || digest != abc || n != 3 {
		t.Fatalf("%s %d %v", digest, n, err)
	}
	if _, _, err := CopyFile(context.Background(), src, filepath.Join(root, "b")); err == nil {
		t.Fatal("overwrote an existing file")
	}
	if _, err := (Store{Root: root}).BlobPath("zz"); err == nil {
		t.Fatal("accepted a bad digest")
	}
}

// Concurrent writers of the same content end with one blob that every
// linked path shares.
func TestConcurrentSameDigest(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	s := Store{Root: filepath.Join(root, "state")}
	const n = 16
	errs := make(chan error, n)
	for i := 0; i < n; i++ {
		go func(i int) {
			src := filepath.Join(root, "in", fmt.Sprint(i))
			os.MkdirAll(filepath.Dir(src), 0o755)
			os.WriteFile(src, []byte("abc"), 0o644)
			if err := s.AddHashed(ctx, src, abc); err != nil {
				errs <- err
				return
			}
			errs <- s.Link(ctx, abc, filepath.Join(root, "out", fmt.Sprint(i)))
		}(i)
	}
	for i := 0; i < n; i++ {
		if err := <-errs; err != nil {
			t.Fatal(err)
		}
	}
	blob, _ := s.BlobPath(abc)
	bi, _ := os.Stat(blob)
	for i := 0; i < n; i++ {
		oi, _ := os.Stat(filepath.Join(root, "out", fmt.Sprint(i)))
		if !os.SameFile(bi, oi) {
			t.Fatalf("path %d does not share the blob", i)
		}
	}
	if entries, _ := os.ReadDir(s.Blobs()); len(entries) != 1 {
		t.Fatalf("temporary files left: %d entries", len(entries))
	}
}

// A snapshot published on another filesystem is copied; the copy keeps the
// blob's mode, which CRIU compares when it maps a library back.
func TestLinkAcrossFilesystems(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	s := Store{Root: root}
	src := filepath.Join(root, "abc.txt")
	if err := os.WriteFile(src, []byte("abc"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := s.Add(ctx, src); err != nil {
		t.Fatal(err)
	}
	link = func(from, to string) error { return &os.LinkError{Op: "link", Old: from, New: to, Err: syscall.EXDEV} }
	defer func() { link = os.Link }()
	dst := filepath.Join(root, "out", "copy.txt")
	if err := s.Link(ctx, abc, dst); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(dst)
	if err != nil || info.Mode().Perm() != 0o444 {
		t.Fatalf("copy: %v %v", info, err)
	}
}

type smallChunkReader struct{ r *bytes.Reader }

func (s smallChunkReader) Read(p []byte) (int, error) {
	return s.r.Read(p[:min(len(p), 16<<10)])
}

type countingWriter struct {
	buf    bytes.Buffer
	writes []int
}

func (w *countingWriter) Write(p []byte) (int, error) {
	w.writes = append(w.writes, len(p))
	return w.buf.Write(p)
}

// copyChecked coalesces 16 KiB TLS-sized reads into 4 MiB writes, and Write
// + Claim / WriteFile keep blobs read-only without leaving temp files on error.
func TestWriteBuffersSmallReads(t *testing.T) {
	ctx := context.Background()
	want := bytes.Repeat([]byte("warmctl "), (9<<20)/8)
	cw := &countingWriter{}
	n, err := copyChecked(ctx, cw, smallChunkReader{bytes.NewReader(want)})
	if err != nil || n != int64(len(want)) || !bytes.Equal(cw.buf.Bytes(), want) {
		t.Fatalf("copyChecked: %d, %v", n, err)
	}
	if fmt.Sprint(cw.writes) != fmt.Sprint([]int{4 << 20, 4 << 20, 1 << 20}) {
		t.Fatalf("writes %v", cw.writes)
	}

	s := Store{Root: t.TempDir()}
	sum := sha256.Sum256(want)
	dig := hex.EncodeToString(sum[:])
	tmp, err := s.Write(ctx, smallChunkReader{bytes.NewReader(want)}, dig, int64(len(want)))
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Claim(tmp, dig); err != nil {
		t.Fatal(err)
	}
	blob, _ := s.BlobPath(dig)
	if info, err := os.Stat(blob); err != nil || info.Mode().Perm() != 0o444 {
		t.Fatalf("claimed blob: %v %v", info, err)
	}

	// Small file (<4 MiB) bad digest never creates a file.
	if _, err := s.Write(ctx, bytes.NewReader([]byte("bad")), abc, 3); err == nil {
		t.Fatal("accepted corrupted small blob")
	}
	dst := filepath.Join(t.TempDir(), "direct.bin")
	if err := WriteFile(ctx, dst, bytes.NewReader([]byte("abc")), abc, 3); err != nil {
		t.Fatal(err)
	}
	if info, err := os.Stat(dst); err != nil || info.Mode().Perm() != 0o444 {
		t.Fatalf("WriteFile: %v %v", info, err)
	}
	// Overwriting a read-only destination replaces without truncating an inode.
	if err := WriteFile(ctx, dst, bytes.NewReader([]byte("abc")), abc, 3); err != nil {
		t.Fatalf("WriteFile replace: %v", err)
	}
}
