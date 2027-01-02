package oci

import (
	"context"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/TensorRails/warmctl/v2/internal/manifest"
	"github.com/TensorRails/warmctl/v2/internal/store"
)

const (
	directPiecesDir = ".pull-pieces"
	directRefFile   = ".pull-ref"
)

// dirCache avoids repeating os.MkdirAll stat walks across thousands of files
// sharing a handful of snapshot subdirectories on a network file system.
type dirCache struct {
	seen sync.Map
}

func mkdirCached(c *dirCache, dir string) error {
	if c != nil {
		if _, ok := c.seen.Load(dir); ok {
			return nil
		}
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	if c != nil {
		c.seen.Store(dir, struct{}{})
	}
	return nil
}

// scanStore reads the store's blobs directory once to learn which blobs and
// partial assemblies already exist, replacing thousands of per-file stat calls.
func scanStore(s store.Store) (present, partial map[string]bool) {
	present, partial = map[string]bool{}, map[string]bool{}
	entries, err := os.ReadDir(s.Blobs())
	if err != nil {
		return present, partial
	}
	for _, e := range entries {
		name := e.Name()
		if sha, ok := strings.CutPrefix(name, ".assemble-"); ok && !strings.HasSuffix(sha, ".pieces") {
			partial[sha] = true
			continue
		}
		if len(name) == 64 {
			present[name] = true
		}
	}
	return present, partial
}

// prepareDirect sets up output+".pull" for a direct pull without a blob store.
// If an earlier interrupted pull of the same manifest digest left files there,
// their digests are verified in parallel so the pull can resume.
func prepareDirect(ctx context.Context, output, digestStr string, files []manifest.File, workers int) (
	dir string, present map[string]bool, existing map[string]string, partial map[string]bool,
	resumed, onDisk int64, err error) {
	dir = output + ".pull"
	present, existing, partial = map[string]bool{}, map[string]string{}, map[string]bool{}
	refPath := filepath.Join(dir, directRefFile)
	if raw, rerr := os.ReadFile(refPath); rerr == nil && strings.TrimSpace(string(raw)) == digestStr {
		resumed, onDisk, err = scanDirectResume(ctx, dir, files, workers, present, existing, partial)
		return dir, present, existing, partial, resumed, onDisk, err
	}
	if err := os.RemoveAll(dir); err != nil {
		return "", nil, nil, nil, 0, 0, err
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return "", nil, nil, nil, 0, 0, err
	}
	if err := os.WriteFile(refPath, []byte(digestStr+"\n"), 0o600); err != nil {
		return "", nil, nil, nil, 0, 0, err
	}
	return dir, present, existing, partial, 0, 0, nil
}

func scanDirectResume(ctx context.Context, dir string, files []manifest.File, workers int,
	present map[string]bool, existing map[string]string, partial map[string]bool) (resumed, onDisk int64, err error) {
	if entries, rerr := os.ReadDir(filepath.Join(dir, directPiecesDir)); rerr == nil {
		for _, e := range entries {
			if len(e.Name()) == 64 {
				partial[e.Name()] = true
			}
		}
	}
	unique := uniqueFiles(files)
	var mu sync.Mutex
	err = parallel(ctx, len(unique), workers, func(i int) error {
		return checkResumedFile(ctx, dir, unique[i], partial, present, existing, &resumed, &onDisk, &mu)
	})
	return resumed, onDisk, err
}

func uniqueFiles(files []manifest.File) []manifest.File {
	var out []manifest.File
	seen := map[string]bool{}
	for _, f := range files {
		if !seen[f.SHA256] {
			seen[f.SHA256] = true
			out = append(out, f)
		}
	}
	return out
}

func checkResumedFile(ctx context.Context, dir string, f manifest.File, partial, present map[string]bool,
	existing map[string]string, resumed, onDisk *int64, mu *sync.Mutex) error {
	dst, err := under(dir, f.Path)
	if err != nil {
		return err
	}
	info, err := os.Stat(dst)
	if errors.Is(err, fs.ErrNotExist) || err != nil || !info.Mode().IsRegular() {
		return nil
	}
	if partial[f.SHA256] {
		mu.Lock()
		*onDisk += min(info.Size(), f.Size)
		mu.Unlock()
		return nil
	}
	if info.Size() != f.Size {
		return nil
	}
	got, _, err := store.HashFile(ctx, dst)
	if err != nil || got != f.SHA256 {
		return nil
	}
	mu.Lock()
	present[f.SHA256] = true
	existing[f.SHA256] = dst
	*resumed += f.Size
	mu.Unlock()
	return nil
}

// interleave schedules piece jobs round-robin across up to width active files
// at once, pulling in the next file as soon as an active one runs out of
// pieces. Concurrent workers then write to distinct inodes instead of
// serializing on one file's inode lock on virtiofs or NFS, while early files
// still finish promptly.
func interleave(queues [][]func() error, width int) []func() error {
	width = max(width, 1)
	type slot struct {
		jobs []func() error
		next int
	}
	active := make([]slot, 0, min(width, len(queues)))
	nextQ := 0
	refill := func() {
		for len(active) < width && nextQ < len(queues) {
			if len(queues[nextQ]) > 0 {
				active = append(active, slot{jobs: queues[nextQ]})
			}
			nextQ++
		}
	}
	var out []func() error
	for refill(); len(active) > 0; refill() {
		kept := active[:0]
		for _, s := range active {
			out = append(out, s.jobs[s.next])
			s.next++
			if s.next < len(s.jobs) {
				kept = append(kept, s)
			}
		}
		active = kept
	}
	return out
}

// fileTiers maps each snapshot path to its restore arrival tier (0: launch,
// 1: first/CRIU/runtime, 2: weights).
func fileTiers(m manifest.Manifest) map[string]int {
	tiers := make(map[string]int, len(m.Files))
	for _, f := range m.LaunchLane() {
		tiers[f.Path] = 0
	}
	for _, f := range m.WeightLane() {
		tiers[f.Path] = 2
	}
	return tiers
}

func layerTier(tiers map[string]int, fl fileLayers) int {
	tier := 2
	for _, f := range fl.files {
		t, ok := tiers[f.Path]
		if !ok {
			t = 1
		}
		tier = min(tier, t)
	}
	return tier
}
