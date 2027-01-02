package oci

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strconv"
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
	if err := clearStaging(dir); err != nil {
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

// clearStaging empties dir of what a pull of another snapshot left there. It
// refuses a directory no pull made, and removes nothing from it.
func clearStaging(dir string) error {
	entries, err := os.ReadDir(dir)
	if errors.Is(err, fs.ErrNotExist) || err == nil && len(entries) == 0 {
		return nil
	}
	if err != nil {
		return err
	}
	if _, err := os.Lstat(filepath.Join(dir, directRefFile)); err != nil {
		return fmt.Errorf("oci: %s holds files that no pull left there: move them, or pull into another directory", dir)
	}
	for _, e := range entries {
		if e.Name() == directRefFile {
			continue // last, by the caller: it marks the directory as a pull's
		}
		if err := os.RemoveAll(filepath.Join(dir, e.Name())); err != nil {
			return err
		}
	}
	return nil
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
	groups := fileGroups(files)
	var mu sync.Mutex
	err = parallel(ctx, len(groups), workers, func(i int) error {
		return checkResumedGroup(ctx, dir, groups[i], partial, present, existing, &resumed, &onDisk, &mu)
	})
	return resumed, onDisk, err
}

func fileGroups(files []manifest.File) [][]manifest.File {
	var out [][]manifest.File
	at := map[string]int{}
	for _, f := range files {
		if i, ok := at[f.SHA256]; ok {
			out[i] = append(out[i], f)
			continue
		}
		at[f.SHA256] = len(out)
		out = append(out, []manifest.File{f})
	}
	return out
}

func checkResumedGroup(ctx context.Context, dir string, group []manifest.File, partial, present map[string]bool,
	existing map[string]string, resumed, onDisk *int64, mu *sync.Mutex) error {
	for _, f := range group {
		done, err := checkResumedFile(ctx, dir, f, partial, present, existing, resumed, onDisk, mu)
		if err != nil || done {
			return err
		}
	}
	return nil
}

func checkResumedFile(ctx context.Context, dir string, f manifest.File, partial, present map[string]bool,
	existing map[string]string, resumed, onDisk *int64, mu *sync.Mutex) (bool, error) {
	dst, err := under(dir, f.Path)
	if err != nil {
		return false, err
	}
	info, err := os.Stat(dst)
	if errors.Is(err, fs.ErrNotExist) || err != nil || !info.Mode().IsRegular() {
		return false, nil
	}
	if partial[f.SHA256] {
		mu.Lock()
		*onDisk += min(info.Size(), f.Size)
		mu.Unlock()
		return true, nil
	}
	if info.Size() != f.Size {
		return false, nil
	}
	got, _, err := store.HashFile(ctx, dst)
	if err != nil || got != f.SHA256 {
		return false, nil
	}
	mu.Lock()
	present[f.SHA256] = true
	existing[f.SHA256] = dst
	*resumed += f.Size
	mu.Unlock()
	return true, nil
}

// interleave spreads piece jobs across up to width files per wave in
// proportion to each file's piece count so large CRIU files finish alongside
// weight files instead of straggling on one inode at the tail. When
// sortLongest is true (non-streaming pull), the largest files start in the
// earliest wave.
func interleave(queues [][]func() error, width int, sortLongest bool) []func() error {
	if sortLongest {
		queues = slices.Clone(queues)
		slices.SortStableFunc(queues, func(a, b []func() error) int { return len(b) - len(a) })
	}
	width = max(width, 1)
	type item struct {
		pos float64
		seq int
		fn  func() error
	}
	var out []func() error
	for start := 0; start < len(queues); start += width {
		wave := queues[start:min(start+width, len(queues))]
		var items []item
		for qi, q := range wave {
			n := float64(len(q))
			for k, fn := range q {
				items = append(items, item{pos: (float64(k) + 0.5) / n, seq: qi, fn: fn})
			}
		}
		slices.SortStableFunc(items, func(a, b item) int {
			if c := cmp.Compare(a.pos, b.pos); c != 0 {
				return c
			}
			return cmp.Compare(a.seq, b.seq)
		})
		for _, it := range items {
			out = append(out, it.fn)
		}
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

// dirtyLimit is mayStayDirty; a test sets its own.
var dirtyLimit = mayStayDirty

// dirtyRoom reads from /proc/vmstat the pages that may wait to be written.
func dirtyRoom(vmstat string) int64 {
	var pages [2]int64
	for i, name := range []string{"nr_dirty_background_threshold ", "nr_dirty_threshold "} {
		for line := range strings.Lines(vmstat) {
			if v, ok := strings.CutPrefix(line, name); ok {
				pages[i], _ = strconv.ParseInt(strings.TrimSpace(v), 10, 64)
			}
		}
		if pages[i] == 0 {
			return 0
		}
	}
	return (pages[0] + pages[1]) / 2
}
