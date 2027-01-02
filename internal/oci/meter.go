package oci

import (
	"fmt"
	"os"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/manifest"
	"github.com/TensorRails/warmctl/v2/internal/progress"
)

// meter shows how much of total bytes t has counted, the average rate and
// the time left, until the returned stop is called.
func meter(o Options, verb string, total int64, t *tally) (stop func()) {
	if total == 0 {
		return func() {}
	}
	start := time.Now()
	return o.track(func() progress.Status {
		t.mu.Lock()
		n := t.bytes
		t.mu.Unlock()
		rate := float64(n) / max(time.Since(start).Seconds(), 1e-3)
		left := "unknown"
		if rate > 0 {
			left = (time.Duration(float64(total-n)/rate) * time.Second).Round(time.Second).String()
		}
		return progress.Status{Done: n, Total: total,
			Text: fmt.Sprintf("%s %.1f of %.1f GiB, %.0f MB/s, ETA %s", verb, gib(n), gib(total), rate/1e6, left)}
	})
}

func gib(n int64) float64 { return float64(n) / (1 << 30) }

// roomFor checks, before anything is downloaded, that the target file system
// can hold the files it lacks, with 5% to spare. onDisk is bytes already
// allocated in a resuming staging directory.
func roomFor(dir, label string, files []manifest.File, present map[string]bool, onDisk int64) error {
	var need int64
	seen := map[string]bool{}
	for _, f := range files {
		if !seen[f.SHA256] && !present[f.SHA256] {
			need += f.Size
		}
		seen[f.SHA256] = true
	}
	if need == 0 {
		return nil
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	free, err := freeBytes(dir)
	if err != nil {
		return nil // unknown: the copy itself will tell
	}
	if free+onDisk < need+need/20 {
		return fmt.Errorf("oci: the snapshot needs %.1f GiB more in %s, %.1f GiB are free", gib(need), label, gib(free))
	}
	return nil
}
