package restore

import (
	"context"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/docker"
	"github.com/TensorRails/warmctl/v2/internal/run"
)

type imagePull struct {
	image docker.Image
	err   error
}

// launching, while the snapshot is pulled, waits for the few files the
// receiver starts with, which the pull fetches first, and pulls a
// receiver's engine image meanwhile, if this host lacks it. On a fast disk
// the receiver is up in a second. The pull holds the rest of the files until
// the receiver runs, and their writeback until the engine is awake, as long as
// they fit in memory. Of a larger snapshot the kernel writes back all along:
// `docker create` syncs and so returns once that is done (v1 P138), and the
// process restore then reads the engine image from an idle disk, which
// measured faster than reading it behind the writeback.
func (r *restore) launching(ctx context.Context) error {
	if r.o.Arrival == nil {
		return nil
	}
	if r.o.InPlace {
		r.o.Arrival.ReceiverRuns() // no container to start
	} else {
		r.pulling = make(chan imagePull, 1)
		go func() {
			if _, err := r.dk.InspectImage(ctx, r.m.Launch.Image); err != nil {
				r.o.Arrival.ReceiverRuns() // the image takes longer than the hold is worth
			}
			img, err := run.EnsureImage(ctx, r.dk, r.m.Launch.Image, r.p)
			r.pulling <- imagePull{img, err}
		}()
	}
	start := time.Now()
	var paths []string
	for _, f := range r.m.LaunchLane() {
		paths = append(paths, f.Path)
	}
	if err := r.o.Arrival.Wait(ctx, paths); err != nil {
		return err
	}
	r.p.Printf("%d files the receiver starts with arrived after %.1fs", len(paths), time.Since(start).Seconds())
	return nil
}

// arrive, while the snapshot is pulled, waits for the files the process
// restore reads: all but the weights lane.
func (r *restore) arrive(ctx context.Context) error {
	if r.o.Arrival == nil {
		return nil
	}
	start := time.Now()
	var paths []string
	var bytes int64
	for _, f := range r.m.FirstLane() {
		paths = append(paths, f.Path)
		bytes += f.Size
	}
	if err := r.o.Arrival.Wait(ctx, paths); err != nil {
		return err
	}
	r.p.Printf("%d files for the process restore arrived (%.2f GiB) after %.1fs; the weights are still being pulled",
		len(paths), float64(bytes)/(1<<30), time.Since(start).Seconds())
	return nil
}

// arrived waits for the weights lane before the engine wakes, which reloads
// every part. The pull may still be syncing them to disk; the engine reads
// the checked bytes from memory. An adapter that waits for each part
// (Launch.ReloadWaits) wakes at once instead and reloads the parts as they
// land, a part's file showing up only complete; the wait goes on beside it
// and wake ends the restore if the arrival fails.
func (r *restore) arrived(ctx context.Context) error {
	if r.o.Arrival == nil {
		return nil
	}
	start := time.Now()
	var paths []string
	for _, f := range r.m.WeightLane() {
		paths = append(paths, f.Path)
	}
	wait := func() error {
		if err := r.o.Arrival.Wait(ctx, paths); err != nil {
			return err
		}
		r.p.Printf("the weights arrived, %.1fs after the process restore", time.Since(start).Seconds())
		return nil
	}
	if !r.m.Launch.ReloadWaits {
		return wait()
	}
	r.weights = make(chan error, 1)
	go func() { r.weights <- wait() }()
	return nil
}

// manifestPath is the manifest.json the weights reload reads, as the engine
// sees it: the snapshot's, or during a pull, which writes the snapshot's
// last, the copy prepare made in the work directory.
func (r *restore) manifestPath() string {
	if r.o.Arrival != nil {
		return r.guest().work + "/manifest.json"
	}
	return r.guest().capture + "/manifest.json"
}

// ensureImage makes the engine image present: the pull arrive started, or
// one now.
func (r *restore) ensureImage(ctx context.Context) (docker.Image, error) {
	if r.pulling == nil {
		return run.EnsureImage(ctx, r.dk, r.m.Launch.Image, r.p)
	}
	select {
	case p := <-r.pulling:
		return p.image, p.err
	case <-ctx.Done():
		return docker.Image{}, ctx.Err()
	}
}

// freeDisk lets a pull that waits for the restore write the snapshot back.
func (r *restore) freeDisk() {
	if r.o.Arrival != nil {
		r.o.Arrival.ReceiverRuns()
		r.o.Arrival.EngineAwake()
	}
}
