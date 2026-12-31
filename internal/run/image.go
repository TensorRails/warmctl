package run

import (
	"context"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/docker"
	"github.com/TensorRails/warmctl/v2/internal/progress"
)

// EnsureImage makes the engine image present and shows the pull, if this
// host lacks it: tens of GiB unpacked, minutes on a slow disk.
func EnsureImage(ctx context.Context, dk *docker.Client, ref string, p *progress.Log) (docker.Image, error) {
	var pull docker.Pull
	var stop func()
	start := time.Now()
	img, err := dk.EnsureImage(ctx, ref, func(e docker.PullEvent) {
		if stop == nil {
			p.Printf("pulling the engine image, which this host lacks: %s", ref)
			stop = p.Track(pull.Status)
		}
		pull.Observe(e)
	})
	if stop != nil {
		stop()
		if err == nil {
			p.Printf("engine image pulled and unpacked in %.1fs", time.Since(start).Seconds())
		}
	}
	return img, err
}
