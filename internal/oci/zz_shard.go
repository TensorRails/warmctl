package oci

import (
	"context"
	"io"

	ocispec "github.com/opencontainers/image-spec/specs-go/v1"
	"oras.land/oras-go/v2"
)

// MirrorBlobs copies the i-th of n parts of a snapshot's blobs, no manifest.
// One-off, not for main.
func MirrorBlobs(ctx context.Context, src oras.ReadOnlyTarget, tag string, dst oras.Target, i, n int, o Options) error {
	snaps, err := mirrorSet(ctx, src, tag, nil)
	if err != nil {
		return err
	}
	var part []ocispec.Descriptor
	size := int64(0)
	for k, d := range distinct(append(snaps[0].am.Layers, snaps[0].am.Config)) {
		if k%n == i {
			part = append(part, d)
			size += d.Size
		}
	}
	p := newPusher(dst, o)
	o.logf("part %d of %d: %d blobs, %.2f GiB", i, n, len(part), gib(size))
	return parallel(ctx, len(part), o.workers(), func(k int) error {
		_, err := pushIfMissing(ctx, p, part[k], func() (io.ReadCloser, error) { return src.Fetch(ctx, part[k]) })
		return err
	})
}
