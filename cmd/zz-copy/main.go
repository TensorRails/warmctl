// One-off, not for main: copy one snapshot, pinned by digest, from a
// plain-HTTP registry into the public one, next to the entries it has.
package main

import (
	"context"
	"fmt"
	"os"
	"strconv"

	"github.com/TensorRails/warmctl/v2/internal/oci"
)

func run(src, tag, digest, dst string) error {
	ctx := context.Background()
	from, _, err := oci.Open(ctx, src, oci.Options{PlainHTTP: true})
	if err != nil {
		return err
	}
	d, err := from.Resolve(ctx, tag)
	if err != nil {
		return err
	}
	if d.Digest.String() != digest {
		return fmt.Errorf("%s is %s, want %s", tag, d.Digest, digest)
	}
	to, _, err := oci.Open(ctx, dst, oci.Options{})
	if err != nil {
		return err
	}
	o := oci.Options{Concurrency: 24, Log: func(f string, a ...any) { fmt.Printf(f+"\n", a...) }}
	if part, err := strconv.Atoi(os.Getenv("PART")); err == nil {
		return oci.MirrorBlobs(ctx, from, tag, to, part, 6, o)
	}
	_, err = oci.Mirror(ctx, from, tag, to, nil, o)
	return err
}

func main() {
	if err := run(os.Args[1], os.Args[2], os.Args[3], os.Args[4]); err != nil {
		fmt.Println("error:", err)
		os.Exit(1)
	}
}
