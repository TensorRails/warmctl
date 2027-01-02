package cli

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"sync/atomic"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/config"
	"github.com/TensorRails/warmctl/v2/internal/hf"
	"github.com/TensorRails/warmctl/v2/internal/host"
	"github.com/TensorRails/warmctl/v2/internal/manifest"
	"github.com/TensorRails/warmctl/v2/internal/progress"
	"github.com/TensorRails/warmctl/v2/internal/snapshot"
)

// modelsDir is where pull and build keep the models of the Hugging Face Hub.
func modelsDir(state string) string { return filepath.Join(state, "models") }

// pullModel downloads a model of the Hugging Face Hub, what of it dir lacks,
// and returns its directory: dir, or <state>/models/ORG/NAME.
func pullModel(ctx context.Context, arg, dir, state string, p *progress.Log) (string, error) {
	ref, err := hf.Parse(arg)
	if err != nil {
		return "", usageError{err}
	}
	if dir == "" {
		dir = ref.Dir(modelsDir(state))
	}
	if dir, err = filepath.Abs(dir); err != nil {
		return "", err
	}
	client := hf.New()
	m, err := client.Model(ctx, ref)
	if err != nil {
		return "", err
	}
	files := hf.Needed(m.Files)
	total := hf.Size(files)
	if mark, err := hf.ReadMarker(dir); err != nil || mark.Commit != m.Commit {
		if free, _, err := host.Disk(dir); err == nil && free < total+total/20 {
			return "", fmt.Errorf("%s needs %.1f GiB in %s, %.1f GiB are free", m.Repo, gib(total), dir, gib(free))
		}
	}
	p.Printf("Hugging Face %s at %.12s: %d files, %.2f GiB into %s", m.Repo, m.Commit, len(files), gib(total), dir)
	var done atomic.Int64
	start := time.Now()
	stop := p.Track(func() progress.Status {
		n := done.Load()
		return progress.Status{Phase: "download", Done: n, Total: total, Text: fmt.Sprintf("downloaded %.1f of %.1f GiB",
			gib(n), gib(total))}
	})
	err = client.Download(ctx, m, files, dir, hf.Options{Done: &done, Log: p.Printf})
	stop()
	if err != nil {
		return "", err
	}
	p.Printf("model downloaded in %.1fs", time.Since(start).Seconds())
	return dir, nil
}

func gib(n int64) float64 { return float64(n) / (1 << 30) }

// fetchModel puts a directory in the place of an hf:// model among build's
// arguments: the argument itself, or a profile's --model-dir.
func fetchModel(ctx context.Context, what *string, a *buildArgs, o *snapshot.Options, state string) error {
	arg := what
	if !hf.IsRef(*arg) {
		arg = &o.ModelDir
	}
	if !hf.IsRef(*arg) {
		return nil
	}
	if a.print {
		return usagef("--print-profile reads the model's files: run warmctl pull %s first, and give its directory", *arg)
	}
	// What the build would fail on only after the download.
	if _, err := host.Inventory(ctx); err != nil && !o.CPUTest {
		return err
	}
	if o.Output != "" {
		if err := newOutput(o.Output); err != nil {
			return err
		}
	}
	dir, err := pullModel(ctx, *arg, "", state, o.Progress)
	*arg = dir
	return err
}

// pushTarget is where build pushes the snapshot, "" for nowhere.
func pushTarget(to string, compress bool) (string, error) {
	if to == "" {
		return "", nil
	}
	if compress {
		return "", usagef("--push and --compress: a registry or a dir: layout stores the files as they are; give one")
	}
	cfg, err := config.Load()
	if err != nil {
		return "", err
	}
	ref := reference(to, cfg)
	if ref == "" {
		return "", usagef("--push %q: want NAME, oci://REGISTRY/REPO[:TAG] or dir:PATH", to)
	}
	return ref, nil
}

// finishBuild says what build made and pushes it to ref. The snapshot stays
// when that fails.
func finishBuild(ctx context.Context, o snapshot.Options, m manifest.Manifest, ref string, of ociFlags) error {
	o.Progress.Printf("snapshot completed: %s", snapshot.Describe(m))
	o.Progress.Printf("serve it: warmctl up %s", quoted(o.Output))
	if ref == "" {
		return nil
	}
	o.Progress.Printf("pushing to %s", ref)
	if err := pushSnapshot(ctx, o.Output, ref, of.options(o.Progress)); err != nil {
		return errors.Join(fmt.Errorf("the snapshot is in %s, but was not pushed", o.Output), err)
	}
	return nil
}
