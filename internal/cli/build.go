package cli

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"gopkg.in/yaml.v3"

	"github.com/TensorRails/warmctl/v2/internal/accel"
	"github.com/TensorRails/warmctl/v2/internal/host"
	"github.com/TensorRails/warmctl/v2/internal/profile"
	"github.com/TensorRails/warmctl/v2/internal/progress"
	"github.com/TensorRails/warmctl/v2/internal/restore"
	"github.com/TensorRails/warmctl/v2/internal/run"
	"github.com/TensorRails/warmctl/v2/internal/snapshot"
)

// buildArgs are build's own flags that choose the profile.
type buildArgs struct {
	profile    string
	image      string
	dirs, sets list
	print      bool
	push       string
}

func registerBuild(fs *flag.FlagSet, a *buildArgs, o *snapshot.Options) (mode func() (string, error)) {
	fs.StringVar(&a.profile, "profile", "", "profile id or YAML file: the same as the argument")
	fs.StringVar(&a.image, "image", "", "engine Docker image, pinned by digest (name@sha256:… or local sha256:…)")
	fs.Var(&a.dirs, "profile-dir", "extra directory of profile YAML files (repeatable)")
	fs.StringVar(&o.ModelDir, "model-dir", "", "model directory on this host, or hf://ORG/MODEL, for a profile")
	fs.StringVar(&o.GPUs, "gpus", "", "GPU indices, e.g. 0-7 (default: the first free GPUs of a model the profile lists)")
	fs.StringVar(&o.Output, "output", "", "snapshot directory to create (default: <state>/snapshots/<profile id>)")
	fs.StringVar(&o.ID, "id", "", "run id (default: the output's name)")
	fs.Var(&a.sets, "set", "profile override vllm.<flag>=<value>, env.<NAME>=<value> or ipc=<mode> (repeatable)")
	fs.BoolVar(&a.print, "print-profile", false, "print the profile as YAML, with the flags given applied, and exit")
	fs.StringVar(&a.push, "push", "", "push the snapshot once it is built: NAME, oci://REGISTRY/REPO[:TAG] or dir:PATH")
	fs.Int64Var(&o.PartBytes, "part-bytes", 1<<30, "size of a weights part")
	fs.DurationVar(&o.ReadyTimeout, "ready-timeout", 90*time.Minute, "how long the engine may take to load")
	fs.StringVar(&o.Cuinterpose, "cuinterpose", "", "cuInterpose build directory (default: cuinterpose/ next to warmctl)")
	fs.StringVar(&o.Backend, "backend", host.BackendAuto, "how the process tree is snapshotted: "+
		"auto (DMTCP in place, else CRIU), criu or dmtcp")
	fs.BoolVar(&o.Compress, "compress", false, "store the process images and weights as zstd frames, for a snapshot "+
		"restored from network storage (up decodes them as it stages a local copy)")
	return modeFlags(fs, "build", "where to build: auto (in place in the warmctl runtime image, else through Docker), "+
		"host or in-place (a pod without privileges: docs/dmtcp.md)")
}

func runBuild(ctx context.Context, args []string, stdout io.Writer, version string) error {
	fs := newFlags("build")
	var c common
	c.register(fs)
	var a buildArgs
	var o snapshot.Options
	mode := registerBuild(fs, &a, &o)
	var of ociFlags
	of.register(fs)
	args, vllmFlags := cutFlags(args)
	what, err := parse(fs, args)
	if err != nil {
		return err
	}
	where, err := mode()
	if err != nil {
		return err
	}
	if err := errors.Join(c.check(),
		oneOf("backend", o.Backend, host.BackendAuto, host.BackendCRIU, host.BackendDMTCP)); err != nil {
		return err
	}
	to, err := pushTarget(a.push, o.Compress)
	if err != nil {
		return err
	}
	o.CPUTest, o.Progress = c.cpuTest, progress.New(stdout, c.progress)
	defer o.Progress.Close()
	if err := fetchModel(ctx, &what, &a, &o, c.state); err != nil {
		return err
	}
	if o.Profile, err = a.load(ctx, what, &o.ModelDir, vllmFlags); err != nil {
		return err
	}
	if a.print {
		return printProfile(stdout, o.Profile)
	}
	if err := placeBuild(ctx, &o, where, c); err != nil {
		return err
	}
	if a.image != "" && (o.InPlace || accel.Host() == accel.AMD) {
		return usagef("--image: this build runs the engine in this container, not in an image; drop it, or start the " +
			"container from that image")
	}
	o.ProfileDirs, o.StateDir, o.DockerSocket = a.dirs, c.state, c.dockerSock
	o.CRIU, o.CUDACheckpoint, o.NoVerify, o.Threads, o.Version = c.criu, c.helper, c.noVerify, c.threads, version
	o.CUDABackend, o.DMTCP = c.cudaBackend, c.dmtcp
	if o.InPlace {
		if err := prepareInPlace(ctx, &o); err != nil {
			return err
		}
	} else if accel.Host() == accel.AMD {
		o.Progress.Lines() // it will run in place
	}
	m, err := snapshot.Run(ctx, o)
	if err != nil {
		o.Progress.Printf("snapshot failed: %v", err)
		return err
	}
	_ = recordSnapshot(c.state, o.Output)
	return finishBuild(ctx, o, m, to, of)
}

// cutFlags splits build's arguments at "--": what follows is vLLM's.
func cutFlags(args []string) (own, vllm []string) {
	if i := slices.Index(args, "--"); i >= 0 {
		return args[:i], args[i+1:]
	}
	return args, nil
}

// load resolves build's argument, a model directory or a profile, applies
// the overrides and fills in modelDir.
func (a *buildArgs) load(ctx context.Context, what string, modelDir *string, vllmFlags []string) (
	profile.Profile, error) {
	var p profile.Profile
	if what != "" && a.profile != "" {
		return p, usagef("%q and --profile %s: give one", what, a.profile)
	}
	if what == "" {
		what = a.profile
	}
	if what == "" {
		return p, usagef("build needs a model directory, hf://ORG/MODEL or a profile")
	}
	var err error
	if info, statErr := os.Stat(what); isPath(what) && statErr == nil && info.IsDir() {
		if *modelDir != "" {
			return p, usagef("%s is a model directory already: drop --model-dir, or give a profile", what)
		}
		*modelDir = what
		p, err = profile.FromModel(what)
	} else {
		p, err = a.named(ctx, what)
	}
	if err != nil {
		return p, err
	}
	if a.image != "" {
		p.Image = a.image
	}
	for _, s := range a.sets {
		if err := p.Set(s); err != nil {
			return p, usageError{err}
		}
	}
	if err := p.SetFlags(vllmFlags); err != nil {
		return p, usageError{err}
	}
	if *modelDir == "" && !a.print {
		return p, needsModel(p)
	}
	return p, a.resolves(p)
}

// resolves refuses a profile no snapshot can be made of before any work.
func (a *buildArgs) resolves(p profile.Profile) error {
	defaults, err := profileLoader(a.dirs).DefaultsFor(p)
	if err != nil {
		return err
	}
	_, err = profile.Resolve(defaults, p)
	return err
}

// isPath tells ./qwen3-8b, a directory, from qwen3-8b, a profile.
func isPath(arg string) bool {
	return strings.ContainsRune(arg, filepath.Separator) || arg == "." || arg == ".."
}

// named loads a profile by id or file. For one there is none of it names
// those of the same model, this host's first.
func (a *buildArgs) named(ctx context.Context, what string) (profile.Profile, error) {
	loader := profileLoader(a.dirs)
	p, err := loader.Load(what)
	if err == nil {
		return p, nil
	}
	if info, statErr := os.Stat(what); statErr == nil && info.IsDir() {
		return p, fmt.Errorf("%w; for the directory write ./%s", err, what)
	}
	if isPath(what) && !errors.Is(err, fs.ErrNotExist) {
		return p, err
	}
	gpus, _ := host.Inventory(ctx) // none: a host without GPUs
	here, other := similar(loader, what, gpus)
	switch {
	case len(here) > 0:
		return p, fmt.Errorf("%w. Profiles of this model for this host's %s: %s", err, gpus[0].Name, strings.Join(here, ", "))
	case len(other) > 0:
		return p, fmt.Errorf("%w. Profiles of this model: %s", err, strings.Join(other, ", "))
	}
	return p, fmt.Errorf("%w; `warmctl profile list` lists the profiles, and a model's directory needs none", err)
}

// similar finds the profiles of a model named by a part of their id or by
// its Hugging Face id: those that list a GPU of this host, and the others.
func similar(loader profile.Loader, what string, gpus []host.GPU) (here, other []string) {
	ids, _ := loader.IDs()
	table, err := loader.Hardware()
	if err != nil {
		return nil, nil
	}
	for _, id := range ids {
		p, err := loader.Load(id)
		if err != nil || !strings.HasPrefix(id, strings.ToLower(what)+"-") && !strings.EqualFold(p.Model.ID, what) {
			continue
		}
		fits := slices.ContainsFunc(gpus, func(g host.GPU) bool {
			row, ok := table.ByName(g.Name)
			return ok && p.Supports(row) && p.Parallel.Ranks() <= len(gpus)
		})
		if fits {
			here = append(here, id)
		} else {
			other = append(other, id)
		}
	}
	return here, other
}

// needsModel says how to get the weights a profile is for.
func needsModel(p profile.Profile) error {
	revision := ""
	if p.Model.Revision != "" {
		revision = " --revision " + p.Model.Revision
	}
	dir := "/models/" + strings.ToLower(filepath.Base(p.Model.ID))
	return usagef("profile %s needs its model: --model-dir DIR. To download it:\n  hf download %s%s --local-dir %s",
		p.ID, p.Model.ID, revision, dir)
}

func printProfile(w io.Writer, p profile.Profile) error {
	enc := yaml.NewEncoder(w)
	enc.SetIndent(2)
	if err := enc.Encode(p); err != nil {
		return err
	}
	return enc.Close()
}

// placeBuild decides where the build runs and what it is called, and checks
// both ends of it.
func placeBuild(ctx context.Context, o *snapshot.Options, where string, c common) (err error) {
	if accel.Host() == accel.AMD {
		// Never through Docker: snapshot.Run turns to in place, or says why
		// it cannot.
		o.InPlace = where == restore.ModeInPlace
	} else if o.InPlace, _, err = restore.Choose(ctx, where, hostProbe(c.dockerSock)); err != nil {
		return err
	}
	if o.ModelDir, err = filepath.Abs(o.ModelDir); err != nil {
		return err
	}
	if info, err := os.Stat(o.ModelDir); err != nil {
		return err
	} else if !info.IsDir() {
		return fmt.Errorf("%s is not a directory", o.ModelDir)
	}
	if !o.InPlace && accel.Host() != accel.AMD {
		if err := run.CheckLinks(o.ModelDir); err != nil {
			return err
		}
	}
	if o.Output == "" {
		o.Output = filepath.Join(c.state, "snapshots", o.Profile.ID)
	}
	if o.Output, err = filepath.Abs(o.Output); err != nil {
		return err
	}
	if err := newOutput(o.Output); err != nil {
		return err
	}
	if o.ID == "" {
		o.ID = filepath.Base(o.Output)
	}
	return nil
}

// newOutput refuses an output directory that exists.
func newOutput(dir string) error {
	if _, err := os.Stat(dir); err == nil {
		return fmt.Errorf("%s already exists: remove it, or choose another directory with --output", dir)
	}
	return nil
}

// prepareInPlace fits a build to the container it runs in.
func prepareInPlace(ctx context.Context, o *snapshot.Options) (err error) {
	o.Progress.Lines() // the engine writes to this terminal too
	o.Progress.Printf("building in this container, without Docker")
	if o.GPUs == "" {
		o.Among, err = restore.PodGPUs(ctx)
	}
	return err
}

// quoted is a path as a shell takes it.
func quoted(path string) string {
	if strings.ContainsAny(path, " \t'\"$&;()*?[]<>|\\`") {
		return "'" + strings.ReplaceAll(path, "'", `'\''`) + "'"
	}
	return path
}
