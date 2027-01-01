package cli

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"text/tabwriter"
	"time"

	ocispec "github.com/opencontainers/image-spec/specs-go/v1"
	"gopkg.in/yaml.v3"
	"oras.land/oras-go/v2/registry/remote"

	"github.com/TensorRails/warmctl/v2/internal/config"
	"github.com/TensorRails/warmctl/v2/internal/dmtcp"
	"github.com/TensorRails/warmctl/v2/internal/docker"
	"github.com/TensorRails/warmctl/v2/internal/host"
	"github.com/TensorRails/warmctl/v2/internal/manifest"
	"github.com/TensorRails/warmctl/v2/internal/oci"
	"github.com/TensorRails/warmctl/v2/internal/progress"
	"github.com/TensorRails/warmctl/v2/internal/restore"
	"github.com/TensorRails/warmctl/v2/internal/store"
)

// catalogRow is one snapshot of one model as `catalog` shows it.
type catalogRow struct {
	Model    string  `json:"model"`
	Platform string  `json:"platform"`
	Tag      string  `json:"tag"`
	GiB      float64 `json:"size_gib"`
	Status   string  `json:"status"`
	License  string  `json:"license"`
	fits     bool
}

// runCatalog lists the platforms of the registry's models that this host
// can restore, or publishes a catalog file.
func runCatalog(ctx context.Context, args []string, stdout, stderr io.Writer) error {
	fs := newFlags("catalog")
	var f ociFlags
	f.register(fs)
	all := fs.Bool("all", false, "list every snapshot by its tag, with the reason up does not take it")
	asJSON := fs.Bool("json", false, "print JSON")
	publish := fs.String("publish", "", "publish this catalog YAML file to the registry")
	state := fs.String("state-dir", DefaultState, "state directory")
	where, err := parse(fs, args)
	if err != nil {
		return err
	}
	cfg, err := config.Load()
	if err != nil {
		return err
	}
	ns := cfg.Registry
	if where != "" {
		ns = strings.TrimSuffix(strings.TrimPrefix(where, oci.Scheme), "/")
	}
	o := f.options(progress.New(stderr, "plain"))
	repo, _, err := oci.Repository(oci.Scheme+ns+"/"+oci.CatalogRepository, o)
	if err != nil {
		return err
	}
	if *publish != "" {
		return publishCatalog(ctx, repo, *publish, ns, stdout)
	}
	gpus, err := host.Inventory(ctx)
	if err != nil && !*all {
		return fmt.Errorf("%w; --all lists every platform", err)
	}
	fits, err := hostFits(ctx, restore.ModeAuto, docker.DefaultSocket, dmtcp.DefaultTools())
	if err != nil {
		return err
	}
	rows, err := catalogRows(ctx, ns, repo, gpus, store.Store{Root: *state}, fits, o)
	if err != nil {
		return err
	}
	return printCatalog(stdout, rows, *all, *asJSON)
}

func publishCatalog(ctx context.Context, repo *remote.Repository, file, ns string, stdout io.Writer) error {
	raw, err := os.ReadFile(file)
	if err != nil {
		return err
	}
	var c oci.Catalog
	dec := yaml.NewDecoder(strings.NewReader(string(raw)))
	dec.KnownFields(true)
	if err := dec.Decode(&c); err != nil {
		return fmt.Errorf("%s: %w", file, err)
	}
	seen := map[string]bool{}
	for _, m := range c.Models {
		if m.Name == "" || seen[m.Name] || strings.ContainsAny(m.Name, ":@ ") {
			return fmt.Errorf("%s: model name %q is empty, repeated or not a repository name", file, m.Name)
		}
		seen[m.Name] = true
	}
	if _, err := oci.PushCatalog(ctx, repo, c); err != nil {
		return err
	}
	fmt.Fprintf(stdout, "published %d models to %s/%s\n", len(c.Models), ns, oci.CatalogRepository)
	return nil
}

// catalogRows reads every model's index, 16 models at a time; rows keep
// the catalog's order. An entry for GPUs this host lacks is ruled out by its
// annotations; the others get the host check on their manifest.json.
func catalogRows(ctx context.Context, ns string, repo *remote.Repository, gpus []host.GPU, s store.Store,
	fits func(manifest.Manifest) error, o oci.Options) ([]catalogRow, error) {
	cat, err := oci.FetchCatalog(ctx, repo)
	if err != nil {
		return nil, err
	}
	count := map[string]int{}
	for _, g := range gpus {
		count[g.Name]++
	}
	rows := make([][]catalogRow, len(cat.Models))
	errs := make([]error, len(cat.Models))
	var wg sync.WaitGroup
	sem := make(chan struct{}, 16)
	for i, model := range cat.Models {
		wg.Add(1)
		go func() {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			rows[i], errs[i] = modelRows(ctx, ns, model, count, s, fits, o)
		}()
	}
	wg.Wait()
	if err := errors.Join(errs...); err != nil {
		return nil, err
	}
	var out []catalogRow
	for _, r := range rows {
		out = append(out, r...)
	}
	return out, nil
}

func modelRows(ctx context.Context, ns string, model oci.Model, count map[string]int, s store.Store,
	fits func(manifest.Manifest) error, o oci.Options) ([]catalogRow, error) {
	mrepo, _, err := oci.Repository(oci.Scheme+ns+"/"+model.Name, o)
	if err != nil {
		return nil, err
	}
	entries, err := oci.Platforms(ctx, mrepo)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", model.Name, err)
	}
	return entryRows(model, entries, func(e ocispec.Descriptor) (string, bool) {
		return entryStatus(ctx, mrepo, e, count, s, fits)
	}), nil
}

// entryRows makes a row of every index entry. Of the snapshots of one platform
// that this host can restore, as for two engine images, `up NAME` takes one;
// the others name it and do not count as fitting.
func entryRows(model oci.Model, entries []ocispec.Descriptor,
	status func(ocispec.Descriptor) (string, bool)) []catalogRow {
	rows := make([]catalogRow, 0, len(entries))
	taken := map[string]int{}
	for i, e := range entries {
		row := catalogRow{Model: model.Name, Platform: e.Annotations[oci.AnnotationPlatform],
			Tag: e.Annotations[ocispec.AnnotationRefName], License: model.License}
		size, _ := strconv.ParseInt(e.Annotations[oci.AnnotationSize], 10, 64)
		row.GiB = float64(size) / (1 << 30)
		row.Status, row.fits = status(e)
		rows = append(rows, row)
		if !row.fits {
			continue
		}
		if t, ok := taken[row.Platform]; !ok || oci.Preferred(e, entries[t]) {
			taken[row.Platform] = i
		}
	}
	for i := range rows {
		if t := taken[rows[i].Platform]; rows[i].fits && t != i {
			rows[i].Status, rows[i].fits = "up takes "+rows[t].Tag, false
		}
	}
	return rows
}

func entryStatus(ctx context.Context, repo *remote.Repository, e ocispec.Descriptor, count map[string]int,
	s store.Store, fits func(manifest.Manifest) error) (string, bool) {
	gpu := e.Annotations[oci.AnnotationGPU]
	n, _ := strconv.Atoi(e.Annotations[oci.AnnotationGPUs])
	if count[gpu] < n {
		return fmt.Sprintf("needs %d× %s", n, gpu), false
	}
	m, err := oci.ReadManifest(ctx, repo, e.Annotations[ocispec.AnnotationRefName])
	if err == nil {
		err = fits(m)
	}
	if err != nil {
		return err.Error(), false
	}
	for _, f := range m.Files {
		if !s.Has(f.SHA256) {
			return "ready", true
		}
	}
	return "pulled", true
}

func printCatalog(stdout io.Writer, rows []catalogRow, all, asJSON bool) error {
	var shown []catalogRow
	for _, r := range rows {
		if r.fits || all {
			shown = append(shown, r)
		}
	}
	if asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(shown)
	}
	tw := tabwriter.NewWriter(stdout, 0, 4, 2, ' ', 0)
	// With --all a platform may have several rows; the tag, which starts with
	// the platform, tells them apart and is what `up NAME:TAG` takes.
	column := "PLATFORM"
	if all {
		column = "TAG"
	}
	fmt.Fprintf(tw, "MODEL\t%s\tSIZE\tSTATUS\tLICENSE\n", column)
	for _, r := range shown {
		where := r.Platform
		if all {
			where = r.Tag
		}
		fmt.Fprintf(tw, "%s\t%s\t%.0f GiB\t%s\t%s\n", r.Model, where, r.GiB, r.Status, r.License)
	}
	if len(shown) == 0 {
		fmt.Fprintln(tw, "(no model of this registry restores on this host; --all lists them)")
	}
	return tw.Flush()
}

// acceptLicense lets up pull a model the catalog marks gated only once its
// license was accepted on this host, with --accept-license the first time.
func acceptLicense(ctx context.Context, ref string, cfg config.Config, state string, accept bool,
	o oci.Options) error {
	name, ok := strings.CutPrefix(strings.TrimPrefix(ref, oci.Scheme), cfg.Registry+"/")
	if !ok {
		return nil
	}
	name = repoName(oci.Scheme + name)
	repo, _, err := oci.Repository(oci.Scheme+cfg.Registry+"/"+oci.CatalogRepository, o)
	if err != nil {
		return nil
	}
	cat, err := oci.FetchCatalog(ctx, repo)
	model, found := cat.Find(name)
	if err != nil || !found || !model.Gated {
		return nil
	}
	marker := filepath.Join(state, "licenses", name)
	if _, err := os.Stat(marker); err == nil {
		return nil
	}
	if !accept {
		return fmt.Errorf("%s is under the %s: read it, then run up again with --accept-license", name, model.License)
	}
	if err := os.MkdirAll(filepath.Dir(marker), 0o755); err != nil {
		return err
	}
	return os.WriteFile(marker, []byte(model.License+"\naccepted "+time.Now().UTC().Format(time.RFC3339)+"\n"), 0o644)
}
