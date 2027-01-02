package cli

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/config"
	"github.com/TensorRails/warmctl/v2/internal/dmtcp"
	"github.com/TensorRails/warmctl/v2/internal/docker"
	"github.com/TensorRails/warmctl/v2/internal/gateway"
	"github.com/TensorRails/warmctl/v2/internal/hf"
	"github.com/TensorRails/warmctl/v2/internal/host"
	"github.com/TensorRails/warmctl/v2/internal/manifest"
	"github.com/TensorRails/warmctl/v2/internal/oci"
	"github.com/TensorRails/warmctl/v2/internal/progress"
	"github.com/TensorRails/warmctl/v2/internal/restore"
	"github.com/TensorRails/warmctl/v2/internal/store"
	"github.com/TensorRails/warmctl/v2/internal/ui"
)

// runUI serves the web console until ctx ends. What it started goes on.
func runUI(ctx context.Context, args []string, stdout io.Writer, version string) error {
	fs := newFlags("ui")
	state := fs.String("state-dir", DefaultState, "state directory")
	sock := fs.String("docker", docker.DefaultSocket, "Docker socket")
	listen := fs.String("listen", "127.0.0.1:8088", "address of the console; 0.0.0.0:8088 opens it to the network, "+
		"where it wants the token that ui prints")
	cert := fs.String("tls-cert", "", "serve HTTPS with this certificate (PEM); needs --tls-key")
	key := fs.String("tls-key", "", "private key of --tls-cert")
	if err := flagsOnly(fs, args); err != nil {
		return err
	}
	dir, err := filepath.Abs(*state)
	if err != nil {
		return err
	}
	program, err := os.Executable()
	if err != nil {
		return err
	}
	var certs *gateway.TLS
	if *cert != "" || *key != "" {
		if certs, err = gateway.LoadTLS(*cert, *key); err != nil {
			return err
		}
	}
	o := ui.Options{Backend: backend{state: dir, sock: *sock, version: version}, State: dir, Listen: *listen,
		Program: program}
	if *sock != docker.DefaultSocket {
		o.Docker = *sock
	}
	s, err := ui.New(o)
	if err != nil {
		return fmt.Errorf("%w; the console writes to the state directory, as build and up do: run it as root", err)
	}
	l, err := net.Listen("tcp", *listen)
	if err != nil {
		return err
	}
	scheme := "http"
	if certs != nil {
		l, scheme = certs.Listen(l), "https"
	}
	announce(stdout, scheme, l.Addr().(*net.TCPAddr), s.Token())
	server := &http.Server{Handler: s, ReadHeaderTimeout: 10 * time.Second}
	go s.Watch(ctx)
	stopped := context.AfterFunc(ctx, func() { _ = server.Close() })
	defer stopped()
	if err := server.Serve(l); !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	fmt.Fprintln(stdout, "the console stopped; instances and jobs go on, and the next warmctl ui shows them")
	return nil
}

// announce prints the addresses to open. The token stands after the #, which
// a browser keeps to itself.
func announce(w io.Writer, scheme string, addr *net.TCPAddr, token string) {
	local := fmt.Sprintf("%s://127.0.0.1:%d/#token=%s", scheme, addr.Port, token)
	if addr.IP.IsLoopback() {
		fmt.Fprintf(w, "console: %s\nfrom another machine: ssh -L %d:127.0.0.1:%d HOST, then the same address\n",
			local, addr.Port, addr.Port)
		return
	}
	where := addr.IP.String()
	if addr.IP.IsUnspecified() {
		where = "HOST"
	}
	fmt.Fprintf(w, "console: %s://%s/#token=%s\n", scheme, net.JoinHostPort(where, fmt.Sprint(addr.Port)), token)
	if scheme == "http" {
		fmt.Fprintln(w, "warning: without --tls-cert the token crosses the network unencrypted")
	}
}

// backend answers the console with what the other commands print.
type backend struct{ state, sock, version string }

func (b backend) Host(ctx context.Context) ui.Host {
	h := ui.Host{Version: b.version, State: b.state}
	h.Name, _ = os.Hostname()
	h.User = os.Getenv("SUDO_USER")
	if h.User == "" {
		h.User = os.Getenv("USER")
	}
	var mode strings.Builder
	examine(ctx, b.sock, false, nil, &mode, func(mark, name, detail string) {
		c := ui.Check{Status: strings.ToLower(strings.TrimSpace(mark)), Name: name, Detail: detail}
		if c.Status == "fail" {
			c.Fix = repair(name, b.sock)
		}
		h.Checks = append(h.Checks, c)
	})
	h.Mode = strings.TrimPrefix(strings.TrimSpace(mode.String()), "mode: ")
	h.DiskFree, h.DiskSize, _ = host.Disk(b.state)
	if cfg, err := config.Load(); err == nil {
		h.Registry, h.Mirrors, h.Cache = cfg.Registry, cfg.Mirrors, cfg.Cache
	}
	h.Hardware = supported(ctx)
	return h
}

// supported is the hardware table with this host's GPUs counted in it.
func supported(ctx context.Context) []ui.Hardware {
	table, err := profileLoader(nil).Hardware()
	if err != nil {
		return nil
	}
	gpus, _ := host.Inventory(ctx)
	here := map[string]int{}
	for _, m := range hostModels(table, gpus) {
		if m.err == nil {
			here[m.row.ID] = m.count
		}
	}
	out := make([]ui.Hardware, len(table.Rows))
	for i, r := range table.Rows {
		out[i] = ui.Hardware{ID: r.ID, Name: r.Name(), MemoryMiB: r.MemoryMiB, Arch: r.Arch, NVLink: r.NVLink,
			Here: here[r.ID]}
	}
	return out
}

// repair is a command that makes a failed check of the Docker mode pass, ""
// where there is no single one.
func repair(check, sock string) string {
	switch check {
	case "io_uring":
		return "sudo sysctl -w kernel.io_uring_disabled=2 && " +
			"echo kernel.io_uring_disabled=2 | sudo tee /etc/sysctl.d/99-warmctl.conf"
	case "docker":
		if _, detail := noDocker(sock); strings.Contains(detail, "is installed") || !noSocket(sock) {
			return "sudo systemctl enable --now docker"
		}
	case "nvidia-runtime":
		// The restart stops the containers that run now.
		return "sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit && " +
			"sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker"
	}
	return ""
}

func (b backend) GPUs(ctx context.Context) ([]ui.GPU, error) {
	gpus, err := host.Inventory(ctx)
	if err != nil {
		return nil, err
	}
	procs, _ := host.Processes(ctx)
	out := make([]ui.GPU, len(gpus))
	for i, g := range gpus {
		out[i] = ui.GPU{Index: g.Index, Name: g.Name, MemoryMiB: g.MemoryMiB, UsedMiB: g.UsedMiB, Util: g.Util,
			Watts: g.Watts, Driver: g.Driver, Fabric: g.Fabric,
			Busy: procs[g.UUID] > 0 || host.Leased(filepath.Join(b.state, "locks"), g)}
	}
	return out, nil
}

func (b backend) Instances(ctx context.Context) ([]ui.Instance, error) {
	if noSocket(b.sock) {
		return nil, nil // in place: the console knows its own
	}
	dk, err := docker.New(ctx, b.sock)
	if err != nil {
		return nil, err
	}
	var out []ui.Instance
	eachInstance(ctx, dk, b.state, func(inst restore.Instance, status string) {
		if status != "running" {
			return
		}
		i := ui.Instance{ID: inst.ID, Listen: inst.Listen, Started: inst.Started, Snapshot: inst.Snapshot,
			Starting: !answers(ctx, inst.Listen),
			Log:      filepath.Join(b.state, "restores", inst.ID, "workspace", "logs", "engine.log")}
		if m, err := manifest.Read(filepath.Join(inst.Snapshot, "manifest.json")); err == nil {
			i.Model = m.Launch.Model
		}
		out = append(out, i)
	})
	return out, nil
}

// answers is whether something listens there: up opens an instance's address
// only once the engine is ready.
func answers(ctx context.Context, listen string) bool {
	d := net.Dialer{Timeout: time.Second}
	conn, err := d.DialContext(ctx, "tcp", listen)
	if err != nil {
		return false
	}
	_ = conn.Close()
	return true
}

func (b backend) Snapshots(ctx context.Context) []ui.Snapshot {
	fits, err := hostFits(ctx, restore.ModeAuto, b.sock, dmtcp.DefaultTools())
	var out []ui.Snapshot
	for _, dir := range recordedSnapshots(b.state) {
		m, readErr := manifest.Read(filepath.Join(dir, "manifest.json"))
		if readErr != nil {
			continue
		}
		s := ui.Snapshot{Dir: dir, ID: m.ID, Model: m.Launch.Model, Platform: oci.PlatformTag(m),
			Driver: m.Hardware.Driver, CUDA: m.Hardware.CUDA, VLLM: m.Hardware.VLLM, Backend: m.Process.BackendName(),
			Ranks: m.Launch.Ranks, Fabric: m.Hardware.Fabric, Bytes: m.Bytes(), Stored: m.StoredBytes(),
			Files: len(m.Files), Created: m.CreatedAt}
		for _, f := range m.Files {
			s.Encoded = s.Encoded || f.Encoding != ""
		}
		if err != nil {
			s.Reason = err.Error()
		} else if err := fits(m); err != nil {
			s.Reason = err.Error()
		}
		out = append(out, s)
	}
	slices.SortFunc(out, func(a, b ui.Snapshot) int { return b.Created.Compare(a.Created) })
	return out
}

func (b backend) Catalog(ctx context.Context) ([]ui.CatalogRow, error) {
	ctx, cancel := context.WithTimeout(ctx, time.Minute)
	defer cancel()
	cfg, err := config.Load()
	if err != nil {
		return nil, err
	}
	var f ociFlags
	o := f.options(progress.New(io.Discard, progress.Plain))
	repo, _, err := oci.Repository(oci.Scheme+cfg.Registry+"/"+oci.CatalogRepository, o)
	if err != nil {
		return nil, err
	}
	gpus, _ := host.Inventory(ctx) // without one, no row fits
	fits, err := hostFits(ctx, restore.ModeAuto, b.sock, dmtcp.DefaultTools())
	if err != nil {
		return nil, err
	}
	cat, err := oci.FetchCatalog(ctx, repo)
	if err != nil {
		return nil, err
	}
	rows, err := catalogRows(ctx, cfg.Registry, repo, gpus, store.Store{Root: b.state}, fits, o)
	if err != nil {
		return nil, err
	}
	out := make([]ui.CatalogRow, len(rows))
	for i, r := range rows {
		model, _ := cat.Find(r.Model)
		_, err := os.Stat(filepath.Join(b.state, "licenses", r.Model))
		out[i] = ui.CatalogRow{Model: r.Model, Title: model.Title, Platform: r.Platform, Tag: r.Tag, GiB: r.GiB,
			Status: r.Status, Fits: r.fits, License: r.License, Gated: model.Gated, Accepted: err == nil}
	}
	return out, nil
}

// Models are the downloads of the Hub under <state>/models.
func (b backend) Models() []ui.Model {
	dirs, _ := filepath.Glob(filepath.Join(modelsDir(b.state), "*", "*"))
	var out []ui.Model
	for _, dir := range dirs {
		mark, err := hf.ReadMarker(dir)
		if err != nil {
			continue
		}
		m := ui.Model{Dir: dir, Repo: mark.Repo, Commit: mark.Commit, Complete: mark.Complete}
		_ = filepath.WalkDir(dir, func(_ string, e os.DirEntry, err error) error {
			if err != nil || e.IsDir() {
				return err
			}
			if info, err := e.Info(); err == nil {
				m.Bytes += info.Size()
				m.Files++
			}
			return nil
		})
		out = append(out, m)
	}
	return out
}

func (b backend) Garbage() (ui.Garbage, error) {
	s := store.Store{Root: b.state}
	if _, err := os.Stat(s.Blobs()); errors.Is(err, os.ErrNotExist) {
		return ui.Garbage{}, nil
	}
	all, loose, bytes, err := looseBlobs(s, usedBlobs(b.state))
	return ui.Garbage{Blobs: all, Loose: loose, Bytes: bytes}, err
}

func (b backend) Ping(ctx context.Context) ui.Ping {
	cfg, err := config.Load()
	if err != nil {
		return ui.Ping{Error: err.Error()}
	}
	name, _, _ := strings.Cut(cfg.Registry, "/")
	p := ui.Ping{URL: "https://" + name + "/v2/"}
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, p.URL, nil)
	if err != nil {
		p.Error = err.Error()
		return p
	}
	req.Header.Set("User-Agent", "warmctl")
	start := time.Now()
	resp, err := http.DefaultClient.Do(req)
	p.Millis = time.Since(start).Milliseconds()
	if err != nil {
		p.Error = err.Error()
		return p
	}
	_ = resp.Body.Close()
	p.Status = resp.StatusCode
	return p
}

func (b backend) Manifest(dir string) (json.RawMessage, error) {
	if !slices.Contains(recordedSnapshots(b.state), dir) {
		return nil, fmt.Errorf("%q is not a snapshot of this host", dir)
	}
	return os.ReadFile(filepath.Join(dir, "manifest.json"))
}

// RemoveSnapshot deletes a recorded snapshot: the files its manifest lists,
// the manifest first, so that what is left of a deletion cut short is no
// snapshot; then the directories that are empty. A file warmctl did not
// write stays. gc frees the blobs.
func (b backend) RemoveSnapshot(_ context.Context, dir string) error {
	if !filepath.IsAbs(dir) || !slices.Contains(recordedSnapshots(b.state), dir) {
		return fmt.Errorf("%q is not a snapshot of this host", dir)
	}
	m, err := manifest.Read(filepath.Join(dir, "manifest.json"))
	if err != nil {
		return err
	}
	if err := os.Remove(filepath.Join(dir, "manifest.json")); err != nil {
		return err
	}
	dirs := map[string]bool{dir: true}
	for _, f := range append(m.Files, manifest.File{Path: oci.DigestsFile}) {
		name := filepath.FromSlash(f.Path)
		if !filepath.IsLocal(name) {
			continue
		}
		if err := os.Remove(filepath.Join(dir, name)); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
		for d := filepath.Dir(name); d != "."; d = filepath.Dir(d) {
			dirs[filepath.Join(dir, d)] = true
		}
	}
	// The deepest first.
	var sorted []string
	for d := range dirs {
		sorted = append(sorted, d)
	}
	slices.SortFunc(sorted, func(a, b string) int { return len(b) - len(a) })
	for _, d := range sorted {
		_ = os.Remove(d) // one that is not empty stays
	}
	return nil
}

// RemoveModel deletes a download of the Hub under <state>/models.
func (b backend) RemoveModel(dir string) error {
	rel, err := filepath.Rel(modelsDir(b.state), dir)
	if err != nil || !filepath.IsLocal(rel) || strings.Count(rel, string(filepath.Separator)) != 1 {
		return fmt.Errorf("%q is not a download of this host", dir)
	}
	if _, err := hf.ReadMarker(dir); err != nil {
		return fmt.Errorf("%q is not a download of warmctl: %w", dir, err)
	}
	return os.RemoveAll(dir)
}
