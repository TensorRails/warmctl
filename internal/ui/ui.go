// Package ui is warmctl's web console: one page and a JSON API on one port.
// What it starts are warmctl commands, each a process of its own that
// outlives the console, so that an instance serves on when the console
// stops. What it shows of the host comes from a Backend.
package ui

import (
	"context"
	"crypto/rand"
	"crypto/subtle"
	"embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/hf"
)

//go:embed static
var static embed.FS

// HostBackend looks at this host: the page of an up needs no more.
type HostBackend interface {
	Host(ctx context.Context) Host
	GPUs(ctx context.Context) ([]GPU, error)
}

// Backend answers what the console shows of this host.
type Backend interface {
	HostBackend
	Instances(ctx context.Context) ([]Instance, error)
	Snapshots(ctx context.Context) []Snapshot
	Catalog(ctx context.Context) ([]CatalogRow, error)
	Models() []Model
	Garbage() (Garbage, error)
	// Ping asks the configured registry for its API version.
	Ping(ctx context.Context) Ping
	// Manifest is the manifest.json of a snapshot of this host.
	Manifest(dir string) (json.RawMessage, error)
	RemoveSnapshot(ctx context.Context, dir string) error
	RemoveModel(dir string) error
}

// Host is what does not change from one second to the next.
type Host struct {
	Name     string     `json:"name"`
	Version  string     `json:"version"`
	Mode     string     `json:"mode"`
	Checks   []Check    `json:"checks"`
	Hardware []Hardware `json:"hardware"`
	State    string     `json:"state_dir"`
	DiskFree int64      `json:"disk_free"`
	DiskSize int64      `json:"disk_size"`
	Registry string     `json:"registry"`
	Mirrors  []string   `json:"mirrors"`
	Cache    string     `json:"cache"`
	User     string     `json:"user"`
}

// Check is one line of warmctl doctor and, when it failed and a command can
// repair it, that command.
type Check struct {
	Status string `json:"status"` // ok, warn, fail or skip
	Name   string `json:"name"`
	Detail string `json:"detail"`
	Fix    string `json:"fix,omitempty"`
}

// GPU is a device of this host and who has it.
type GPU struct {
	Index     int    `json:"index"`
	Name      string `json:"name"`
	MemoryMiB int64  `json:"memory_mib"`
	UsedMiB   int64  `json:"used_mib"`
	Util      int    `json:"util"` // percent of the time it computed
	Watts     int    `json:"watts"`
	Driver    string `json:"driver"`
	Fabric    bool   `json:"fabric"`
	// Busy: a process computes on it, or a warmctl run holds it.
	Busy bool `json:"busy"`
}

// Hardware is a GPU model snapshots support; Here counts this host's.
type Hardware struct {
	ID        string `json:"id"`
	Name      string `json:"name"`
	MemoryMiB int64  `json:"memory_mib"`
	Arch      string `json:"arch"`
	NVLink    bool   `json:"nvlink"`
	Here      int    `json:"here"`
}

// Instance is an engine that serves.
type Instance struct {
	ID       string    `json:"id"`
	Listen   string    `json:"listen"`
	Started  time.Time `json:"started"`
	Snapshot string    `json:"snapshot"`
	Model    string    `json:"model"`
	// Log is the engine's log file, "" when there is none to read.
	Log string `json:"-"`
	// Job is the console's job that runs it, "" for one started elsewhere.
	Job string `json:"job"`
	// Starting: its container runs and it does not answer yet.
	Starting bool `json:"starting"`
	// TLS: it answers HTTPS alone.
	TLS bool `json:"-"`
}

// Snapshot is one on this host's disk.
type Snapshot struct {
	Dir      string    `json:"dir"`
	ID       string    `json:"id"`
	Model    string    `json:"model"`
	Platform string    `json:"platform"`
	Driver   string    `json:"driver"`
	CUDA     string    `json:"cuda"`
	VLLM     string    `json:"vllm"`
	Backend  string    `json:"backend"`
	Ranks    int       `json:"ranks"`
	Fabric   bool      `json:"fabric"`
	Bytes    int64     `json:"bytes"`
	Stored   int64     `json:"stored"`
	Encoded  bool      `json:"encoded"`
	Files    int       `json:"files"`
	Created  time.Time `json:"created"`
	// Reason is why this host cannot restore it, "" when it can.
	Reason string `json:"reason"`
}

// CatalogRow is a snapshot of the registry's catalog.
type CatalogRow struct {
	Model    string  `json:"model"`
	Title    string  `json:"title"`
	Platform string  `json:"platform"`
	Tag      string  `json:"tag"`
	GiB      float64 `json:"gib"`
	Status   string  `json:"status"`
	Fits     bool    `json:"fits"`
	License  string  `json:"license"`
	// Gated and Accepted: up asks for --accept-license once.
	Gated    bool `json:"gated"`
	Accepted bool `json:"accepted"`
}

// Model is a model directory build can take.
type Model struct {
	Dir      string `json:"dir"`
	Repo     string `json:"repo"`
	Commit   string `json:"commit"`
	Complete bool   `json:"complete"`
	Bytes    int64  `json:"bytes"`
	Files    int    `json:"files"`
}

// Garbage is what gc would remove.
type Garbage struct {
	Blobs int   `json:"blobs"`
	Loose int   `json:"loose"`
	Bytes int64 `json:"bytes"`
}

// Ping is how the registry answered.
type Ping struct {
	URL    string `json:"url"`
	Status int    `json:"status"`
	Millis int64  `json:"ms"`
	Error  string `json:"error,omitempty"`
}

// Options of a Server.
type Options struct {
	Backend Backend
	// State is warmctl's state directory; the console keeps its jobs and its
	// token under <State>/ui.
	State string
	// Docker is passed on to the commands, "" for their default.
	Docker string
	// Listen is the console's own address, which no instance may get.
	Listen string
	// Program runs the jobs; tests replace it.
	Program string
}

// Server is the console.
type Server struct {
	o     Options
	b     Backend
	jobs  *jobs
	token string
	mux   *http.ServeMux

	mu      sync.Mutex
	hfToken string
	hfFrom  string // "host" or "console"
	host    cached[Host]
	catalog cached[[]CatalogRow]
	stars   starCount
	avatars map[string]*cached[[]byte]
	history history
}

// New opens the console's state and picks up the jobs an earlier one left.
func New(o Options) (*Server, error) {
	dir := filepath.Join(o.State, "ui")
	if err := os.MkdirAll(filepath.Join(dir, "jobs"), 0o700); err != nil {
		return nil, err
	}
	token, err := openToken(filepath.Join(dir, "token"))
	if err != nil {
		return nil, err
	}
	s := &Server{o: o, b: o.Backend, token: token, jobs: newJobs(filepath.Join(dir, "jobs"), o.Program)}
	if s.hfToken = hf.Token(); s.hfToken != "" {
		s.hfFrom = "host"
	}
	s.routes()
	return s, s.jobs.load()
}

// Token is what a browser signs in with.
func (s *Server) Token() string { return s.token }

// openToken reads the token of earlier consoles, or makes one: the address
// printed at the first start keeps working.
func openToken(name string) (string, error) {
	raw, err := os.ReadFile(name)
	if token := strings.TrimSpace(string(raw)); err == nil && len(token) >= 32 {
		return token, nil
	}
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return "", err
	}
	random := make([]byte, 24)
	if _, err := rand.Read(random); err != nil {
		return "", err
	}
	token := hex.EncodeToString(random)
	return token, os.WriteFile(name, []byte(token+"\n"), 0o600)
}

func (s *Server) routes() {
	s.mux = http.NewServeMux()
	files, _ := fs.Sub(static, "static")
	s.mux.Handle("GET /", http.FileServerFS(files))
	s.mux.HandleFunc("POST /api/login", s.login)
	for pattern, fn := range map[string]func(http.ResponseWriter, *http.Request) error{
		"GET /api/host":                   s.getHost,
		"GET /api/stars":                  s.stars.answer,
		"GET /api/live":                   s.getLive,
		"GET /api/storage":                s.getStorage,
		"GET /api/catalog":                s.getCatalog,
		"GET /api/manifest":               s.getManifest,
		"GET /api/registry":               s.getRegistry,
		"POST /api/snapshots/delete":      s.deleteSnapshot,
		"POST /api/models/delete":         s.deleteModel,
		"POST /api/command":               s.command,
		"POST /api/jobs":                  s.startJob,
		"GET /api/jobs/{id}/events":       s.jobEvents,
		"POST /api/jobs/{id}/cancel":      s.cancelJob,
		"POST /api/jobs/{id}/dismiss":     s.dismissJob,
		"POST /api/instances/{id}/stop":   s.stopInstance,
		"POST /api/instances/{id}/chat":   s.chat,
		"GET /api/instances/{id}/metrics": s.metrics,
		"GET /api/instances/{id}/history": s.getHistory,
		"GET /api/history":                s.getHistory,
		"GET /api/instances/{id}/log":     s.engineLog,
		"GET /api/hf/search":              s.searchHub,
		"GET /api/hf/avatar/{name}":       s.getAvatar,
		"GET /api/model":                  s.inspectModel,
		"POST /api/hf/token":              s.setHubToken,
	} {
		s.mux.HandleFunc(pattern, answer(func(w http.ResponseWriter, r *http.Request) error {
			if !s.signedIn(r) {
				return refuse(http.StatusUnauthorized, "sign in with the console's token")
			}
			return fn(w, r)
		}))
	}
}

// answer makes a handler of fn, whose error is the answer.
func answer(fn func(http.ResponseWriter, *http.Request) error) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if err := fn(w, r); err != nil {
			writeError(w, statusOf(err), err)
		}
	}
}

// ServeHTTP is guard; the token keeps out the host's other users.
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) { guard(s.mux, w, r) }

// guard checks every request before next gets it. A page of another site
// cannot send the header a change needs without asking first, which nothing
// here answers, and cannot read an answer.
func guard(next http.Handler, w http.ResponseWriter, r *http.Request) {
	h := w.Header()
	h.Set("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "+
		"frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
	h.Set("X-Content-Type-Options", "nosniff")
	h.Set("Referrer-Policy", "no-referrer")
	h.Set("Cache-Control", "no-store")
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		if r.Header.Get("X-Warmctl") == "" {
			writeError(w, http.StatusForbidden, errors.New("the X-Warmctl header is missing"))
			return
		}
		r.Body = http.MaxBytesReader(w, r.Body, 1<<20)
	}
	next.ServeHTTP(w, r)
}

const cookie = "warmctl_ui"

func (s *Server) signedIn(r *http.Request) bool {
	got, bearer := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer ")
	if c, err := r.Cookie(cookie); err == nil && !bearer {
		got = c.Value
	}
	return s.isToken(got)
}

func (s *Server) isToken(got string) bool {
	return subtle.ConstantTimeCompare([]byte(got), []byte(s.token)) == 1
}

func (s *Server) login(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Token string `json:"token"`
	}
	if err := readJSON(r, &in); err != nil || !s.isToken(strings.TrimSpace(in.Token)) {
		writeError(w, http.StatusUnauthorized, errors.New("this is not the console's token"))
		return
	}
	http.SetCookie(w, &http.Cookie{Name: cookie, Value: s.token, Path: "/", HttpOnly: true, Secure: r.TLS != nil,
		SameSite: http.SameSiteStrictMode, MaxAge: 30 * 24 * 3600})
	_ = writeJSON(w, map[string]bool{"ok": true})
}

// cached keeps an answer that takes long to get.
type cached[T any] struct {
	mu    sync.Mutex
	value T
	at    time.Time
}

func (c *cached[T]) get(fresh bool, keep time.Duration, fn func() (T, error)) (T, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if !fresh && !c.at.IsZero() && time.Since(c.at) < keep {
		return c.value, nil
	}
	v, err := fn()
	if err == nil {
		c.value, c.at = v, time.Now()
	}
	return v, err
}

func fresh(r *http.Request) bool { return r.URL.Query().Get("fresh") != "" }

func (s *Server) getHost(w http.ResponseWriter, r *http.Request) error {
	h, _ := s.host.get(fresh(r), 20*time.Second, func() (Host, error) { return s.b.Host(r.Context()), nil })
	s.mu.Lock()
	from := s.hfFrom
	s.mu.Unlock()
	return writeJSON(w, struct {
		Host
		Fix     string `json:"fix"`
		Listen  string `json:"listen"`
		TLS     bool   `json:"tls"`
		HFToken string `json:"hf_token"`
	}{h, FixAll(h.Checks), s.o.Listen, r.TLS != nil, from})
}

// FixAll is one command that repairs every check that has a repair. The
// order is the checks', so Docker is there before its runtime is set up.
func FixAll(checks []Check) string {
	var fixes []string
	for _, c := range checks {
		if c.Fix != "" {
			fixes = append(fixes, c.Fix)
		}
	}
	return strings.Join(fixes, " && \\\n")
}

// getLive is what the page asks for every second or two.
func (s *Server) getLive(w http.ResponseWriter, r *http.Request) error {
	gpus, gpuErr := s.b.GPUs(r.Context())
	instances, err := s.instances(r.Context())
	return writeJSON(w, map[string]any{"gpus": orEmpty(gpus), "gpu_error": text(gpuErr),
		"instances": orEmpty(instances), "instance_error": text(err), "jobs": s.jobs.views()})
}

func (s *Server) getStorage(w http.ResponseWriter, r *http.Request) error {
	garbage, err := s.b.Garbage()
	return writeJSON(w, map[string]any{"snapshots": orEmpty(s.b.Snapshots(r.Context())),
		"models": orEmpty(s.b.Models()), "garbage": garbage, "garbage_error": text(err)})
}

func (s *Server) getCatalog(w http.ResponseWriter, r *http.Request) error {
	rows, err := s.catalog.get(fresh(r), 5*time.Minute, func() ([]CatalogRow, error) {
		return s.b.Catalog(r.Context())
	})
	return writeJSON(w, map[string]any{"rows": orEmpty(rows), "error": text(err)})
}

func (s *Server) getManifest(w http.ResponseWriter, r *http.Request) error {
	raw, err := s.b.Manifest(r.URL.Query().Get("dir"))
	if err != nil {
		return refuse(http.StatusNotFound, "%v", err)
	}
	return writeJSON(w, raw)
}

func (s *Server) getRegistry(w http.ResponseWriter, r *http.Request) error {
	return writeJSON(w, s.b.Ping(r.Context()))
}

// deleteSnapshot removes a snapshot nothing uses.
func (s *Server) deleteSnapshot(w http.ResponseWriter, r *http.Request) error {
	dir, err := s.unused(r)
	if err != nil {
		return err
	}
	if err := s.b.RemoveSnapshot(r.Context(), dir); err != nil {
		return err
	}
	return writeJSON(w, map[string]bool{"ok": true})
}

func (s *Server) deleteModel(w http.ResponseWriter, r *http.Request) error {
	dir, err := s.unused(r)
	if err != nil {
		return err
	}
	if err := s.b.RemoveModel(dir); err != nil {
		return err
	}
	return writeJSON(w, map[string]bool{"ok": true})
}

// unused reads the directory a request names and refuses it while an
// instance or a job has it.
func (s *Server) unused(r *http.Request) (string, error) {
	var in struct {
		Dir string `json:"dir"`
	}
	if err := readJSON(r, &in); err != nil {
		return "", err
	}
	instances, err := s.instances(r.Context())
	if err != nil {
		// Without Docker's answer nobody knows what serves from it.
		return "", refuse(http.StatusConflict, "cannot tell whether an instance uses it: %v", err)
	}
	for _, i := range instances {
		if i.Snapshot == in.Dir {
			return "", refuse(http.StatusConflict, "instance %s runs from it: stop it first", i.ID)
		}
	}
	if j := s.jobs.using(in.Dir); j != "" {
		return "", refuse(http.StatusConflict, "%s uses it: wait for it or cancel it", j)
	}
	return in.Dir, nil
}

// refusal is an error with the HTTP status to say it with.
type refusal struct {
	status int
	error
}

func refuse(status int, format string, args ...any) error {
	return refusal{status, fmt.Errorf(format, args...)}
}

func statusOf(err error) int {
	var r refusal
	if errors.As(err, &r) {
		return r.status
	}
	return http.StatusInternalServerError
}

func text(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

// orEmpty makes a nil list [] in JSON.
func orEmpty[T any](list []T) []T {
	if list == nil {
		return []T{}
	}
	return list
}

func readJSON(r *http.Request, out any) error {
	dec := json.NewDecoder(r.Body)
	dec.DisallowUnknownFields()
	if err := dec.Decode(out); err != nil {
		return refuse(http.StatusBadRequest, "the request: %v", err)
	}
	return nil
}

func writeJSON(w http.ResponseWriter, v any) error {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	_ = json.NewEncoder(w).Encode(v) // the client went away
	return nil
}

func writeError(w http.ResponseWriter, status int, err error) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
}
