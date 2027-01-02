package ui

import (
	"context"
	"encoding/json"
	"io/fs"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/progress"
)

// Run is the page of one `warmctl up --web-ui`, served by that up itself: how
// far the start is, then the engine, to talk to and to measure. It has nothing
// that changes the host.
//
// Until the engine serves, it does not look at the GPUs: another process that
// opens the driver slows the restore down.
type Run struct {
	door
	host    HostBackend
	name    string // the host's
	mux     *http.ServeMux
	job     *job
	history history
	checks  cached[Host]
	stars   starCount
	bench   sync.Mutex   // one benchmark at a time
	viewers atomic.Int32 // pages that follow the run

	mu       sync.Mutex
	log      []string
	snapshot *RunSnapshot
	failed   []Check // doctor's, after a start that failed
}

// RunSnapshot is what the page says of the snapshot.
type RunSnapshot struct {
	ID    string `json:"id"`
	Dir   string `json:"dir"`
	Share string `json:"share"` // the network file system it is read from, "" for a disk
	Model string `json:"model"` // the name requests use
	Bytes int64  `json:"bytes"`
	GPUs  int    `json:"gpus"`
	GPU   string `json:"gpu"`

	Driver string `json:"driver"`
	CUDA   string `json:"cuda"`
	VLLM   string `json:"vllm"`
}

// runView is a run as its page sees it.
type runView struct {
	View
	Host     string       `json:"host"`
	Snapshot *RunSnapshot `json:"snapshot"`
	Checks   []Check      `json:"checks"`
}

// NewRun makes the page of the up that command started now. It asks for the
// token, unless that is "".
func NewRun(command, token string, host HostBackend) *Run {
	now := time.Now()
	r := &Run{door: door{token, "warmctl_up"}, host: host, mux: http.NewServeMux()}
	r.job = &job{record: record{ID: strconv.FormatInt(now.UnixNano(), 36),
		Kind: "up", Command: command, Request: Request{Kind: "up"}, Started: now, State: running}}
	r.name, _ = os.Hostname()
	files, _ := fs.Sub(static, "static")
	r.mux.Handle("GET /", http.FileServerFS(files))
	r.mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, req *http.Request) {
		http.ServeFileFS(w, req, files, "run.html")
	})
	for pattern, fn := range map[string]func(http.ResponseWriter, *http.Request) error{
		"GET /api/run":            r.getRun,
		"GET /api/events":         r.events,
		"GET /api/host":           r.getHost,
		"GET /api/gpus":           r.getGPUs,
		"GET /api/history":        r.getHistory,
		"GET /api/history/engine": r.getEngineHistory,
		"GET /api/stars":          r.stars.answer,
		"POST /api/chat":          r.chat,
		"POST /api/bench":         r.benchmark,
	} {
		r.mux.HandleFunc(pattern, r.behind(fn))
	}
	r.mux.HandleFunc("POST /api/login", r.login)
	return r
}

func (r *Run) ServeHTTP(w http.ResponseWriter, req *http.Request) { guard(r.mux, w, req) }

// Event takes what the up logs (progress.Log.Watch).
func (r *Run) Event(e progress.Event) {
	if text := r.job.take(e.Event, e); text != "" {
		r.mu.Lock()
		r.log = append(r.log, stamp(e)+text)
		r.mu.Unlock()
	}
}

// Snapshot says what the up restores, once that is known.
func (r *Run) Snapshot(s RunSnapshot) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.snapshot = &s
}

func (r *Run) view() runView {
	r.mu.Lock()
	defer r.mu.Unlock()
	return runView{View: r.job.view(), Host: r.name, Snapshot: r.snapshot, Checks: orEmpty(r.failed)}
}

// since are the log's lines after the first n.
func (r *Run) since(n int) []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.log[n:len(r.log):len(r.log)]
}

func (r *Run) getRun(w http.ResponseWriter, _ *http.Request) error { return writeJSON(w, r.view()) }

// events streams the run: the log from its first line, and the state each
// time it changes. The page counts the seconds itself.
func (r *Run) events(w http.ResponseWriter, req *http.Request) error {
	r.viewers.Add(1)
	defer r.viewers.Add(-1)
	send := events(w)
	sent, last := 0, ""
	for {
		v := r.view()
		if lines := r.since(sent); len(lines) > 0 {
			send("log", lines)
			sent += len(lines)
		}
		same := v
		same.Seconds = 0
		if raw, _ := json.Marshal(same); string(raw) != last {
			last = string(raw)
			send("run", v)
		}
		if v.State != running {
			send("end", v)
			return nil
		}
		select {
		case <-req.Context().Done():
			return nil
		case <-time.After(pollEvery):
		}
	}
}

// End says how the up ended and lets the open pages hear it before the
// process, and the page with it, is gone. A failure comes with doctor's
// checks, if anybody looks.
func (r *Run) End(err error, stopped bool) {
	if err != nil && !stopped && r.viewers.Load() > 0 {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		checks := r.host.Host(ctx).Checks
		cancel()
		r.mu.Lock()
		r.failed = checks
		r.mu.Unlock()
	}
	r.job.mu.Lock()
	r.job.State, r.job.Ended, r.job.Error = done, time.Now(), text(err)
	switch {
	case stopped:
		r.job.State, r.job.Error = canceled, ""
	case err != nil:
		r.job.State = failed
	}
	r.job.mu.Unlock()
	for end := time.Now().Add(2 * time.Second); r.viewers.Load() > 0 && time.Now().Before(end); {
		time.Sleep(20 * time.Millisecond)
	}
}

// engine is the instance this up serves.
func (r *Run) engine() (Instance, error) {
	v := r.view()
	u, err := url.Parse(v.Serving)
	if v.Serving == "" || v.State != running || err != nil {
		return Instance{}, refuse(http.StatusConflict, "the model does not serve yet")
	}
	return Instance{ID: "the engine", Listen: u.Host, Started: v.Started, TLS: u.Scheme == "https"}, nil
}

// Watch samples the GPUs and the engine for the charts, from when the engine
// serves until ctx ends.
func (r *Run) Watch(ctx context.Context) {
	wait := pollEvery
	for {
		if i, err := r.engine(); err == nil {
			wait = sampleEvery
			r.sample(ctx, i)
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(wait):
		}
	}
}

func (r *Run) sample(ctx context.Context, i Instance) {
	ctx, cancel := context.WithTimeout(ctx, sampleEvery-time.Second)
	defer cancel()
	if gpus, err := r.host.GPUs(ctx); err == nil && len(gpus) > 0 {
		r.history.add(hostKey, sample{time.Now(), gpuValues(gpus)})
	}
	if got, err := i.samples(ctx); err == nil {
		r.history.addEngine(i.key(), counters{time.Now(), got})
	}
}

func (r *Run) getHost(w http.ResponseWriter, req *http.Request) error {
	if _, err := r.engine(); err != nil {
		return err
	}
	h, _ := r.checks.get(fresh(req), 20*time.Second, func() (Host, error) { return r.host.Host(req.Context()), nil })
	return writeJSON(w, h)
}

func (r *Run) getGPUs(w http.ResponseWriter, req *http.Request) error {
	if _, err := r.engine(); err != nil {
		return err
	}
	gpus, err := r.host.GPUs(req.Context())
	if err != nil {
		return err
	}
	return writeJSON(w, orEmpty(gpus))
}

func (r *Run) getHistory(w http.ResponseWriter, req *http.Request) error {
	return r.history.answer(w, req, hostKey)
}

func (r *Run) getEngineHistory(w http.ResponseWriter, req *http.Request) error {
	i, err := r.engine()
	if err != nil {
		return err
	}
	return r.history.answer(w, req, i.key())
}

func (r *Run) chat(w http.ResponseWriter, req *http.Request) error {
	i, err := r.engine()
	if err != nil {
		return err
	}
	return i.chat(w, req)
}

func (r *Run) benchmark(w http.ResponseWriter, req *http.Request) error {
	i, err := r.engine()
	if err != nil {
		return err
	}
	if !r.bench.TryLock() {
		return refuse(http.StatusConflict, "a benchmark runs already")
	}
	defer r.bench.Unlock()
	return i.bench(w, req)
}
