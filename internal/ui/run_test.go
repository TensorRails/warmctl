package ui

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/progress"
)

// looked counts how often the page looks at the host.
type looked struct {
	fake
	gpuReads, checks atomic.Int32
}

func (l *looked) GPUs(context.Context) ([]GPU, error) {
	l.gpuReads.Add(1)
	return []GPU{{Name: "NVIDIA H200", MemoryMiB: 1000, UsedMiB: 600}}, nil
}

func (l *looked) Host(context.Context) Host {
	l.checks.Add(1)
	return Host{Name: "h", Checks: []Check{{Status: "fail", Name: "docker", Fix: "start it"}}}
}

// page is a run's page as a browser reads it.
type page struct {
	*testing.T
	url string
}

func (p page) get(path string, out any) int {
	p.Helper()
	res, err := http.Get(p.url + path)
	if err != nil {
		p.Fatal(err)
	}
	defer res.Body.Close()
	if out != nil {
		if err := json.NewDecoder(res.Body).Decode(out); err != nil {
			p.Fatalf("%s: %v", path, err)
		}
	}
	return res.StatusCode
}

func (p page) post(path, body string) string {
	p.Helper()
	req, _ := http.NewRequest("POST", p.url+path, strings.NewReader(body))
	req.Header.Set("X-Warmctl", "1")
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		p.Fatal(err)
	}
	defer res.Body.Close()
	raw, _ := io.ReadAll(res.Body)
	return fmt.Sprint(res.StatusCode, " ", string(raw))
}

// follow reads the run's events into a channel that closes with the stream.
func (p page) follow() <-chan string {
	p.Helper()
	res, err := http.Get(p.url + "/api/events")
	if err != nil {
		p.Fatal(err)
	}
	out := make(chan string, 1000)
	go func() {
		defer close(out)
		defer res.Body.Close()
		for sc := bufio.NewScanner(res.Body); sc.Scan(); {
			out <- sc.Text()
		}
	}()
	return out
}

// until is what the events say up to the first line with what in it.
func (p page) until(events <-chan string, what string) string {
	p.Helper()
	var seen []string
	timeout := time.After(10 * time.Second)
	for {
		select {
		case line, ok := <-events:
			seen = append(seen, line)
			if strings.Contains(line, what) {
				return strings.Join(seen, "\n")
			}
			if !ok {
				p.Fatalf("the events ended without %q: %q", what, seen)
			}
		case <-timeout:
			p.Fatalf("no %q in %q", what, seen)
		}
	}
}

// start is a run whose up has begun, with its log.
func start(t *testing.T, h HostBackend) (*Run, *progress.Log, page) {
	t.Helper()
	r := NewRun("warmctl up /snaps/x --web-ui :8080", "", h)
	p := progress.New(io.Discard, progress.Plain)
	p.Watch(r.Event)
	web := httptest.NewServer(r)
	t.Cleanup(web.Close)
	p.Printf("snapshot x: profile x, 1 ranks, 2.00 GiB")
	return r, p, page{t, web.URL}
}

// tokens is an engine that answers with n tokens whatever is asked, and keeps
// the bodies of the requests.
func tokens(t *testing.T, n int, maxLen int) (url string, asked *atomic.Value) {
	asked = &atomic.Value{}
	e := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			fmt.Fprintf(w, `{"data":[{"id":"glm","max_model_len":%d}]}`, maxLen)
		case "/metrics":
			fmt.Fprint(w, metricsText)
		default:
			raw, _ := io.ReadAll(r.Body)
			asked.Store(string(raw))
			for i := 0; i < n && r.Context().Err() == nil; i++ {
				fmt.Fprint(w, `data: {"choices":[{"text":"x","delta":{"content":"x"}}]}`+"\n\n")
				w.(http.Flusher).Flush()
				time.Sleep(time.Millisecond)
			}
			fmt.Fprintf(w, `data: {"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":%d}}`+"\n\n", n)
		}
	}))
	t.Cleanup(e.Close)
	return e.URL, asked
}

// The page shows a start from its first line, and then the engine.
func TestRun(t *testing.T) {
	host := &looked{}
	r, log, web := start(t, host)
	r.Snapshot(RunSnapshot{ID: "x", Model: "glm", Share: "my-share", GPUs: 8})
	ctx, stop := context.WithCancel(context.Background())
	defer stop()
	go r.Watch(ctx)

	events := web.follow()
	web.until(events, "snapshot x: profile x")
	web.until(events, `"share":"my-share"`)
	done := log.Track(func() progress.Status { return progress.Status{Text: "read 1 of 2", Done: 1, Total: 2} })
	web.until(events, `"task":{"text":"read 1 of 2","done":1,"total":2}`)
	done()
	log.Printf("receiver x started")
	web.until(events, `"stage":1`)
	for _, path := range []string{"/api/gpus", "/api/host", "/api/history/engine"} {
		if code := web.get(path, nil); code != 409 {
			t.Errorf("%s before the engine serves: HTTP %d", path, code)
		}
	}
	if got := web.post("/api/chat", `{"messages":[{"role":"user","content":"hi"}]}`); !strings.HasPrefix(got, "409") {
		t.Errorf("chat before the engine serves: %s", got)
	}
	if n := host.gpuReads.Load() + host.checks.Load(); n != 0 {
		t.Errorf("looked at the GPUs %d times during the restore", n)
	}

	url, _ := tokens(t, 3, 0)
	log.Marker("serving started 29.5s")
	log.Printf("serving x on %s", url)
	web.until(events, `"seconds":29.5`)
	if got := web.post("/api/chat", `{"messages":[{"role":"user","content":"hi"}],"max_tokens":9}`); !strings.Contains(got, `"completion_tokens":3`) {
		t.Errorf("chat: %s", got)
	}
	eventually(t, "samples of the GPUs and the engine", func() bool {
		var gpus, engine Chart
		web.get("/api/history", &gpus)
		web.get("/api/history/engine", &engine)
		return gpus.Series["used"] != nil && engine.Series["running"] != nil
	})
	// One that comes late sees it all.
	late := web.until(web.follow(), "event: run")
	if !strings.Contains(late, "snapshot x") || !strings.Contains(late, "serving started") {
		t.Errorf("a late page: %s", late)
	}
	stop()
	go r.End(nil, false)
	web.until(events, "event: end")
}

// A start that fails says why and what doctor finds, and waits for the pages
// to hear it; the failure of one that was stopped is not one.
func TestRunFails(t *testing.T) {
	host := &looked{}
	r, _, web := start(t, host)
	events := web.follow()
	web.until(events, "event: run")
	r.End(errors.New("no free GPU"), false)
	if got := web.until(events, "event: end"); !strings.Contains(got, `"state":"failed"`) ||
		!strings.Contains(got, "no free GPU") || !strings.Contains(got, `"fix":"start it"`) {
		t.Errorf("the end: %s", got)
	}

	host = &looked{}
	r, _, _ = start(t, host)
	r.End(errors.New("context canceled"), true)
	if v := r.view(); v.State != canceled || v.Error != "" || host.checks.Load() != 0 {
		t.Errorf("stopped: %+v, %d checks", v, host.checks.Load())
	}
}

func TestBench(t *testing.T) {
	r, log, web := start(t, &looked{})
	url, asked := tokens(t, 20, 1000)
	log.Printf("serving x on %s", url)
	got := web.post("/api/bench", `{"prompt":16,"answer":20}`)
	var steps []benchStep
	for line := range strings.Lines(got) {
		var s benchStep
		if data, ok := strings.CutPrefix(line, "data: {"); ok && json.Unmarshal([]byte("{"+data), &s) == nil && s.Done {
			steps = append(steps, s)
		}
	}
	if !strings.Contains(got, "event: end") || len(steps) != len(benchUsers) {
		t.Fatalf("%d steps in %s", len(steps), got)
	}
	for i, s := range steps {
		if s.Users != benchUsers[i] || s.Each <= 0 || s.TTFT <= 0 || s.TTFT95 < s.TTFT || s.Next <= 0 || s.Next > .1 {
			t.Errorf("step %+v", s)
		}
	}
	if steps[1].Rate < 2*steps[0].Rate {
		t.Errorf("4 users get %.0f tok/s, one %.0f", steps[1].Rate, steps[0].Rate)
	}
	var body struct {
		Prompt    []int `json:"prompt"`
		IgnoreEOS bool  `json:"ignore_eos"`
		MaxTokens int   `json:"max_tokens"`
	}
	if err := json.Unmarshal([]byte(asked.Load().(string)), &body); err != nil || len(body.Prompt) != 16 ||
		!body.IgnoreEOS || body.MaxTokens != 20 || slices.Max(body.Prompt) == slices.Min(body.Prompt) {
		t.Errorf("asked %+v, %v", body, err)
	}
	for in, want := range map[string]string{
		`{"prompt":990,"answer":20}`: "the model takes 1000 tokens", `{"prompt":0,"answer":20}`: "prompt is 1 to",
	} {
		if got := web.post("/api/bench", in); !strings.HasPrefix(got, "400") || !strings.Contains(got, want) {
			t.Errorf("%s: %s", in, got)
		}
	}
	r.bench.Lock()
	if got := web.post("/api/bench", `{"prompt":16,"answer":20}`); !strings.HasPrefix(got, "409") {
		t.Errorf("a second benchmark: %s", got)
	}
}

// A benchmark that the engine refuses says so, and one whose page is gone
// stops.
func TestBenchStops(t *testing.T) {
	_, log, web := start(t, &looked{})
	url, _ := tokens(t, 0, 0)
	log.Printf("serving x on %s", url)
	if got := web.post("/api/bench", `{"prompt":16,"answer":20}`); !strings.Contains(got, "event: error") ||
		strings.Contains(got, "event: end") {
		t.Errorf("an engine without an answer: %s", got)
	}

	r, log, web := start(t, &looked{})
	url, _ = tokens(t, 100000, 0)
	log.Printf("serving x on %s", url)
	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, "POST", web.url+"/api/bench", strings.NewReader(`{"prompt":16,"answer":20}`))
	req.Header.Set("X-Warmctl", "1")
	if res, err := http.DefaultClient.Do(req); err == nil {
		_, _ = io.Copy(io.Discard, res.Body)
		res.Body.Close()
	}
	eventually(t, "the next benchmark may start", func() bool { ok := r.bench.TryLock(); return ok })
}

func TestRunPage(t *testing.T) {
	_, _, web := start(t, &looked{})
	res, err := http.Get(web.url + "/")
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	raw, _ := io.ReadAll(res.Body)
	if !strings.Contains(string(raw), "run.js") || res.Header.Get("Content-Security-Policy") == "" {
		t.Errorf("HTTP %d: %s", res.StatusCode, raw)
	}
	// Another site's page cannot send the header.
	res, err = http.Post(web.url+"/api/bench", "text/plain", strings.NewReader(`{"prompt":16,"answer":20}`))
	if err != nil {
		t.Fatal(err)
	}
	res.Body.Close()
	if res.StatusCode != 403 {
		t.Errorf("without X-Warmctl: HTTP %d", res.StatusCode)
	}
}

// With a token, the page itself is all that is open. Its cookie is the port's:
// another up of the host has its own.
func TestRunToken(t *testing.T) {
	r := NewRun("warmctl up /snaps/x --web-ui :8080", "SECRET", &looked{})
	do := func(method, path, body string, header ...string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(method, "http://h:8080"+path, strings.NewReader(body))
		req.Header.Set("X-Warmctl", "1")
		for i := 0; i < len(header); i += 2 {
			req.Header.Set(header[i], header[i+1])
		}
		w := httptest.NewRecorder()
		r.ServeHTTP(w, req)
		return w
	}
	for _, path := range []string{"/", "/run.js"} {
		if w := do("GET", path, ""); w.Code != 200 || strings.Contains(w.Body.String(), "SECRET") {
			t.Errorf("%s: HTTP %d", path, w.Code)
		}
	}
	for path, method := range map[string]string{"/api/run": "GET", "/api/events": "GET", "/api/host": "GET", "/api/gpus": "GET",
		"/api/history": "GET", "/api/history/engine": "GET", "/api/stars": "GET", "/api/chat": "POST", "/api/bench": "POST"} {
		if w := do(method, path, "{}"); w.Code != 401 {
			t.Errorf("%s without the token: HTTP %d", path, w.Code)
		}
	}
	if w := do("POST", "/api/login", `{"token":"secret"}`); w.Code != 401 {
		t.Errorf("another token: HTTP %d", w.Code)
	}
	w := do("POST", "/api/login", `{"token":" SECRET\n"}`)
	set := strings.Split(w.Header().Get("Set-Cookie"), ";")[0]
	if w.Code != 200 || set != "warmctl_up_8080=SECRET" {
		t.Fatalf("login: HTTP %d, %q", w.Code, set)
	}
	if w := do("GET", "/api/run", "", "Cookie", set); w.Code != 200 || strings.Contains(w.Body.String(), "SECRET") {
		t.Errorf("signed in: HTTP %d, %s", w.Code, w.Body)
	}
	if w := do("GET", "/api/run", "", "Cookie", "warmctl_up_8081=SECRET"); w.Code != 401 {
		t.Errorf("another port's cookie: HTTP %d", w.Code)
	}
}
