package ui

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"
	"time"
)

// TestMain doubles as warmctl: the console's jobs run this binary.
func TestMain(m *testing.M) {
	if os.Getenv("FAKE_WARMCTL") == "" {
		os.Exit(m.Run())
	}
	event := func(text string) { fmt.Printf("{\"seconds\":1.5,\"event\":%q}\n", text) }
	switch os.Args[1] {
	case "up":
		ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGTERM)
		defer stop()
		event("receiver warmctl-x started")
		fmt.Println(`{"seconds":2,"event":"staged 1 of 2","task":true,"done":1,"total":2}`)
		event("weights reloaded and fingerprints match")
		if f := os.Getenv("FAKE_WAIT"); f != "" {
			for _, err := os.Stat(f); err != nil; _, err = os.Stat(f) {
				time.Sleep(10 * time.Millisecond)
			}
		}
		fmt.Println("serving started 12.5s")
		event("serving x on http://127.0.0.1:8123")
		<-ctx.Done()
		event("up completed")
	case "pull":
		if strings.Contains(strings.Join(os.Args, " "), "bad") {
			fmt.Println("error: cannot pull bad:\n  no such tag")
			os.Exit(1)
		}
		fmt.Printf("token %q\n", os.Getenv("HF_TOKEN"))
		fmt.Println("/var/lib/warmctl/pulled/abc")
	case "gc":
		// A log that only mentions an error is not a failure.
		fmt.Println("error: of someone else\nfreed 1.00 GiB")
	}
}

type fake struct {
	Backend
	instances []Instance
	gpus      []GPU
	removed   string
	err       error
}

func (f *fake) Host(context.Context) Host                        { return Host{Name: "h", DiskFree: 1 << 40} }
func (f *fake) GPUs(context.Context) ([]GPU, error)              { return f.gpus, nil }
func (f *fake) Instances(context.Context) ([]Instance, error)    { return f.instances, f.err }
func (f *fake) RemoveSnapshot(_ context.Context, d string) error { f.removed = d; return nil }

func console(t *testing.T, b *fake, state string) *Server {
	t.Helper()
	t.Setenv("FAKE_WARMCTL", "1")
	t.Setenv("HF_TOKEN", "")
	t.Setenv("HF_HOME", t.TempDir())
	s, err := New(Options{Backend: b, State: state, Listen: "127.0.0.1:8088", Program: os.Args[0]})
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func call(t *testing.T, s *Server, method, path, body string, out any) int {
	t.Helper()
	r := httptest.NewRequest(method, path, strings.NewReader(body))
	r.Header.Set("Authorization", "Bearer "+s.Token())
	r.Header.Set("X-Warmctl", "1")
	w := httptest.NewRecorder()
	s.ServeHTTP(w, r)
	if out != nil {
		if err := json.Unmarshal(w.Body.Bytes(), out); err != nil {
			t.Fatalf("%s %s: %v in %q", method, path, err, w.Body)
		}
	}
	return w.Code
}

func eventually(t *testing.T, what string, ok func() bool) {
	t.Helper()
	for end := time.Now().Add(10 * time.Second); !ok(); time.Sleep(20 * time.Millisecond) {
		if time.Now().After(end) {
			t.Fatalf("not in 10 s: %s", what)
		}
	}
}

func TestAccess(t *testing.T) {
	s := console(t, &fake{}, t.TempDir())
	do := func(method, path, body string, header ...string) *httptest.ResponseRecorder {
		r := httptest.NewRequest(method, path, strings.NewReader(body))
		for i := 0; i < len(header); i += 2 {
			r.Header.Set(header[i], header[i+1])
		}
		w := httptest.NewRecorder()
		s.ServeHTTP(w, r)
		return w
	}
	for name, c := range map[string]struct {
		w    *httptest.ResponseRecorder
		want int
	}{
		"the page is open":           {do("GET", "/", ""), 200},
		"the API is not":             {do("GET", "/api/live", ""), 401},
		"a wrong token":              {do("GET", "/api/live", "", "Authorization", "Bearer x"), 401},
		"no token, a change":         {do("POST", "/api/jobs", `{"kind":"gc"}`, "X-Warmctl", "1"), 401},
		"another site's form":        {do("POST", "/api/jobs", `{"kind":"gc"}`, "Cookie", s.cookie+"="+s.Token()), 403},
		"another site's login":       {do("POST", "/api/login", `{"token":"`+s.Token()+`"}`), 403},
		"login with a wrong token":   {do("POST", "/api/login", `{"token":"x"}`, "X-Warmctl", "1"), 401},
		"login with an empty token":  {do("POST", "/api/login", `{"token":""}`, "X-Warmctl", "1"), 401},
		"a cookie with a wrong name": {do("GET", "/api/live", "", "Cookie", "x="+s.Token()), 401},
	} {
		if c.w.Code != c.want {
			t.Errorf("%s: HTTP %d, want %d", name, c.w.Code, c.want)
		}
	}
	w := do("POST", "/api/login", `{"token":"`+s.Token()+`"}`, "X-Warmctl", "1")
	set := w.Header().Get("Set-Cookie")
	if w.Code != 200 || !strings.Contains(set, "HttpOnly") || !strings.Contains(set, "SameSite=Strict") {
		t.Fatalf("login: HTTP %d, cookie %q", w.Code, set)
	}
	if w := do("GET", "/api/live", "", "Cookie", strings.Split(set, ";")[0]); w.Code != 200 {
		t.Errorf("signed in: HTTP %d", w.Code)
	}
	if csp := w.Header().Get("Content-Security-Policy"); !strings.Contains(csp, "default-src 'self'") {
		t.Errorf("CSP %q", csp)
	}
	again := console(t, &fake{}, s.o.State)
	if again.Token() != s.Token() {
		t.Error("the next console has another token")
	}
	if info, err := os.Stat(filepath.Join(s.o.State, "ui", "token")); err != nil || info.Mode().Perm() != 0o600 {
		t.Errorf("the token's file: %v, %v", info.Mode(), err)
	}
}

func TestArgs(t *testing.T) {
	for want, in := range map[string]Request{
		"up qwen --id a --gpus 0,1 --listen 0.0.0.0:8000 --accept-license --no-verify --plain-http --docker /d.sock": {
			Kind: "up", Source: " qwen ", ID: "a", GPUs: "0,1", Listen: "0.0.0.0:8000", AcceptLicense: true, NoVerify: true,
			PlainHTTP: true},
		"build hf://a/b --output /s/b --push dir:/x --docker /d.sock -- --max-model-len 8192 --x 'a b'": {
			Kind: "build", Source: "hf://a/b", Output: "/s/b", To: "dir:/x", VLLM: `--max-model-len 8192 --x "a b"`},
		"push /s/b oci://r/b:1":       {Kind: "push", Source: "/s/b", To: "oci://r/b:1"},
		"mirror m /x --all-platforms": {Kind: "mirror", Source: "m", To: "/x", AllPlatforms: true},
		"verify /s/b --deep":          {Kind: "verify", Source: "/s/b", PlainHTTP: true},
		"compress /s/b /s/c":          {Kind: "compress", Source: "/s/b", To: "/s/c"},
		"gc":                          {Kind: "gc"},
	} {
		args, err := in.Args("", "/d.sock")
		if got := Shell(args); err != nil || got != want {
			t.Errorf("%+v:\n got %s, %v\nwant %s", in, got, err, want)
		}
	}
	for want, in := range map[string]Request{
		"is missing":          {Kind: "up"},
		"is not one":          {Kind: "up", Source: "--cuda-checkpoint=/tmp/x"},
		"--gpus":              {Kind: "up", Source: "a", GPUs: "--criu=/tmp/x"},
		"the destination":     {Kind: "push", Source: "a"},
		"ends inside a quote": {Kind: "build", Source: "a", VLLM: "'a"},
		"does not run":        {Kind: "agent", Source: "a"},
	} {
		if _, err := in.Args("", ""); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%+v: %v, want %q", in, err, want)
		}
	}
}

func TestNameOf(t *testing.T) {
	for in, want := range map[string]string{
		"hf://Qwen/Qwen3-0.6B": "qwen3-0.6b", "hf://a/B@main": "b", "/snaps/My Model/": "my-model",
		"oci://r.io:5000/ns/qwen:1x": "qwen", "qwen@sha256:abc": "qwen", "": "",
	} {
		if got := nameOf(in); got != want && in != "" {
			t.Errorf("nameOf(%q) = %q, want %q", in, got, want)
		}
	}
}

// An instance goes through its stages, outlives the console that started it
// and is stopped by the next one.
func TestUpSurvivesTheConsole(t *testing.T) {
	state := t.TempDir()
	wait := filepath.Join(state, "go")
	t.Setenv("FAKE_WAIT", wait)
	s := console(t, &fake{instances: []Instance{{ID: "qwen", Listen: "127.0.0.1:8123"}}}, state)
	var j View
	if code := call(t, s, "POST", "/api/jobs", `{"kind":"up","source":"qwen","id":"x"}`, &j); code != 200 {
		t.Fatalf("HTTP %d", code)
	}
	if !strings.HasPrefix(j.Command, "warmctl up qwen --id x --listen 127.0.0.1:80") {
		t.Errorf("command %q", j.Command)
	}
	get := func(s *Server) View { return s.jobs.views()[0] }
	eventually(t, "the canary stage", func() bool { return get(s).Stages[get(s).Stage] == "Canary" })
	if list, _ := s.instances(context.Background()); len(list) != 1 {
		t.Errorf("an instance that does not serve yet is listed: %+v", list)
	}
	if err := os.WriteFile(wait, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	eventually(t, "serving", func() bool { return get(s).Serving != "" })

	// The job is still this process's child, so a zombie once it ends.
	next := console(t, &fake{}, state)
	eventually(t, "the next console to read the log", func() bool { return get(next).Serving != "" })
	if v := get(next); v.State != running || v.Seconds != 12.5 || v.Serving != "http://127.0.0.1:8123" {
		t.Fatalf("taken over: %+v", v)
	}
	list, _ := next.instances(context.Background())
	if len(list) != 1 || list[0].ID != "x" || list[0].Listen != "127.0.0.1:8123" || list[0].Job != j.ID {
		t.Fatalf("instances %+v", list)
	}
	if code := call(t, next, "POST", "/api/instances/x/stop", `{}`, nil); code != 200 {
		t.Fatalf("stop: HTTP %d", code)
	}
	eventually(t, "the end", func() bool { return get(next).State == canceled })
	if code := call(t, next, "POST", "/api/jobs/"+j.ID+"/dismiss", `{}`, nil); code != 200 || len(next.jobs.views()) != 0 {
		t.Errorf("dismiss: HTTP %d, %+v", code, next.jobs.views())
	}
}

func TestJobsEnd(t *testing.T) {
	s := console(t, &fake{}, t.TempDir())
	var token map[string]string
	call(t, s, "POST", "/api/hf/token", `{"token":"hf_secret"}`, &token)
	if token["hf_token"] != "console" {
		t.Errorf("token %v", token)
	}
	run := func(body string) View {
		var j View
		if code := call(t, s, "POST", "/api/jobs", body, &j); code != 200 {
			t.Fatalf("%s: HTTP %d", body, code)
		}
		job, _ := s.jobs.get(j.ID)
		<-job.over
		return job.view()
	}
	if v := run(`{"kind":"pull","source":"qwen"}`); v.State != done || v.Result != "/var/lib/warmctl/pulled/abc" {
		t.Errorf("pull: %+v", v)
	} else {
		raw, _ := os.ReadFile(filepath.Join(s.o.State, "ui", "jobs", v.ID+".log"))
		if !strings.Contains(string(raw), `token "hf_secret"`) {
			t.Errorf("the job had no token: %s", raw)
		}
		meta, _ := os.ReadFile(filepath.Join(s.o.State, "ui", "jobs", v.ID+".json"))
		if strings.Contains(string(meta), "hf_secret") || strings.Contains(v.Command, "hf_secret") {
			t.Error("the token is written down")
		}
	}
	if v := run(`{"kind":"pull","source":"bad"}`); v.State != failed || v.Error != "cannot pull bad:\n  no such tag" {
		t.Errorf("bad pull: %+v", v)
	}
	if v := run(`{"kind":"gc"}`); v.State != done {
		t.Errorf("gc: %+v", v)
	}
	for _, body := range []string{`{"kind":"down","id":"a"}`, `{"kind":"agent"}`, `{"kind":"gc","shell":"x"}`} {
		if code := call(t, s, "POST", "/api/jobs", body, nil); code != 400 {
			t.Errorf("%s: HTTP %d", body, code)
		}
	}
	r := httptest.NewRequest("GET", "/api/jobs/"+s.jobs.views()[1].ID+"/events", nil)
	r.Header.Set("Authorization", "Bearer "+s.Token())
	w := httptest.NewRecorder()
	s.ServeHTTP(w, r)
	if !strings.Contains(w.Body.String(), `event: log`) || !strings.Contains(w.Body.String(), "event: end") {
		t.Errorf("events: %s", w.Body)
	}
}

func TestOutcomeWithoutExitCode(t *testing.T) {
	for log, want := range map[string]string{
		`{"seconds":1,"event":"up completed"}` + "\n":                       done,
		`{"seconds":1,"event":"up failed: x"}` + "\nerror: x\n":             failed,
		`{"seconds":1,"event":"weights reloaded and fingerprints match"}\n`: failed,
	} {
		js := newJobs(t.TempDir(), "")
		j := js.open(record{ID: "a", Kind: "up", State: running})
		if err := os.WriteFile(j.log, []byte(log), 0o600); err != nil {
			t.Fatal(err)
		}
		js.follow(j, func() (bool, error) { return true, errNotOurs })
		if j.State != want {
			t.Errorf("%q: %s (%s), want %s", log, j.State, j.Error, want)
		}
	}
}

func TestDelete(t *testing.T) {
	b := &fake{instances: []Instance{{ID: "a", Snapshot: "/s/a"}}}
	s := console(t, b, t.TempDir())
	if code := call(t, s, "POST", "/api/snapshots/delete", `{"dir":"/s/a"}`, nil); code != 409 || b.removed != "" {
		t.Errorf("a snapshot in use: HTTP %d, removed %q", code, b.removed)
	}
	if code := call(t, s, "POST", "/api/snapshots/delete", `{"dir":"/s/b"}`, nil); code != 200 || b.removed != "/s/b" {
		t.Errorf("HTTP %d, removed %q", code, b.removed)
	}
	b.err, b.removed = errors.New("no Docker"), ""
	if code := call(t, s, "POST", "/api/snapshots/delete", `{"dir":"/s/b"}`, nil); code != 409 || b.removed != "" {
		t.Errorf("without Docker's answer: HTTP %d, removed %q", code, b.removed)
	}
}

func TestChatAndMetrics(t *testing.T) {
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			fmt.Fprint(w, `{"data":[{"id":"qwen"}]}`)
		case "/metrics":
			fmt.Fprint(w, metricsText)
		case "/v1/chat/completions":
			raw, _ := io.ReadAll(r.Body)
			if strings.Contains(string(raw), "base") {
				http.Error(w, `{"error":"no chat template"}`, http.StatusBadRequest)
				return
			}
			for _, d := range []string{
				`{"choices":[{"delta":{"role":"assistant","content":""}}]}`,
				`{"choices":[{"delta":{"reasoning_content":"hm"}}]}`,
				`{"choices":[{"delta":{"content":"Hel"}}]}`, `{"choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}]}`,
				`{"choices":[],"usage":{"prompt_tokens":9,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":8}}}`,
				`[DONE]`,
			} {
				fmt.Fprintf(w, "data: %s\n\n", d)
				w.(http.Flusher).Flush()
				time.Sleep(5 * time.Millisecond)
			}
		case "/v1/completions":
			fmt.Fprint(w, "data: {\"choices\":[{\"text\":\"more\"}]}\n\n")
		}
	}))
	defer engine.Close()
	// Listening on every address, as with --listen 0.0.0.0.
	port := engine.URL[strings.LastIndex(engine.URL, ":"):]
	s := console(t, &fake{instances: []Instance{{ID: "a", Listen: "0.0.0.0" + port}}}, t.TempDir())
	ask := func(text string) string {
		r := httptest.NewRequest("POST", "/api/instances/a/chat",
			strings.NewReader(`{"messages":[{"role":"user","content":"`+text+`"}],"max_tokens":5}`))
		r.Header.Set("Authorization", "Bearer "+s.Token())
		r.Header.Set("X-Warmctl", "1")
		w := httptest.NewRecorder()
		s.ServeHTTP(w, r)
		return w.Body.String()
	}
	got := ask("hi")
	for _, want := range []string{"event: thought\ndata: \"hm\"", `"Hel"`, `"lo"`, "event: done", `"cached_tokens":8`, `"finish":"stop"`} {
		if !strings.Contains(got, want) {
			t.Errorf("no %q in %s", want, got)
		}
	}
	var res chatResult
	_, tail, _ := strings.Cut(got, "event: done\ndata: ")
	if err := json.Unmarshal([]byte(strings.TrimSpace(tail)), &res); err != nil || res.TTFT < 4 || res.TTFT >= res.Total ||
		res.PerSecond < 20 || res.PerSecond > 400 {
		t.Errorf("timing %+v, %v", res, err)
	}
	if got := ask("base"); !strings.Contains(got, `"more"`) {
		t.Errorf("a base model: %s", got)
	}
	var m Metrics
	if code := call(t, s, "GET", "/api/instances/a/metrics", "", &m); code != 200 {
		t.Fatalf("metrics: HTTP %d", code)
	}
	if m.Running != 3 || m.KVCache != .5 || m.Generated != 30 || m.Model != "qwen" {
		t.Errorf("metrics %+v", m)
	}
	if m.TTFT.Count != 10 || m.TTFT.P50 != .1 || m.TTFT.P95 < .1 || m.TTFT.P95 > .5 {
		t.Errorf("ttft %+v", m.TTFT)
	}
	if code := call(t, s, "GET", "/api/instances/nobody/metrics", "", nil); code != 404 {
		t.Errorf("another instance: HTTP %d", code)
	}
}

const metricsText = `# HELP vllm:num_requests_running x
vllm:num_requests_running{engine="0"} 1.0
vllm:num_requests_running{engine="1"} 2.0
vllm:kv_cache_usage_perc{engine="0"} 0.25
vllm:kv_cache_usage_perc{engine="1"} 0.5
vllm:generation_tokens_total{engine="0"} 30.0
vllm:time_to_first_token_seconds_bucket{engine="0",le="0.1"} 5.0
vllm:time_to_first_token_seconds_bucket{engine="0",le="0.5"} 10.0
vllm:time_to_first_token_seconds_bucket{engine="0",le="+Inf"} 10.0
`

func TestFit(t *testing.T) {
	gpus := func(n int, mib int64, busy ...int) []GPU {
		out := make([]GPU, n)
		for i := range out {
			out[i] = GPU{Index: i, Name: "H100", MemoryMiB: mib, Busy: slices.Contains(busy, i)}
		}
		return out
	}
	const g = 1 << 30
	for name, c := range map[string]struct {
		weights, heads int64
		gpus           []GPU
		want           string
	}{
		"one":                 {16 * g, 32, gpus(2, 81559), "true 1 0"},
		"one, the free one":   {16 * g, 32, gpus(2, 81559, 0), "true 1 1"},
		"two":                 {100 * g, 32, gpus(2, 81559), "true 2 0,1"},
		"four":                {250 * g, 32, gpus(8, 81559, 1), "true 4 0,2,3,4"},
		"too big":             {500 * g, 32, gpus(2, 81559), "false 2 0,1"},
		"heads do not divide": {100 * g, 25, gpus(2, 81559), "false 1 0"},
		"none":                {g, 32, nil, "false 0 "},
	} {
		p := Fit(c.weights, c.heads, c.gpus)
		if got := fmt.Sprint(p.Fits, " ", p.Parallel, " ", p.GPUs); got != c.want || !p.Fits && p.Reason == "" {
			t.Errorf("%s: %s (%s), want %s", name, got, p.Reason, c.want)
		}
	}
}

func TestInspectDir(t *testing.T) {
	s := console(t, &fake{gpus: []GPU{{Name: "H100", MemoryMiB: 81559}}}, t.TempDir())
	dir := t.TempDir()
	config := `{"architectures":["X"],"text_config":{"num_attention_heads":8,"max_position_embeddings":4096}}`
	for name, text := range map[string]string{"config.json": config, "a.safetensors": "12345"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(text), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	var m Inspection
	if code := call(t, s, "GET", "/api/model?source="+dir, "", &m); code != 200 || m.Weights != 5 ||
		m.Summary.Context != 4096 || m.Summary.Heads != 8 || !m.Plan.Fits || m.Local != dir {
		t.Errorf("HTTP %d, %+v", code, m)
	}
	if code := call(t, s, "GET", "/api/model?source=models/a", "", nil); code != 400 {
		t.Errorf("a relative path: HTTP %d", code)
	}
}

func TestFixAll(t *testing.T) {
	got := FixAll([]Check{{Name: "a", Fix: "x"}, {Name: "b"}, {Name: "c", Fix: "y"}})
	if got != "x && \\\ny" {
		t.Errorf("%q", got)
	}
}
