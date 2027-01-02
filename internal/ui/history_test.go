package ui

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func at(c Chart, name string, i int) any {
	if s := c.Series[name]; s != nil && s[i] != nil {
		return *s[i]
	}
	return nil
}

func TestChart(t *testing.T) {
	now := time.Unix(1_800_000_000, 0)
	var h history
	h.add("a", sample{now.Add(-7 * time.Hour), map[string]float64{"kv": 1}})
	// One step of the 6 h range is 2 min: these two samples share the last one.
	h.add("a", sample{now.Add(-4 * time.Minute), map[string]float64{"kv": 5}})
	h.add("a", sample{now.Add(time.Second), map[string]float64{"kv": 10, "e2e_p95": 3}})
	h.add("a", sample{now.Add(2 * time.Second), map[string]float64{"kv": 20, "e2e_p95": 1}})
	c := h.chart("a", 6*time.Hour, now.Add(3*time.Second))
	last := len(c.Times) - 1
	if c.Step != 120 || last != chartPoints-1 || c.Times[last] != now.Unix() {
		t.Fatalf("step %v, %d points, the last at %d", c.Step, last+1, c.Times[last])
	}
	for _, want := range []struct {
		series string
		i      int
		v      any
	}{
		{"kv", last, 15.}, {"e2e_p95", last, 3.}, {"kv", last - 1, nil}, {"kv", last - 2, 5.}, {"e2e_p95", last - 2, nil}, {"kv", 0, nil},
	} {
		if got := at(c, want.series, want.i); got != want.v {
			t.Errorf("%s[%d] = %v, want %v", want.series, want.i, got, want.v)
		}
	}
	if len(h.kept["a"]) != 3 {
		t.Errorf("%d samples kept, want those of 6 h", len(h.kept["a"]))
	}
	if h.forget(now.Add(7 * time.Hour)); len(h.kept) != 0 {
		t.Error("an instance that stopped long ago is kept")
	}
}

// engineText is an engine after so many answers, all of the same speed.
func engineText(answers int, le string) string {
	return fmt.Sprintf(`vllm:generation_tokens_total 100%[1]d.0
vllm:prompt_tokens_total %[1]d0.0
vllm:time_to_first_token_seconds_bucket{le="0.1"} 50.0
vllm:time_to_first_token_seconds_bucket{le=%[2]q} %[3]d.0
vllm:time_to_first_token_seconds_bucket{le="+Inf"} %[3]d.0
`, answers, le, 50+answers)
}

func TestEngineRates(t *testing.T) {
	now := time.Unix(1_800_000_000, 0)
	read := func(after time.Duration, text string) counters {
		return counters{now.Add(after), readSamples(strings.NewReader(text))}
	}
	var h history
	h.addEngine("a", read(0, engineText(0, "0.5")))
	h.addEngine("a", read(5*time.Second, engineText(5, "0.5")))
	h.addEngine("a", read(10*time.Second, engineText(5, "0.5")))
	h.addEngine("a", read(15*time.Second, "vllm:generation_tokens_total 1.0\n"))
	first, second, idle, restarted := h.kept["a"][0].values, h.kept["a"][1].values, h.kept["a"][2].values, h.kept["a"][3].values
	if _, ok := first["generated"]; ok {
		t.Errorf("a rate of one reading: %v", first)
	}
	// 1000 → 1005 tokens, 0 → 50 of prompts, in 5 s.
	if second["generated"] != 1 || second["prompt"] != 10 {
		t.Errorf("rates %v", second)
	}
	// Only the five new requests count, not the fifty fast ones before.
	if second["ttft_p50"] <= .1 || second["ttft_p50"] > .5 {
		t.Errorf("latency %v", second)
	}
	if _, ok := idle["ttft_p50"]; ok || idle["generated"] != 0 {
		t.Errorf("without requests: %v", idle)
	}
	if _, ok := restarted["generated"]; ok {
		t.Errorf("counters that went back: %v", restarted)
	}
}

// newest is the last point that has a value: the chart may be asked for when the
// next point has begun, which has none yet.
func newest(c Chart, name string) int {
	last := len(c.Times) - 1
	if at(c, name, last) == nil {
		last--
	}
	return last
}

func TestHistoryOfTheHost(t *testing.T) {
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { fmt.Fprint(w, metricsText) }))
	defer engine.Close()
	u, _ := url.Parse(engine.URL)
	s := console(t, &fake{
		gpus:      []GPU{{MemoryMiB: 100, UsedMiB: 60, Util: 50, Watts: 200}, {MemoryMiB: 100, Util: 100, Watts: 100}},
		instances: []Instance{{ID: "a", Listen: u.Host}},
	}, t.TempDir())
	s.sample(context.Background())
	var host, a Chart
	if code := call(t, s, "GET", "/api/history", "", &host); code != 200 {
		t.Fatalf("HTTP %d", code)
	}
	last := newest(host, "used")
	if at(host, "used", last) != float64(60<<20) || at(host, "free", last) != float64(140<<20) || at(host, "util", last) != 75. || at(host, "power", last) != 300. {
		t.Errorf("host: %v %v", at(host, "used", last), at(host, "util", last))
	}
	if code := call(t, s, "GET", "/api/instances/a/history?range=1h", "", &a); code != 200 || at(a, "running", newest(a, "running")) != 3. {
		t.Errorf("an instance: HTTP %d, %v", code, a.Series)
	}
	if code := call(t, s, "GET", "/api/history?range=9y", "", nil); code != 400 {
		t.Errorf("another range: HTTP %d", code)
	}
}

func TestStageTimes(t *testing.T) {
	j := &job{record: record{Kind: "up", State: running}}
	for _, l := range []string{
		`{"seconds":0.8,"event":"receiver warmctl-x started"}`,
		`{"seconds":6.5,"event":"weights reloaded and fingerprints match"}`,
		"serving started 7.0s",
	} {
		j.read(l)
	}
	v := j.view()
	if len(v.Begins) != v.Stage+1 || v.Begins[1] != .8 || v.Seconds != 7 {
		t.Fatalf("stage %d of %v began at %v, %v s", v.Stage, v.Stages, v.Begins, v.Seconds)
	}
	for i := 1; i < len(v.Begins); i++ {
		if v.Begins[i] < v.Begins[i-1] {
			t.Errorf("stages go back in time: %v", v.Begins)
		}
	}
}

func TestLongFailureIsCut(t *testing.T) {
	j := &job{log: filepath.Join(t.TempDir(), "log")}
	if err := os.WriteFile(j.log, []byte("error: cannot push\n"+strings.Repeat("blob refused\n", 2000)), 0o600); err != nil {
		t.Fatal(err)
	}
	got := strings.Split(j.failure(), "\n")
	if len(got) != errorLines+1 || got[0] != "cannot push" || !strings.Contains(got[errorLines], "more lines") {
		t.Errorf("%q", got)
	}
}

func TestEngineLogWithoutTheConsole(t *testing.T) {
	name := filepath.Join(t.TempDir(), "log")
	if err := os.WriteFile(name, []byte("one\nINFO \"GET /metrics HTTP/1.1\" 200\ntwo\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	s := console(t, &fake{instances: []Instance{{ID: "a", Log: name}}}, t.TempDir())
	var got map[string]string
	if call(t, s, "GET", "/api/instances/a/log", "", &got); got["text"] != "one\ntwo\n" {
		t.Errorf("%q", got["text"])
	}
}
