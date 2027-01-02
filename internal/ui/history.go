package ui

import (
	"context"
	"math"
	"net/http"
	"sync"
	"time"
)

const (
	sampleEvery = 5 * time.Second
	keepSamples = 6 * time.Hour
	chartPoints = 180 // more than that and a chart's line is mud
)

// sample holds the values of one reading by the name of their series. What
// was not measured is not there: a gap is not a zero.
type sample struct {
	at     time.Time
	values map[string]float64
}

// history is what the charts draw, in memory: it starts with the console.
type history struct {
	mu     sync.Mutex
	kept   map[string][]sample // by instance, hostKey for the GPUs
	before map[string]counters
}

// counters are an engine's own, which a rate is the difference of.
type counters struct {
	at time.Time
	samples
}

const hostKey = ""

func (h *history) add(key string, s sample) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.kept == nil {
		h.kept = map[string][]sample{}
	}
	list := h.kept[key]
	for len(list) > 0 && s.at.Sub(list[0].at) > keepSamples {
		list = list[1:]
	}
	h.kept[key] = append(list, s)
}

// forget drops the instances that stopped long ago.
func (h *history) forget(now time.Time) {
	h.mu.Lock()
	defer h.mu.Unlock()
	for key, list := range h.kept {
		if now.Sub(list[len(list)-1].at) > keepSamples {
			delete(h.kept, key)
			delete(h.before, key)
		}
	}
}

// Watch samples the GPUs and the engines until ctx ends.
func (s *Server) Watch(ctx context.Context) {
	tick := time.NewTicker(sampleEvery)
	defer tick.Stop()
	for {
		s.sample(ctx)
		s.history.forget(time.Now())
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
		}
	}
}

func (s *Server) sample(ctx context.Context) {
	ctx, cancel := context.WithTimeout(ctx, sampleEvery-time.Second)
	defer cancel()
	if gpus, err := s.b.GPUs(ctx); err == nil && len(gpus) > 0 {
		s.history.add(hostKey, sample{time.Now(), gpuValues(gpus)})
	}
	list, _ := s.instances(ctx)
	var wg sync.WaitGroup
	for _, i := range list {
		if i.Starting {
			continue
		}
		wg.Go(func() {
			if got, err := i.samples(ctx); err == nil {
				s.history.addEngine(i.key(), counters{time.Now(), got})
			}
		})
	}
	wg.Wait()
}

// key tells an instance from an earlier one with its name.
func (i Instance) key() string { return i.ID + " " + i.Started.UTC().Format(time.RFC3339Nano) }

func gpuValues(gpus []GPU) map[string]float64 {
	v := map[string]float64{"used": 0, "free": 0, "util": 0, "power": 0}
	for _, g := range gpus {
		v["used"] += float64(g.UsedMiB << 20)
		v["free"] += float64((g.MemoryMiB - g.UsedMiB) << 20)
		v["util"] += float64(g.Util) / float64(len(gpus))
		v["power"] += float64(g.Watts)
	}
	return v
}

func (h *history) addEngine(key string, now counters) {
	h.mu.Lock()
	was, ok := h.before[key]
	if h.before == nil {
		h.before = map[string]counters{}
	}
	h.before[key] = now
	h.mu.Unlock()
	m := now.metrics()
	v := map[string]float64{"running": m.Running, "waiting": m.Waiting, "kv": 100 * m.KVCache}
	if ok {
		between(v, was, now)
	}
	h.add(key, sample{now.at, v})
}

// between adds what happened from one reading to the next: rates, and the
// latencies of the requests of that time alone.
func between(v map[string]float64, was, now counters) {
	a, b, secs := was.metrics(), now.metrics(), now.at.Sub(was.at).Seconds()
	if secs <= 0 || b.Generated < a.Generated || b.Prompt < a.Prompt {
		return // another engine behind the same name
	}
	v["prompt"], v["generated"] = (b.Prompt-a.Prompt)/secs, (b.Generated-a.Generated)/secs
	d := samples{buckets: map[string]map[float64]float64{}}
	for name, buckets := range now.buckets {
		d.buckets[name] = map[float64]float64{}
		for le, n := range buckets {
			d.buckets[name][le] = n - was.buckets[name][le]
		}
	}
	m := d.metrics()
	for name, l := range map[string]Latency{"ttft": m.TTFT, "token": m.Token, "e2e": m.EndToEnd} {
		if l.Count > 0 {
			v[name+"_p50"], v[name+"_p95"] = l.P50, l.P95
		}
	}
}

// Chart is a stretch of history in steps of equal length, nil where nothing
// was measured.
type Chart struct {
	Step   float64               `json:"step"` // seconds
	Times  []int64               `json:"t"`
	Series map[string][]*float64 `json:"series"`
}

// chart averages the samples of each step; of a p95 it takes the highest, so
// that a longer range does not hide a peak.
func (h *history) chart(key string, span time.Duration, now time.Time) Chart {
	step := max(sampleEvery, span/chartPoints)
	n := int(span / step)
	end := now.Truncate(step).Add(step)
	c := Chart{Step: step.Seconds(), Times: make([]int64, n), Series: map[string][]*float64{}}
	for i := range c.Times {
		c.Times[i] = end.Add(time.Duration(i-n) * step).Unix()
	}
	seen := map[string][]float64{}
	h.mu.Lock()
	defer h.mu.Unlock()
	for _, s := range h.kept[key] {
		i := n - 1 - int((end.Sub(s.at)-1)/step)
		if i < 0 || i >= n {
			continue
		}
		for name, x := range s.values {
			if c.Series[name] == nil {
				c.Series[name], seen[name] = make([]*float64, n), make([]float64, n)
			}
			if c.Series[name][i] == nil {
				c.Series[name][i] = new(float64)
			}
			p := c.Series[name][i]
			if seen[name][i]++; len(name) > 4 && name[len(name)-4:] == "_p95" {
				*p = math.Max(*p, x)
			} else {
				*p += (x - *p) / seen[name][i]
			}
		}
	}
	return c
}

// ranges are the stretches a page may ask for.
var ranges = map[string]time.Duration{"": 15 * time.Minute, "15m": 15 * time.Minute, "1h": time.Hour, "6h": keepSamples}

// getHistory answers with the GPUs' history, or with an instance's.
func (s *Server) getHistory(w http.ResponseWriter, r *http.Request) error {
	key := hostKey
	if r.PathValue("id") != "" {
		i, err := s.instance(r)
		if err != nil {
			return err
		}
		key = i.key()
	}
	return s.history.answer(w, r, key)
}

// answer writes the chart of the range r asks for.
func (h *history) answer(w http.ResponseWriter, r *http.Request, key string) error {
	span, ok := ranges[r.URL.Query().Get("range")]
	if !ok {
		return refuse(http.StatusBadRequest, "range is 15m, 1h or 6h")
	}
	return writeJSON(w, h.chart(key, span, time.Now()))
}
