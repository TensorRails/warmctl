package ui

import (
	"bufio"
	"context"
	"io"
	"math"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"
)

// Metrics is what the console shows of an engine's /metrics. The counters
// and the latencies are since the engine was made, the snapshot's own
// warmup included.
type Metrics struct {
	Running    float64 `json:"running"`
	Waiting    float64 `json:"waiting"`
	KVCache    float64 `json:"kv_cache"` // 0 to 1
	Prompt     float64 `json:"prompt_tokens"`
	Generated  float64 `json:"generation_tokens"`
	Requests   float64 `json:"requests"`
	PrefixHits float64 `json:"prefix_hits"` // tokens
	PrefixAsks float64 `json:"prefix_queries"`
	TTFT       Latency `json:"ttft"`
	Token      Latency `json:"inter_token"`
	EndToEnd   Latency `json:"e2e"`
	// Model is the name requests use.
	Model string `json:"model"`
}

// Latency is read off a histogram, in seconds.
type Latency struct {
	Count float64 `json:"count"`
	P50   float64 `json:"p50"`
	P95   float64 `json:"p95"`
}

// samples are the values of a Prometheus text, summed over the labels but
// for a histogram's le: a data-parallel engine reports each of its cores.
type samples struct {
	sum     map[string]float64
	top     map[string]float64
	buckets map[string]map[float64]float64
}

func readSamples(r io.Reader) samples {
	s := samples{sum: map[string]float64{}, top: map[string]float64{}, buckets: map[string]map[float64]float64{}}
	sc := bufio.NewScanner(r)
	sc.Buffer(nil, 1<<20)
	for sc.Scan() {
		line := sc.Text()
		i := strings.LastIndexByte(line, ' ')
		if i < 0 || line[0] == '#' {
			continue
		}
		v, err := strconv.ParseFloat(line[i+1:], 64)
		if err != nil || math.IsNaN(v) {
			continue
		}
		name, labels, _ := strings.Cut(line[:i], "{")
		if hist, ok := strings.CutSuffix(name, "_bucket"); ok {
			_, rest, _ := strings.Cut(labels, `le="`)
			le, _, _ := strings.Cut(rest, `"`)
			bound, err := strconv.ParseFloat(le, 64)
			if err != nil {
				continue
			}
			if s.buckets[hist] == nil {
				s.buckets[hist] = map[float64]float64{}
			}
			s.buckets[hist][bound] += v
			continue
		}
		s.sum[name] += v
		s.top[name] = max(s.top[name], v)
	}
	return s
}

// first is the value of the first of names there is: vLLM renamed some.
func first(values map[string]float64, names ...string) float64 {
	for _, n := range names {
		if v, ok := values[n]; ok {
			return v
		}
	}
	return 0
}

func (s samples) latency(names ...string) Latency {
	for _, n := range names {
		b := s.buckets[n]
		if len(b) == 0 {
			continue
		}
		count := b[math.Inf(1)]
		return Latency{Count: count, P50: quantile(b, .5), P95: quantile(b, .95)}
	}
	return Latency{}
}

// quantile interpolates within the bucket, as Prometheus does.
func quantile(buckets map[float64]float64, q float64) float64 {
	bounds := make([]float64, 0, len(buckets))
	for le := range buckets {
		bounds = append(bounds, le)
	}
	slices.Sort(bounds)
	rank := q * buckets[bounds[len(bounds)-1]]
	if rank == 0 {
		return 0
	}
	low, below := 0.0, 0.0
	for _, le := range bounds {
		n := buckets[le]
		if n >= rank {
			if math.IsInf(le, 1) {
				return low
			}
			return low + (le-low)*(rank-below)/(n-below)
		}
		low, below = le, n
	}
	return low
}

func (s samples) metrics() Metrics {
	return Metrics{
		Running:    s.sum["vllm:num_requests_running"],
		Waiting:    s.sum["vllm:num_requests_waiting"],
		KVCache:    first(s.top, "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
		Prompt:     s.sum["vllm:prompt_tokens_total"],
		Generated:  s.sum["vllm:generation_tokens_total"],
		Requests:   s.sum["vllm:request_success_total"],
		PrefixHits: first(s.sum, "vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total"),
		PrefixAsks: first(s.sum, "vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total"),
		TTFT:       s.latency("vllm:time_to_first_token_seconds"),
		Token:      s.latency("vllm:inter_token_latency_seconds", "vllm:time_per_output_token_seconds"),
		EndToEnd:   s.latency("vllm:e2e_request_latency_seconds"),
	}
}

// samples reads the instance's metrics.
func (i Instance) samples(ctx context.Context) (samples, error) {
	body, err := i.ask(ctx, http.MethodGet, "/metrics", nil)
	if err != nil {
		return samples{}, err
	}
	defer body.Close()
	return readSamples(body), nil
}

func (s *Server) metrics(w http.ResponseWriter, r *http.Request) error {
	i, err := s.instance(r)
	if err != nil {
		return err
	}
	ctx, cancel := context.WithTimeout(r.Context(), 10*time.Second)
	defer cancel()
	got, err := i.samples(ctx)
	if err != nil {
		return err
	}
	m := got.metrics()
	// Snippets need the name too; the page asks for both at once.
	if m.Model = i.Model; i.Job == "" || m.Model == "" {
		served, _ := i.served(ctx)
		m.Model = served.ID
	}
	return writeJSON(w, m)
}
