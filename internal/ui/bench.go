package ui

import (
	"context"
	"errors"
	"math/rand/v2"
	"net/http"
	"slices"
	"sync"
	"sync/atomic"
	"time"
)

// benchUsers are the steps of a benchmark: how many clients ask at once.
var benchUsers = []int{1, 4, 16, 64}

const (
	benchRounds  = 2 // requests of each client, one after the other
	benchRefresh = 250 * time.Millisecond
)

// benchLoad is what each request of a benchmark asks for, in tokens.
type benchLoad struct {
	Prompt int `json:"prompt"`
	Answer int `json:"answer"`
}

// benchStep is a step's result; while it runs, only Rate and Part are there.
type benchStep struct {
	Users int     `json:"users"`
	Done  bool    `json:"done"`
	Part  float64 `json:"part"` // of the step, 0 to 1
	Rate  float64 `json:"rate"` // generated tokens per second, of all clients
	Each  float64 `json:"each"` // the same of one client, once its answer began
	// Seconds: to the first token, and from one token to the next.
	TTFT    float64 `json:"ttft_p50"`
	TTFT95  float64 `json:"ttft_p95"`
	Next    float64 `json:"next_p50"`
	Seconds float64 `json:"seconds"`
}

// bench measures an instance under a growing number of clients and streams
// each step. The prompts are random tokens, so that the prefix cache has none
// of them, and every answer is as long as asked for.
func (i Instance) bench(w http.ResponseWriter, r *http.Request) error {
	var load benchLoad
	if err := readJSON(r, &load); err != nil {
		return err
	}
	if load.Prompt < 1 || load.Prompt > 32768 || load.Answer < 2 || load.Answer > 4096 {
		return refuse(http.StatusBadRequest, "prompt is 1 to 32768 tokens and answer 2 to 4096")
	}
	model, err := i.served(r.Context())
	if err != nil {
		return err
	}
	if model.MaxLen > 0 && load.Prompt+load.Answer > model.MaxLen {
		return refuse(http.StatusBadRequest, "the model takes %d tokens: choose a shorter prompt or answer", model.MaxLen)
	}
	send := events(w)
	for _, users := range benchUsers {
		step, err := i.benchStep(r.Context(), model.ID, load, users, send)
		if err != nil {
			send("error", err.Error())
			return nil
		}
		send("step", step)
	}
	send("end", true)
	return nil
}

// benchStep has users clients ask at once and measures until the last answer
// ends, as `vllm bench serve --max-concurrency` does.
func (i Instance) benchStep(ctx context.Context, model string, load benchLoad, users int,
	send func(string, any)) (benchStep, error) {
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	rounds := benchRounds
	if users == 1 {
		rounds++ // the first one wakes the engine up
	}
	var (
		wg      sync.WaitGroup
		mu      sync.Mutex
		results []chatResult
		tokens  atomic.Int64
	)
	start := time.Now()
	for range users {
		wg.Go(func() {
			for range rounds {
				res, err := i.complete(ctx, model, load, &tokens)
				if err != nil {
					cancel(err)
					return
				}
				mu.Lock()
				results = append(results, res)
				mu.Unlock()
			}
		})
	}
	over := make(chan struct{})
	go func() { wg.Wait(); close(over) }()
	for running := true; running; {
		select {
		case <-over:
			running = false
		case <-time.After(benchRefresh):
			n := float64(tokens.Load())
			send("step", benchStep{Users: users, Rate: n / time.Since(start).Seconds(),
				Part: min(1, n/float64(users*rounds*load.Answer))})
		}
	}
	if err := context.Cause(ctx); err != nil {
		return benchStep{}, err
	}
	return summary(users, results, time.Since(start)), nil
}

func summary(users int, results []chatResult, took time.Duration) benchStep {
	out := benchStep{Users: users, Done: true, Part: 1, Seconds: took.Seconds()}
	var first, each []float64
	for _, r := range results {
		out.Rate += float64(r.Tokens) / took.Seconds()
		first = append(first, r.TTFT/1000)
		if r.PerSecond > 0 {
			each = append(each, r.PerSecond)
		}
	}
	out.TTFT, out.TTFT95, out.Each = rank(first, .5), rank(first, .95), rank(each, .5)
	if out.Each > 0 {
		out.Next = 1 / out.Each
	}
	return out
}

// rank is the value that q of the values are not above.
func rank(values []float64, q float64) float64 {
	if len(values) == 0 {
		return 0
	}
	slices.Sort(values)
	return values[int(q*float64(len(values)-1)+.5)]
}

// complete asks for one answer and adds to tokens as it arrives.
func (i Instance) complete(ctx context.Context, model string, load benchLoad, tokens *atomic.Int64) (
	res chatResult, err error) {
	prompt := make([]int, load.Prompt)
	for k := range prompt {
		prompt[k] = 1000 + rand.IntN(19000) // ordinary tokens of any vocabulary
	}
	start := time.Now()
	stream, err := i.ask(ctx, http.MethodPost, "/v1/completions", map[string]any{"model": model, "prompt": prompt,
		"max_tokens": load.Answer, "ignore_eos": true, "temperature": 0, "stream": true,
		"stream_options": map[string]bool{"include_usage": true, "continuous_usage_stats": true}})
	if err != nil {
		return res, err
	}
	defer stream.Close()
	err = errors.New("the engine sent no answer")
	counted := 0
	relay(stream, start, func(event string, v any) {
		switch event {
		case "error":
			err = errors.New(v.(string))
		case "done":
			res, err = v.(chatResult), nil
		}
	}, func(n int) { // not a token per chunk: a speculative decoder sends several in one
		tokens.Add(int64(n - counted))
		counted = n
	})
	if err == nil && res.Tokens == 0 {
		err = errors.New("the engine generated no tokens")
	}
	return res, err
}
