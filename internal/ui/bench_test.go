package ui

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// A speculative decoder sends several tokens in a chunk: the benchmark counts
// them while the answer still runs, by the usage the engine reports.
func TestBenchmarkCountsTokensNotChunks(t *testing.T) {
	more := make(chan struct{})
	e := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if raw, _ := io.ReadAll(r.Body); !strings.Contains(string(raw), `"continuous_usage_stats":true`) {
			t.Errorf("asked %s", raw)
		}
		for _, n := range []int{3, 7} {
			fmt.Fprintf(w, `data: {"choices":[{"text":"x"}],"usage":{"prompt_tokens":8,"completion_tokens":%d}}`+"\n\n", n)
		}
		w.(http.Flusher).Flush()
		<-more
		fmt.Fprint(w, `data: {"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":9}}`+"\n\n")
	}))
	defer e.Close()

	var tokens atomic.Int64
	done := make(chan chatResult)
	go func() {
		i := Instance{Listen: strings.TrimPrefix(e.URL, "https://"), TLS: true}
		res, err := i.complete(context.Background(), "glm", benchLoad{Prompt: 8, Answer: 9}, &tokens)
		if err != nil {
			t.Error(err)
		}
		done <- res
	}()
	for end := time.Now().Add(5 * time.Second); tokens.Load() != 7 && time.Now().Before(end); {
		time.Sleep(time.Millisecond)
	}
	if n := tokens.Load(); n != 7 {
		t.Errorf("counted %d tokens of 7 while the answer runs", n)
	}
	close(more)
	if res := <-done; res.Tokens != 9 || tokens.Load() != 9 {
		t.Errorf("counted %d tokens, the answer has %d, want 9", tokens.Load(), res.Tokens)
	}
}
