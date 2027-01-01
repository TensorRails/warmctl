package gateway

import (
	"context"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestGateway(t *testing.T) {
	dir, _ := os.MkdirTemp("/tmp", "gw")
	defer os.RemoveAll(dir)
	sock := filepath.Join(dir, "inference.sock")
	l, err := net.Listen("unix", sock)
	if err != nil {
		t.Fatal(err)
	}
	upstream := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(20 * time.Millisecond)
		w.Write([]byte(`{"choices":[{"text":"hi"}],"path":"` + r.URL.Path + `"}`))
	}), ReadHeaderTimeout: time.Second}
	go upstream.Serve(l)
	defer upstream.Close()
	var tokens atomic.Int32
	var took atomic.Int64
	g := New(sock, func(d time.Duration) { tokens.Add(1); took.Store(int64(d)) })
	front := httptest.NewServer(g)
	defer front.Close()
	get := func(method, path string) (int, string) {
		req, _ := http.NewRequest(method, front.URL+path, strings.NewReader("{}"))
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		body, _ := io.ReadAll(resp.Body)
		return resp.StatusCode, string(body)
	}
	if code, _ := get("POST", "/v1/completions"); code != 503 {
		t.Fatalf("not-ready gateway answered %d", code)
	}
	if code, _ := get("GET", "/health"); code != 503 {
		t.Fatalf("not-ready health %d", code)
	}
	g.SetReady(true)
	ready := time.Now()
	time.Sleep(50 * time.Millisecond) // an idle gateway is not a slow token
	for _, path := range []string{"/v1/completions", "/v1/chat/completions"} {
		if code, body := get("POST", path); code != 200 || !strings.Contains(body, path) {
			t.Fatalf("%s: %d %s", path, code, body)
		}
	}
	if tokens.Load() != 1 {
		t.Fatalf("first token marked %d times", tokens.Load())
	}
	if d := time.Duration(took.Load()); d < 20*time.Millisecond || d > time.Since(ready)-50*time.Millisecond {
		t.Fatalf("first token took %s from its request", d)
	}
	for _, refused := range []string{"/sleep", "/collective_rpc", "/wake_up"} {
		if code, _ := get("POST", refused); code != 404 {
			t.Fatalf("%s: %d", refused, code)
		}
	}
	if code, _ := get("GET", "/health"); code != 200 {
		t.Fatal(code)
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	if err := g.Drain(ctx); err != nil {
		t.Fatal(err)
	}
	if code, _ := get("POST", "/v1/completions"); code != 503 {
		t.Fatal("drained gateway admitted")
	}
}
