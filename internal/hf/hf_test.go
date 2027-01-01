package hf

import (
	"context"
	"crypto/sha1" //nolint:gosec // git's blob ids are SHA-1
	"crypto/sha256"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestParse(t *testing.T) {
	r, err := Parse("hf://Qwen/Qwen3-8B@v1")
	if err != nil || r.Repo != "Qwen/Qwen3-8B" || r.Revision != "v1" || r.Dir("/m") != "/m/Qwen/Qwen3-8B" {
		t.Errorf("%+v, %v", r, err)
	}
	for _, bad := range []string{"hf://", "hf://a", "hf://../x", "hf://a/../b", "hf://a/b/c"} {
		if r, err := Parse(bad); err == nil {
			t.Errorf("%s: %+v", bad, r)
		}
	}
}

// hub is a Hub with one model, a/b; cut breaks the first answer for the
// weights after that many bytes.
type hub struct {
	weights string
	digest  string
	gated   bool
	cut     int
	ranges  []string
}

const config = `{"num_attention_heads": 4}`

func (h *hub) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if strings.HasPrefix(r.URL.Path, "/api/models/a/b/revision/") {
		blob := sha1.Sum([]byte(fmt.Sprintf("blob %d\x00%s", len(config), config))) //nolint:gosec // as git does
		fmt.Fprintf(w, `{"sha":"c0","gated":%q,"siblings":[{"rfilename":"config.json","size":%d,"blobId":"%x"},
			{"rfilename":"m.safetensors","size":1,"lfs":{"sha256":%q,"size":%d}},{"rfilename":"m.bin","size":9}]}`,
			map[bool]string{true: "manual"}[h.gated], len(config), blob, h.digest, len(h.weights))
		return
	}
	if h.gated && r.Header.Get("Authorization") != "Bearer good" {
		w.WriteHeader(http.StatusUnauthorized)
		return
	}
	switch r.URL.Path {
	case "/a/b/resolve/c0/config.json":
		fmt.Fprint(w, config)
	case "/a/b/resolve/c0/m.safetensors":
		h.ranges = append(h.ranges, r.Header.Get("Range"))
		if h.cut > 0 {
			w.Header().Set("Content-Length", fmt.Sprint(len(h.weights)))
			fmt.Fprint(w, h.weights[:h.cut])
			h.cut = 0
			return
		}
		http.ServeContent(w, r, "", time.Time{}, strings.NewReader(h.weights))
	default:
		w.WriteHeader(http.StatusNotFound)
	}
}

func serve(t *testing.T, h *hub) (*Client, func(dir string) error) {
	t.Helper()
	if h.digest == "" {
		h.digest = fmt.Sprintf("%x", sha256.Sum256([]byte(h.weights)))
	}
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
	c := &Client{Endpoint: srv.URL}
	return c, func(dir string) error {
		m, err := c.Model(context.Background(), Ref{Repo: "a/b", Revision: "main"})
		if err != nil {
			return err
		}
		return c.Download(context.Background(), m, Needed(m.Files), dir, Options{})
	}
}

func TestDownloadGoesOn(t *testing.T) {
	h := &hub{weights: "0123456789", cut: 4}
	_, download := serve(t, h)
	dir := filepath.Join(t.TempDir(), "b")
	if err := download(dir); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(filepath.Join(dir, "m.safetensors")); string(got) != h.weights {
		t.Errorf("weights %q", got)
	}
	if got := strings.Join(h.ranges, ","); got != ",bytes=4-" {
		t.Errorf("ranges %q", got)
	}
	mark, err := ReadMarker(dir)
	if err != nil || !mark.Complete || mark.Commit != "c0" || len(mark.Files) != 2 {
		t.Errorf("marker %+v, %v", mark, err)
	}
	if _, err := os.Stat(filepath.Join(dir, "m.bin")); err == nil {
		t.Error("the same weights in another format were downloaded")
	}
	// What is there is not asked for again.
	if err := download(dir); err != nil || len(h.ranges) != 2 {
		t.Errorf("again: %v, %d requests", err, len(h.ranges))
	}
}

func TestDownloadChecksDigest(t *testing.T) {
	h := &hub{weights: "0123456789", digest: strings.Repeat("a", 64)}
	_, download := serve(t, h)
	dir := filepath.Join(t.TempDir(), "b")
	if err := download(dir); err == nil || !strings.Contains(err.Error(), "hashes to") {
		t.Fatalf("got %v", err)
	}
	if left, _ := filepath.Glob(filepath.Join(dir, "m.safetensors*")); len(left) > 0 {
		t.Errorf("left %v", left)
	}
	if mark, _ := ReadMarker(dir); mark.Complete {
		t.Error("marked complete")
	}
}

func TestGated(t *testing.T) {
	c, _ := serve(t, &hub{weights: "0", gated: true})
	m, err := c.Model(context.Background(), Ref{Repo: "a/b", Revision: "main"})
	if err != nil || !m.Gated {
		t.Fatalf("%+v, %v", m, err)
	}
	var status *StatusError
	if err := c.Access(context.Background(), m); !errors.As(err, &status) || !status.NeedsToken() {
		t.Errorf("without a token: %v", err)
	}
	c.Token = "good"
	if err := c.Access(context.Background(), m); err != nil {
		t.Errorf("with a token: %v", err)
	}
}
