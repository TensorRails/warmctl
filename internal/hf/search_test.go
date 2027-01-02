package hf

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

const rowsText = `[
 {"id":"q/chat","downloads":9,"gated":"manual","pipeline_tag":"text-generation","safetensors":{"parameters":{"BF16":100,"U8":40,"F32":1}}},
 {"id":"q/embed","pipeline_tag":"feature-extraction","safetensors":{"parameters":{"BF16":1}}},
 {"id":"q/lora","gated":false,"pipeline_tag":"text-generation","tags":["peft"],"safetensors":{"parameters":{"BF16":1}}},
 {"id":"q/gguf","gated":false,"pipeline_tag":"text-generation","tags":["gguf"]}]`

func TestSearch(t *testing.T) {
	var asked []string
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		v := r.URL.Query()
		asked = append(asked, v.Get("cursor")+"|"+v.Get("sort")+"|"+v.Get("author"))
		if v.Get("cursor") != "c=2" {
			w.Header().Set("Link", `<https://elsewhere.example/api/models?cursor=c%3D2>; rel="next"`)
		}
		fmt.Fprint(w, rowsText)
	}))
	defer s.Close()
	c := &Client{Endpoint: s.URL}
	p, err := c.Search(context.Background(), Query{Author: "q"})
	// Too few on the first page: the second is asked too, and is the last.
	if err != nil || len(p.Models) != 2 || p.Next != "" || strings.Join(asked, " ") != "|trendingScore|q c=2|trendingScore|q" {
		t.Fatalf("%+v, %v, asked %q", p, err, asked)
	}
	if m := p.Models[0]; m.ID != "q/chat" || !m.Gated || m.Params != 141 || m.Weights != 224 {
		t.Errorf("%+v", m)
	}
	asked = nil
	if p, err = c.Search(context.Background(), Query{Text: "x", All: true, Cursor: "c=2"}); err != nil || len(p.Models) != 4 || asked[0] != "c=2|downloads|" {
		t.Errorf("all: %+v, %v, asked %q", p, err, asked)
	}
	// What Keep drops does not fill a page: the next one is asked.
	asked = nil
	if p, err = c.Search(context.Background(), Query{Keep: func(f Found) bool { return f.Weights > 1e3 }}); err != nil || len(p.Models) != 0 || len(asked) != 2 {
		t.Errorf("none kept: %+v, %v, asked %q", p, err, asked)
	}
}

func TestAvatar(t *testing.T) {
	address := ""
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/users/me/avatar":
			fmt.Fprintf(w, `{"avatarUrl":%q}`, address)
		case "/pic":
			if r.Header.Get("Authorization") != "" {
				t.Error("the picture's server got the token")
			}
			fmt.Fprint(w, "png")
		case "/away":
			http.Redirect(w, r, "http://169.254.169.254/", http.StatusFound)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer s.Close()
	c := &Client{Endpoint: s.URL, Token: "secret"}
	for at, want := range map[string]string{s.URL + "/pic": "png", s.URL + "/away": "", "http://169.254.169.254/x": "", "": ""} {
		address = at
		if raw, err := c.Avatar(context.Background(), "me"); err != nil || string(raw) != want {
			t.Errorf("%s: %q, %v", at, raw, err)
		}
	}
	if raw, err := c.Avatar(context.Background(), "nobody"); err != nil || raw != nil {
		t.Errorf("nobody: %q, %v", raw, err)
	}
}
