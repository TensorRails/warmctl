package ui

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestHubCatalog(t *testing.T) {
	asked := 0
	hub := httptest.NewServer(nil)
	defer hub.Close()
	hub.Config.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/models":
			fmt.Fprint(w, `[{"id":"q/small","pipeline_tag":"text-generation","safetensors":{"parameters":{"BF16":1000000000}}},
				{"id":"q/large","pipeline_tag":"text-generation","safetensors":{"parameters":{"BF16":900000000000}}}]`)
		case "/api/organizations/q/avatar", "/api/organizations/svg/avatar":
			asked++
			fmt.Fprintf(w, `{"avatarUrl":"%s/%s"}`, hub.URL, r.URL.Path[len("/api/organizations/"):])
		case "/q/avatar":
			fmt.Fprint(w, "\x89PNG\r\n\x1a\n")
		case "/svg/avatar":
			fmt.Fprint(w, `<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>`)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	})
	t.Setenv("HF_ENDPOINT", hub.URL)
	s := console(t, &fake{gpus: []GPU{{Name: "A", MemoryMiB: 96 << 10}}}, t.TempDir())
	var got struct{ Models []HubModel }
	if code := call(t, s, "GET", "/api/hf/search?q=x", "", &got); code != 200 || len(got.Models) != 2 {
		t.Fatalf("HTTP %d, %+v", code, got)
	}
	if a, b := got.Models[0], got.Models[1]; a.Fits == nil || !*a.Fits || b.Fits == nil || *b.Fits {
		t.Errorf("%+v", got.Models)
	}
	if call(t, s, "GET", "/api/hf/search?q=x&fits=1", "", &got); len(got.Models) != 1 || got.Models[0].ID != "q/small" {
		t.Errorf("only what fits: %+v", got.Models)
	}
	for name, want := range map[string]int{"q": 200, "svg": 404, "nobody": 404, "..%2fx": 400} {
		if code := call(t, s, "GET", "/api/hf/avatar/"+name, "", nil); code != want {
			t.Errorf("avatar of %s: HTTP %d, want %d", name, code, want)
		}
	}
	if call(t, s, "GET", "/api/hf/avatar/q", "", nil); asked != 2 {
		t.Errorf("the Hub was asked %d times for two pictures", asked)
	}
}
