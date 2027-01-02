package ui

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestStars(t *testing.T) {
	asked, status := 0, http.StatusOK
	github := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		asked++
		w.WriteHeader(status)
		fmt.Fprint(w, `{"stargazers_count":63}`)
	}))
	defer github.Close()
	old := repoAPI
	repoAPI = github.URL
	defer func() { repoAPI = old }()
	s := console(t, &fake{}, t.TempDir())
	stars := func() int {
		var got map[string]int
		if code := call(t, s, "GET", "/api/stars", "", &got); code != 200 {
			t.Fatalf("HTTP %d", code)
		}
		return got["stars"]
	}
	if a, b := stars(), stars(); a != 63 || b != 63 || asked != 1 {
		t.Errorf("%d, then %d stars after %d requests", a, b, asked)
	}
	// GitHub refuses an hour later: the last count stays.
	status = http.StatusForbidden
	s.stars.at = time.Now().Add(-2 * time.Hour)
	if n := stars(); n != 63 || asked != 2 {
		t.Errorf("%d stars after %d requests", n, asked)
	}
}
