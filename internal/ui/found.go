package ui

import (
	"context"
	"net/http"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/hf"
)

// HubModel is a row of the search.
type HubModel struct {
	hf.Found
	// Fits is null when the size of the weights or the GPUs are not known.
	Fits     *bool `json:"fits"`
	Parallel int   `json:"parallel"`
}

// searchHub answers ?q= and ?author= with a page of models, ?cursor= with
// the one after it; ?all=1 leaves in what vLLM does not generate text with,
// ?fits=1 takes out what is not known to fit this host.
func (s *Server) searchHub(w http.ResponseWriter, r *http.Request) error {
	v := r.URL.Query()
	gpus, _ := s.b.GPUs(r.Context())
	q := hf.Query{Text: strings.TrimSpace(v.Get("q")), Author: v.Get("author"),
		All: v.Get("all") != "", Cursor: v.Get("cursor")}
	if v.Get("fits") != "" {
		q.Keep = func(m hf.Found) bool { return m.Weights > 0 && len(gpus) > 0 && Fit(m.Weights, 0, gpus).Fits }
	}
	page, err := s.hub().Search(r.Context(), q)
	if err != nil {
		return refuse(http.StatusBadGateway, "%v", err)
	}
	rows := make([]HubModel, len(page.Models))
	for i, m := range page.Models {
		rows[i].Found = m
		if m.Weights > 0 && len(gpus) > 0 {
			p := Fit(m.Weights, 0, gpus)
			rows[i].Fits, rows[i].Parallel = &p.Fits, p.Parallel
		}
	}
	return writeJSON(w, map[string]any{"models": rows, "next": page.Next})
}

const maxAvatars = 500

var (
	hubName  = regexp.MustCompile(`^[\w-][\w.-]*$`)
	pictures = []string{"image/png", "image/jpeg", "image/webp", "image/gif"}
)

// getAvatar passes on the picture of an organization of the Hub: the page
// itself may load nothing from elsewhere.
func (s *Server) getAvatar(w http.ResponseWriter, r *http.Request) error {
	name := r.PathValue("name")
	if !hubName.MatchString(name) {
		return refuse(http.StatusBadRequest, "%q is not a name", name)
	}
	s.mu.Lock()
	if s.avatars == nil || len(s.avatars) >= maxAvatars {
		s.avatars = map[string]*cached[[]byte]{}
	}
	c := s.avatars[name]
	if c == nil {
		c = &cached[[]byte]{}
		s.avatars[name] = c
	}
	s.mu.Unlock()
	raw, err := c.get(false, 24*time.Hour, func() ([]byte, error) {
		return s.hub().Avatar(context.WithoutCancel(r.Context()), name)
	})
	if err != nil {
		return refuse(http.StatusBadGateway, "%v", err)
	}
	// A picture that is a document, as SVG is, could run scripts here.
	kind := http.DetectContentType(raw)
	if !slices.Contains(pictures, kind) {
		return refuse(http.StatusNotFound, "%s has no picture", name)
	}
	w.Header().Set("Content-Type", kind)
	w.Header().Set("Cache-Control", "private, max-age=86400")
	_, err = w.Write(raw)
	return err
}
