// Package hf reads models from the Hugging Face Hub: it searches, describes a
// repository at one commit and downloads the files an engine loads, checking
// each against the digest the Hub records for it.
package hf

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

// Scheme prefixes a Hub model on the command line: hf://Qwen/Qwen3-8B.
const Scheme = "hf://"

// DefaultEndpoint is the public Hub; HF_ENDPOINT names a mirror.
const DefaultEndpoint = "https://huggingface.co"

// Client talks to one Hub.
type Client struct {
	Endpoint string
	// Token is sent to the Hub alone, never to the storage it redirects to.
	Token string
	HTTP  *http.Client
}

// New is a client of HF_ENDPOINT with this user's token.
func New() *Client {
	endpoint := strings.TrimSuffix(os.Getenv("HF_ENDPOINT"), "/")
	if endpoint == "" {
		endpoint = DefaultEndpoint
	}
	return &Client{Endpoint: endpoint, Token: Token()}
}

// Token is the user's token, from where the hf program looks for it.
func Token() string {
	for _, name := range []string{"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"} {
		if v := strings.TrimSpace(os.Getenv(name)); v != "" {
			return v
		}
	}
	home := os.Getenv("HF_HOME")
	if home == "" {
		user, err := os.UserHomeDir()
		if err != nil {
			return ""
		}
		home = filepath.Join(user, ".cache", "huggingface")
	}
	raw, _ := os.ReadFile(filepath.Join(home, "token"))
	return strings.TrimSpace(string(raw))
}

// Ref is a model of the Hub at a revision.
type Ref struct{ Repo, Revision string }

var (
	repoPattern     = regexp.MustCompile(`^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$`)
	revisionPattern = regexp.MustCompile(`^[\w][\w./-]*$`)
)

// IsRef reports an hf:// reference.
func IsRef(s string) bool { return strings.HasPrefix(s, Scheme) }

// Parse reads hf://ORG/NAME[@REVISION]; the scheme may be left out.
func Parse(s string) (Ref, error) {
	repo, revision, pinned := strings.Cut(strings.TrimPrefix(s, Scheme), "@")
	if !pinned {
		revision = "main"
	}
	if !repoPattern.MatchString(repo) || strings.Contains(repo, "..") ||
		!revisionPattern.MatchString(revision) || strings.Contains(revision, "..") {
		return Ref{}, fmt.Errorf("%q: want hf://ORG/NAME or hf://ORG/NAME@REVISION", s)
	}
	return Ref{Repo: repo, Revision: revision}, nil
}

// Dir is where a model goes under root: ORG/NAME, so that the name a build
// takes from its directory is the model's.
func (r Ref) Dir(root string) string { return filepath.Join(root, filepath.FromSlash(r.Repo)) }

// File is one file of a repository at a commit.
type File struct {
	Path string `json:"path"`
	Size int64  `json:"size"`
	// SHA256 is the content's digest, of a large file; Blob the git blob id,
	// which for the others is the digest of the content too.
	SHA256 string `json:"sha256,omitempty"`
	Blob   string `json:"blob"`
}

// id tells two contents of a path apart.
func (f File) id() string {
	if f.SHA256 != "" {
		return f.SHA256
	}
	return f.Blob
}

// Model is a repository at one commit.
type Model struct {
	Repo string `json:"repo"`
	// Commit is what the revision asked for resolved to.
	Commit string `json:"commit"`
	// Gated: the Hub serves the files only to an account that accepted the
	// model's terms.
	Gated bool   `json:"gated"`
	Files []File `json:"files"`
}

// StatusError is an answer of the Hub other than 200.
type StatusError struct {
	Repo   string
	Status int
	token  bool
}

func (e *StatusError) Error() string {
	switch {
	case e.NeedsToken() && e.token:
		return fmt.Sprintf("Hugging Face refuses %s to this token (HTTP %d): accept the model's terms on its page "+
			"with the token's account", e.Repo, e.Status)
	case e.NeedsToken():
		return fmt.Sprintf("Hugging Face wants a token for %s (HTTP %d): it is gated, private or does not exist; "+
			"set HF_TOKEN", e.Repo, e.Status)
	case e.Status == http.StatusNotFound:
		return fmt.Sprintf("Hugging Face has no %s at this revision", e.Repo)
	}
	return fmt.Sprintf("Hugging Face: HTTP %d for %s", e.Status, e.Repo)
}

// NeedsToken reports an answer that another token may change.
func (e *StatusError) NeedsToken() bool {
	return e.Status == http.StatusUnauthorized || e.Status == http.StatusForbidden
}

// Model describes ref.
func (c *Client) Model(ctx context.Context, ref Ref) (Model, error) {
	var out struct {
		SHA      string          `json:"sha"`
		Gated    json.RawMessage `json:"gated"` // false, "auto" or "manual"
		Siblings []struct {
			Name string `json:"rfilename"`
			Blob string `json:"blobId"`
			Size int64  `json:"size"`
			LFS  *struct {
				SHA256 string `json:"sha256"`
				Size   int64  `json:"size"`
			} `json:"lfs"`
		} `json:"siblings"`
	}
	path := "/api/models/" + ref.Repo + "/revision/" + url.PathEscape(ref.Revision) + "?blobs=true"
	if err := c.json(ctx, ref.Repo, path, &out); err != nil {
		return Model{}, err
	}
	m := Model{Repo: ref.Repo, Commit: out.SHA, Gated: len(out.Gated) > 0 && string(out.Gated) != "false" &&
		string(out.Gated) != "null"}
	for _, s := range out.Siblings {
		f := File{Path: s.Name, Size: s.Size, Blob: s.Blob}
		if s.LFS != nil {
			f.SHA256, f.Size = s.LFS.SHA256, s.LFS.Size
		}
		if !filepath.IsLocal(f.Path) || strings.Contains(f.Path, `\`) {
			return Model{}, fmt.Errorf("hugging face: %s lists a file outside it: %q", ref.Repo, f.Path)
		}
		m.Files = append(m.Files, f)
	}
	return m, nil
}

// Config reads a model's config.json; nil when it has none.
func (c *Client) Config(ctx context.Context, m Model) (map[string]any, error) {
	for _, f := range m.Files {
		if f.Path != "config.json" {
			continue
		}
		var out map[string]any
		err := c.json(ctx, m.Repo, "/"+m.Repo+"/resolve/"+m.Commit+"/config.json", &out)
		return out, err
	}
	return nil, nil
}

// Found is one model of a search.
type Found struct {
	ID        string   `json:"id"`
	Downloads int64    `json:"downloads"`
	Gated     bool     `json:"gated"`
	Tags      []string `json:"-"`
}

// Search lists the most downloaded models matching text that vLLM may load:
// those with safetensors.
func (c *Client) Search(ctx context.Context, text string, limit int) ([]Found, error) {
	query := url.Values{"search": {text}, "sort": {"downloads"}, "direction": {"-1"}, "filter": {"safetensors"},
		"limit": {fmt.Sprint(limit)}, "expand[]": {"gated", "downloads", "tags"}}
	var rows []struct {
		ID        string          `json:"id"`
		Downloads int64           `json:"downloads"`
		Gated     json.RawMessage `json:"gated"`
		Tags      []string        `json:"tags"`
	}
	if err := c.json(ctx, "the search", "/api/models?"+query.Encode(), &rows); err != nil {
		return nil, err
	}
	out := make([]Found, len(rows))
	for i, r := range rows {
		gated := len(r.Gated) > 0 && string(r.Gated) != "false" && string(r.Gated) != "null"
		out[i] = Found{ID: r.ID, Downloads: r.Downloads, Gated: gated, Tags: r.Tags}
	}
	return out, nil
}

// maxJSON bounds an answer: a repository of thousands of files stays below.
const maxJSON = 32 << 20

func (c *Client) json(ctx context.Context, repo, path string, out any) error {
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	resp, err := c.get(ctx, repo, path, 0)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	return json.NewDecoder(io.LimitReader(resp.Body, maxJSON)).Decode(out)
}

// get asks for path from byte from on.
func (c *Client) get(ctx context.Context, repo, path string, from int64) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.Endpoint+path, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "warmctl")
	if c.Token != "" {
		req.Header.Set("Authorization", "Bearer "+c.Token)
	}
	if from > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", from))
	}
	client := c.HTTP
	if client == nil {
		client = http.DefaultClient
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode == http.StatusOK || from > 0 && resp.StatusCode == http.StatusPartialContent {
		return resp, nil
	}
	resp.Body.Close()
	return nil, &StatusError{Repo: repo, Status: resp.StatusCode, token: c.Token != ""}
}

// Access is whether this client may read a model's files: the Hub describes a
// gated model to anyone and refuses its files. A StatusError is the Hub's no.
func (c *Client) Access(ctx context.Context, m Model) error {
	if !m.Gated || len(m.Files) == 0 {
		return nil
	}
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	name := m.Files[0].Path
	for _, f := range m.Files {
		if f.Path == "config.json" {
			name = f.Path
		}
	}
	resp, err := c.get(ctx, m.Repo, "/"+m.Repo+"/resolve/"+m.Commit+"/"+(&url.URL{Path: name}).EscapedPath(), 0)
	if err != nil {
		return err
	}
	return resp.Body.Close()
}

// permanent reports an error that asking again will not change.
func permanent(err error) bool {
	var s *StatusError
	return errors.As(err, &s) && s.Status >= 400 && s.Status < 500 &&
		s.Status != http.StatusTooManyRequests && s.Status != http.StatusRequestTimeout
}
