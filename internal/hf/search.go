package hf

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"time"
)

// Query is a search of the Hub.
type Query struct {
	Text   string // "" lists what is trending
	Author string // an organization or a user, "" for all
	// All keeps what vLLM does not generate text with: embeddings, speech,
	// GGUF files, adapters.
	All bool
	// Keep, when set, drops the models it refuses before a page is counted.
	Keep   func(Found) bool
	Cursor string // Page.Next of the page before
}

// Found is one model of a search.
type Found struct {
	ID        string `json:"id"`
	Downloads int64  `json:"downloads"`
	Gated     bool   `json:"gated"`
	Params    int64  `json:"params"`
	// Weights is the size of the weights in bytes, an estimate from the
	// types of the parameters; 0 when the Hub does not tell them.
	Weights int64 `json:"weights"`
}

// Page is a part of the answer; Next is "" on the last one.
type Page struct {
	Models []Found
	Next   string
}

const (
	hubRows  = 50 // rows asked of the Hub at once
	pageRows = 20 // rows that are enough for an answer
	hubPages = 4  // requests for one answer: a search may match none but embeddings
)

// Search lists models with safetensors, the most downloaded first.
func (c *Client) Search(ctx context.Context, q Query) (Page, error) {
	var out Page
	out.Next = q.Cursor
	for range hubPages {
		rows, next, err := c.search(ctx, q, out.Next)
		if err != nil {
			return Page{}, err
		}
		for _, r := range rows {
			if f := r.found(); (q.All || r.generates()) && (q.Keep == nil || q.Keep(f)) {
				out.Models = append(out.Models, f)
			}
		}
		if out.Next = next; next == "" || len(out.Models) >= pageRows {
			break
		}
	}
	return out, nil
}

type hubRow struct {
	ID          string          `json:"id"`
	Downloads   int64           `json:"downloads"`
	Gated       json.RawMessage `json:"gated"`
	Tags        []string        `json:"tags"`
	Task        string          `json:"pipeline_tag"`
	Safetensors struct {
		Parameters map[string]int64 `json:"parameters"`
	} `json:"safetensors"`
}

func (c *Client) search(ctx context.Context, q Query, cursor string) ([]hubRow, string, error) {
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	query := url.Values{"sort": {"downloads"}, "filter": {"safetensors"}, "limit": {fmt.Sprint(hubRows)},
		"expand[]": {"gated", "downloads", "tags", "pipeline_tag", "safetensors"}}
	if q.Text == "" {
		query.Set("sort", "trendingScore")
	}
	for name, v := range map[string]string{"search": q.Text, "author": q.Author, "cursor": cursor} {
		if v != "" {
			query.Set(name, v)
		}
	}
	resp, err := c.get(ctx, "the search", "/api/models?"+query.Encode(), 0)
	if err != nil {
		return nil, "", err
	}
	defer resp.Body.Close()
	var rows []hubRow
	err = json.NewDecoder(io.LimitReader(resp.Body, maxJSON)).Decode(&rows)
	return rows, nextCursor(resp.Header.Get("Link")), err
}

// nextCursor reads `<https://…&cursor=X>; rel="next"`. The cursor alone is
// taken: where to ask is not the answer's to say.
func nextCursor(link string) string {
	address, rel, _ := strings.Cut(strings.TrimPrefix(link, "<"), ">")
	if !strings.Contains(rel, `rel="next"`) {
		return ""
	}
	u, err := url.Parse(address)
	if err != nil {
		return ""
	}
	return u.Query().Get("cursor")
}

// generates is whether vLLM may answer chats with the model.
func (r hubRow) generates() bool {
	switch r.Task {
	case "text-generation", "image-text-to-text", "any-to-any", "video-text-to-text", "audio-text-to-text":
	default:
		return false
	}
	return len(r.Safetensors.Parameters) > 0 && !slices.ContainsFunc(r.Tags, func(t string) bool {
		return t == "peft" || t == "lora" || t == "adapter" || t == "mlx"
	})
}

func (r hubRow) found() Found {
	f := Found{ID: r.ID, Downloads: r.Downloads,
		Gated: len(r.Gated) > 0 && string(r.Gated) != "false" && string(r.Gated) != "null"}
	for dtype, n := range r.Safetensors.Parameters {
		f.Params += n
		switch dtype {
		case "F64", "I64", "U64":
			f.Weights += 8 * n
		case "F32":
			f.Weights += 4 * n
		case "BF16", "F16", "I16", "U16":
			f.Weights += 2 * n
		case "U8", "I32", "U4", "I4", "F4":
			// Packed 4-bit weights, which the Hub counts one by one.
			f.Weights += n / 2
		default:
			f.Weights += n
		}
	}
	return f
}

// maxAvatar bounds a picture; the Hub's are a few KiB.
const maxAvatar = 1 << 20

// Avatar is the picture of an organization or a user, nil when it has none.
func (c *Client) Avatar(ctx context.Context, name string) ([]byte, error) {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	var at struct {
		URL string `json:"avatarUrl"`
	}
	var status *StatusError
	for _, kind := range []string{"organizations", "users"} {
		err := c.json(ctx, name, "/api/"+kind+"/"+url.PathEscape(name)+"/avatar", &at)
		if errors.As(err, &status) && status.Status == http.StatusNotFound {
			continue
		}
		if err != nil {
			return nil, err
		}
		break
	}
	u, err := url.Parse(at.URL)
	if err != nil || at.URL == "" || !c.owns(u) {
		return nil, nil //nolint:nilerr // no picture is an answer
	}
	return c.picture(ctx, u)
}

// owns keeps the console from fetching whatever address an answer names.
func (c *Client) owns(u *url.URL) bool {
	if u.Scheme == "https" && strings.HasSuffix(u.Hostname(), ".huggingface.co") {
		return true
	}
	home, err := url.Parse(c.Endpoint)
	return err == nil && u.Scheme == home.Scheme && u.Host == home.Host
}

// picture reads an image, without the token.
func (c *Client) picture(ctx context.Context, u *url.URL) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "warmctl")
	client := http.Client{CheckRedirect: func(r *http.Request, via []*http.Request) error {
		if len(via) > 3 || !c.owns(r.URL) {
			return http.ErrUseLastResponse
		}
		return nil
	}}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, nil
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxAvatar+1))
	if err != nil || len(raw) > maxAvatar {
		return nil, err
	}
	return raw, nil
}
