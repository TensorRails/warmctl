package ui

import (
	"bufio"
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"time"
)

// instances are those Docker runs, with the console's job of each, and those
// that the console's jobs serve without Docker. One whose job has not got to
// serving yet is not listed: the page shows that job.
func (s *Server) instances(ctx context.Context) ([]Instance, error) {
	list, err := s.b.Instances(ctx)
	ups := map[string]View{}
	for _, v := range s.jobs.views() {
		if v.Kind == "up" && v.State == running {
			ups[v.Request.ID] = v
		}
	}
	var out []Instance
	for _, i := range list {
		v, ours := ups[i.ID]
		if ours && v.Serving == "" {
			delete(ups, i.ID)
			continue
		}
		if ours {
			i.Job = v.ID
			delete(ups, i.ID)
		}
		out = append(out, i)
	}
	for id, v := range ups {
		if v.Serving == "" {
			continue
		}
		u, err := url.Parse(v.Serving)
		if err != nil {
			continue
		}
		out = append(out, Instance{ID: id, Listen: u.Host, Started: v.Started, Snapshot: v.Request.Source,
			Model: nameOf(v.Request.Source), Job: v.ID})
	}
	return out, err
}

func (s *Server) instance(r *http.Request) (Instance, error) {
	list, err := s.instances(r.Context())
	for _, i := range list {
		if i.ID == r.PathValue("id") {
			return i, nil
		}
	}
	if err != nil {
		return Instance{}, err
	}
	return Instance{}, refuse(http.StatusNotFound, "no instance %q serves on this host", r.PathValue("id"))
}

// names are the ids and ports that are in use.
type names struct {
	ids   map[string]bool
	ports map[string]bool
}

func (s *Server) taken(ctx context.Context) (names, error) {
	n := names{ids: map[string]bool{}, ports: map[string]bool{}}
	add := func(id, listen string) {
		n.ids[id] = true
		if _, port, err := net.SplitHostPort(listen); err == nil {
			n.ports[port] = true
		}
	}
	add("", s.o.Listen)
	list, err := s.b.Instances(ctx)
	if err != nil {
		return n, err
	}
	for _, i := range list {
		add(i.ID, i.Listen)
	}
	for _, v := range s.jobs.views() {
		if v.Kind == "up" && v.State == running {
			add(v.Request.ID, v.Request.Listen)
		}
	}
	return n, nil
}

func (n names) freeID(base string) string {
	id := base
	for i := 2; n.ids[id]; i++ {
		id = fmt.Sprintf("%s-%d", base, i)
	}
	return id
}

// freeListen is the first loopback port from 8000 on that nothing has.
func (n names) freeListen() string {
	for port := 8000; port < 8100; port++ {
		if n.ports[strconv.Itoa(port)] {
			continue
		}
		// On every address: an instance may be asked for 0.0.0.0 next.
		l, err := net.Listen("tcp", fmt.Sprintf(":%d", port))
		if err != nil {
			continue
		}
		_ = l.Close()
		return fmt.Sprintf("127.0.0.1:%d", port)
	}
	return "127.0.0.1:0"
}

// stopInstance drains an instance and stops it. One of the console's own gets
// what Ctrl-C would send it; for another, warmctl down runs.
func (s *Server) stopInstance(w http.ResponseWriter, r *http.Request) error {
	i, err := s.instance(r)
	if err != nil {
		return err
	}
	if i.Job != "" {
		r.SetPathValue("id", i.Job)
		return s.cancelJob(w, r)
	}
	in := Request{Kind: "down", ID: i.ID}
	state := s.o.State
	if state == defaultState {
		state = ""
	}
	args, err := in.Args(state, s.o.Docker)
	if err != nil {
		return err
	}
	j, err := s.jobs.start(in, args, nil)
	if err != nil {
		return err
	}
	return writeJSON(w, j.view())
}

// engineLog is the end of the engine's log.
func (s *Server) engineLog(w http.ResponseWriter, r *http.Request) error {
	i, err := s.instance(r)
	if err != nil {
		return err
	}
	raw, err := readEnd(i.Log, 256<<10)
	if err != nil {
		return refuse(http.StatusNotFound, "no engine log: %v", err)
	}
	// The console reads the metrics all the time, and would fill the log it shows.
	lines := slices.DeleteFunc(strings.SplitAfter(string(raw), "\n"), func(l string) bool {
		return strings.Contains(l, `"GET /metrics `) || strings.Contains(l, `"GET /v1/models `)
	})
	return writeJSON(w, map[string]string{"text": strings.Join(lines, "")})
}

// base is the address of an instance as this host reaches it.
func (i Instance) base() (string, error) {
	host, port, err := net.SplitHostPort(i.Listen)
	if err != nil {
		return "", err
	}
	if ip := net.ParseIP(host); host == "" || ip != nil && ip.IsUnspecified() {
		host = "127.0.0.1"
	}
	scheme := "http://"
	if i.TLS {
		scheme = "https://"
	}
	return scheme + net.JoinHostPort(host, port), nil
}

// engine is the client for instances, which are on this host: no proxy, and a
// certificate, made for the host's name, is not checked.
var engine = &http.Client{Transport: &http.Transport{Proxy: nil, IdleConnTimeout: 30 * time.Second,
	MaxIdleConnsPerHost: 64, TLSClientConfig: &tls.Config{InsecureSkipVerify: true}}}

// ask sends a request to an instance; an answer other than 200 is an error
// with the engine's own words.
func (i Instance) ask(ctx context.Context, method, path string, body any) (io.ReadCloser, error) {
	base, err := i.base()
	if err != nil {
		return nil, err
	}
	var payload io.Reader
	if body != nil {
		raw, err := json.Marshal(body)
		if err != nil {
			return nil, err
		}
		payload = bytes.NewReader(raw)
	}
	req, err := http.NewRequestWithContext(ctx, method, base+path, payload)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := engine.Do(req)
	if err != nil {
		return nil, refuse(http.StatusBadGateway, "%s does not answer: %v", i.ID, err)
	}
	if resp.StatusCode == http.StatusOK {
		return resp.Body, nil
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<10))
	return nil, refuse(http.StatusBadGateway, "%s: HTTP %d: %s", i.ID, resp.StatusCode, strings.TrimSpace(string(raw)))
}

// prompt is a question to an instance.
type prompt struct {
	Messages    []message `json:"messages"`
	MaxTokens   int       `json:"max_tokens"`
	Temperature float64   `json:"temperature"`
}

type message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// chunk is what of a streamed completion the console reads, of both APIs.
type chunk struct {
	Choices []struct {
		Text  string `json:"text"`
		Delta struct {
			Content          string `json:"content"`
			Reasoning        string `json:"reasoning"`
			ReasoningContent string `json:"reasoning_content"`
		} `json:"delta"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage *struct {
		Prompt     int `json:"prompt_tokens"`
		Completion int `json:"completion_tokens"`
		Details    *struct {
			Cached int `json:"cached_tokens"`
		} `json:"prompt_tokens_details"`
	} `json:"usage"`
	Error json.RawMessage `json:"error"`
}

// chatResult is how fast an answer came, timed on this host: the way from
// the browser is not in it.
type chatResult struct {
	TTFT      float64 `json:"ttft_ms"`
	Total     float64 `json:"total_ms"`
	Prompt    int     `json:"prompt_tokens"`
	Cached    int     `json:"cached_tokens"`
	Tokens    int     `json:"completion_tokens"`
	PerSecond float64 `json:"tokens_per_second"`
	Finish    string  `json:"finish"`
}

func (s *Server) chat(w http.ResponseWriter, r *http.Request) error {
	i, err := s.instance(r)
	if err != nil {
		return err
	}
	return i.chat(w, r)
}

// chat asks an instance and streams the answer with its timing.
func (i Instance) chat(w http.ResponseWriter, r *http.Request) error {
	var in prompt
	if err := readJSON(r, &in); err != nil {
		return err
	}
	if len(in.Messages) == 0 {
		return refuse(http.StatusBadRequest, "nothing to ask")
	}
	model, err := i.served(r.Context())
	if err != nil {
		return err
	}
	body := map[string]any{"model": model.ID, "max_tokens": min(max(in.MaxTokens, 1), 8192),
		"temperature": in.Temperature, "stream": true, "stream_options": map[string]bool{"include_usage": true}}
	body["messages"] = in.Messages
	start := time.Now()
	stream, err := i.ask(r.Context(), http.MethodPost, "/v1/chat/completions", body)
	if err != nil && strings.Contains(err.Error(), "chat template") {
		// A base model: it continues the text.
		delete(body, "messages")
		body["prompt"] = in.Messages[len(in.Messages)-1].Content
		start = time.Now()
		stream, err = i.ask(r.Context(), http.MethodPost, "/v1/completions", body)
	}
	if err != nil {
		return err
	}
	defer stream.Close()
	relay(stream, start, events(w), func(int) {})
	return nil
}

// reply is a streamed completion as it arrives.
type reply struct {
	send        func(string, any)
	count       func(tokens int)
	first, last time.Time // of the chunks with text
	res         chatResult
}

// relay reads a streamed completion into text, thought, done and error events.
// count gets the tokens generated so far with each usage the engine reports.
func relay(stream io.Reader, start time.Time, send func(string, any), count func(tokens int)) {
	a := reply{send: send, count: count}
	sc := bufio.NewScanner(stream)
	sc.Buffer(nil, 4<<20)
	for sc.Scan() {
		data, ok := strings.CutPrefix(sc.Text(), "data: ")
		var c chunk
		if !ok || data == "[DONE]" || json.Unmarshal([]byte(data), &c) != nil {
			continue
		}
		if len(c.Error) > 0 && string(c.Error) != "null" {
			send("error", string(c.Error))
			return
		}
		a.take(c)
	}
	if err := sc.Err(); err != nil {
		send("error", "the answer broke off: "+err.Error())
		return
	}
	a.res.Total = ms(time.Since(start))
	if !a.first.IsZero() {
		a.res.TTFT = ms(a.first.Sub(start))
		if span := a.last.Sub(a.first).Seconds(); span > 0 && a.res.Tokens > 1 {
			a.res.PerSecond = float64(a.res.Tokens-1) / span
		}
	}
	send("done", a.res)
}

func (a *reply) take(c chunk) {
	for _, o := range c.Choices {
		thought, text := o.Delta.Reasoning+o.Delta.ReasoningContent, o.Delta.Content+o.Text
		if thought+text != "" {
			if a.last = time.Now(); a.first.IsZero() {
				a.first = a.last
			}
		}
		if thought != "" {
			a.send("thought", thought)
		}
		if text != "" {
			a.send("text", text)
		}
		if o.FinishReason != "" {
			a.res.Finish = o.FinishReason
		}
	}
	if c.Usage != nil {
		a.res.Prompt, a.res.Tokens = c.Usage.Prompt, c.Usage.Completion
		a.count(a.res.Tokens)
		if c.Usage.Details != nil {
			a.res.Cached = c.Usage.Details.Cached
		}
	}
}

func ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }

// servedModel is the name an instance's model goes by, and how many tokens a
// request and its answer may have, 0 when unknown.
type servedModel struct {
	ID     string `json:"id"`
	MaxLen int    `json:"max_model_len"`
}

func (i Instance) served(ctx context.Context) (servedModel, error) {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	body, err := i.ask(ctx, http.MethodGet, "/v1/models", nil)
	if err != nil {
		return servedModel{}, err
	}
	defer body.Close()
	var out struct {
		Data []servedModel `json:"data"`
	}
	if err := json.NewDecoder(io.LimitReader(body, 1<<20)).Decode(&out); err != nil {
		return servedModel{}, err
	}
	if len(out.Data) == 0 {
		return servedModel{}, refuse(http.StatusBadGateway, "%s lists no model", i.ID)
	}
	return out.Data[0], nil
}
