package ui

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strings"

	"github.com/TensorRails/warmctl/v2/internal/hf"
)

func (s *Server) hub() *hf.Client {
	c := hf.New()
	s.mu.Lock()
	defer s.mu.Unlock()
	c.Token = s.hfToken
	return c
}

// setHubToken keeps a token in this process's memory, for the jobs it starts.
func (s *Server) setHubToken(w http.ResponseWriter, r *http.Request) error {
	var in struct {
		Token string `json:"token"`
	}
	if err := readJSON(r, &in); err != nil {
		return err
	}
	in.Token = strings.TrimSpace(in.Token)
	if strings.ContainsAny(in.Token, " \t\r\n\x00") {
		return refuse(http.StatusBadRequest, "this is not a token")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.hfToken, s.hfFrom = in.Token, "console"; in.Token == "" {
		if s.hfToken, s.hfFrom = hf.Token(), "host"; s.hfToken == "" {
			s.hfFrom = ""
		}
	}
	return writeJSON(w, map[string]string{"hf_token": s.hfFrom})
}

func (s *Server) searchHub(w http.ResponseWriter, r *http.Request) error {
	found, err := s.hub().Search(r.Context(), strings.TrimSpace(r.URL.Query().Get("q")), 30)
	if err != nil {
		return refuse(http.StatusBadGateway, "%v", err)
	}
	return writeJSON(w, orEmpty(found))
}

// Inspection is a model before a build: what there is to download, what
// it says of itself and how it fits this host.
type Inspection struct {
	Source string `json:"source"` // what build takes
	Repo   string `json:"repo"`
	Commit string `json:"commit"`
	Gated  bool   `json:"gated"`
	// NeedsToken: the Hub refuses the files to the token there is, or wants
	// one. Refusal is its answer.
	NeedsToken bool   `json:"needs_token"`
	Refusal    string `json:"refusal"`
	Bytes      int64  `json:"bytes"`
	Files      int    `json:"files"`
	Weights    int64  `json:"weights"`
	// Local is the directory of a complete download, "" when there is none.
	Local  string `json:"local"`
	Output string `json:"output"` // where the snapshot goes
	// Exists: Output is there already, and build refuses it.
	Exists  bool    `json:"exists"`
	Free    int64   `json:"disk_free"`
	Summary Summary `json:"config"`
	Plan    Plan    `json:"plan"`
}

// Summary is what of config.json matters to the choice of GPUs.
type Summary struct {
	Architecture string `json:"architecture"`
	Type         string `json:"type"`
	Context      int64  `json:"context"`
	DType        string `json:"dtype"`
	Quantization string `json:"quantization"`
	Heads        int64  `json:"heads"`
}

// inspectModel looks at ?source=, hf://ORG/MODEL or a directory of this host.
func (s *Server) inspectModel(w http.ResponseWriter, r *http.Request) error {
	source := strings.TrimSpace(r.URL.Query().Get("source"))
	var m Inspection
	var err error
	if hf.IsRef(source) {
		m, err = s.inspectRemote(r.Context(), source)
	} else {
		m, err = inspectDir(source)
	}
	if err != nil {
		return err
	}
	m.Source = source
	m.Output = filepath.Join(s.o.State, "snapshots", nameOf(source))
	_, err = os.Stat(m.Output)
	m.Exists = err == nil
	gpus, err := s.b.GPUs(r.Context())
	if err != nil {
		m.Plan.Reason = err.Error()
	} else {
		m.Plan = Fit(m.Weights, m.Summary.Heads, gpus)
	}
	h, _ := s.host.get(false, 0, func() (Host, error) { return s.b.Host(r.Context()), nil })
	m.Free = h.DiskFree
	return writeJSON(w, m)
}

func (s *Server) inspectRemote(ctx context.Context, source string) (Inspection, error) {
	ref, err := hf.Parse(source)
	if err != nil {
		return Inspection{}, refuse(http.StatusBadRequest, "%v", err)
	}
	client := s.hub()
	hm, err := client.Model(ctx, ref)
	var status *hf.StatusError
	if errors.As(err, &status) && status.NeedsToken() {
		return Inspection{Repo: ref.Repo, NeedsToken: true, Refusal: err.Error()}, nil
	}
	if err != nil {
		return Inspection{}, refuse(http.StatusBadGateway, "%v", err)
	}
	files := hf.Needed(hm.Files)
	m := Inspection{Repo: hm.Repo, Commit: hm.Commit, Gated: hm.Gated, Bytes: hf.Size(files), Files: len(files),
		Weights: weightBytes(files)}
	if err := client.Access(ctx, hm); errors.As(err, &status) && status.NeedsToken() {
		m.NeedsToken, m.Refusal = true, err.Error()
	} else if config, err := client.Config(ctx, hm); err == nil {
		m.Summary = summarize(config)
	}
	dir := ref.Dir(filepath.Join(s.o.State, "models"))
	if mark, err := hf.ReadMarker(dir); err == nil && mark.Complete && mark.Commit == hm.Commit {
		m.Local = dir
	}
	return m, nil
}

func inspectDir(dir string) (Inspection, error) {
	if !filepath.IsAbs(dir) {
		return Inspection{}, refuse(http.StatusBadRequest, "want hf://ORG/MODEL or the absolute path of a directory")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return Inspection{}, refuse(http.StatusNotFound, "no model in %s: %v", dir, err)
	}
	var config map[string]any
	if err := json.Unmarshal(raw, &config); err != nil {
		return Inspection{}, refuse(http.StatusBadRequest, "%s/config.json: %v", dir, err)
	}
	var files []hf.File
	entries, err := os.ReadDir(dir)
	if err != nil {
		return Inspection{}, err
	}
	for _, e := range entries {
		if info, err := os.Stat(filepath.Join(dir, e.Name())); err == nil && info.Mode().IsRegular() {
			files = append(files, hf.File{Path: e.Name(), Size: info.Size()})
		}
	}
	return Inspection{Repo: filepath.Base(dir), Bytes: hf.Size(files), Files: len(files), Weights: weightBytes(files),
		Local: dir, Summary: summarize(config)}, nil
}

// weightBytes is the size of the weights: safetensors, or PyTorch's files of
// a model without them.
func weightBytes(files []hf.File) int64 {
	var tensors, other int64
	for _, f := range files {
		switch filepath.Ext(f.Path) {
		case ".safetensors":
			tensors += f.Size
		case ".bin", ".pt", ".pth":
			other += f.Size
		}
	}
	if tensors > 0 {
		return tensors
	}
	return other
}

func summarize(config map[string]any) Summary {
	number := func(key string) int64 {
		n, _ := lookup(config, key).(float64)
		return int64(n)
	}
	word := func(key string) string {
		v, _ := lookup(config, key).(string)
		return v
	}
	out := Summary{Type: word("model_type"), Context: number("max_position_embeddings"),
		Heads: number("num_attention_heads"), DType: word("dtype")}
	if out.DType == "" {
		out.DType = word("torch_dtype")
	}
	if list, ok := config["architectures"].([]any); ok && len(list) > 0 {
		out.Architecture, _ = list[0].(string)
	}
	if q, ok := lookup(config, "quantization_config").(map[string]any); ok {
		out.Quantization, _ = q["quant_method"].(string)
	}
	return out
}

// lookup finds a setting at the top of a config or, for a multimodal model,
// in the part of its language model.
func lookup(config map[string]any, key string) any {
	if v, ok := config[key]; ok && v != nil {
		return v
	}
	for _, part := range []string{"text_config", "llm_config", "language_config"} {
		if sub, ok := config[part].(map[string]any); ok && sub[key] != nil {
			return sub[key]
		}
	}
	return nil
}

// Plan is how many GPUs a build of a model needs on this host.
type Plan struct {
	Fits bool `json:"fits"`
	// Parallel is vLLM's --tensor-parallel-size; GPUs the indices to use.
	Parallel int    `json:"parallel"`
	GPUs     string `json:"gpus"`
	// Need is the least memory each GPU must have, Have what it has, in
	// bytes; the rest of Have is for the KV cache.
	Need int64 `json:"need"`
	Have int64 `json:"have"`
	// Reason says why it does not fit, or what to know when it does.
	Reason string `json:"reason"`
}

const (
	// usable is the share of a GPU's memory vLLM takes by default.
	usable = 0.92
	// engineBytes is a guess at what a rank needs besides its weights:
	// CUDA's context, compiled graphs, activations and a small KV cache.
	engineBytes = 3 << 30
)

// Fit finds the fewest GPUs of one model the weights fit on: 1, 2, 4 and so
// on, for vLLM splits the attention heads evenly. It prefers free GPUs.
// It is an estimate; vLLM has the last word.
func Fit(weights, heads int64, gpus []GPU) Plan {
	if len(gpus) == 0 {
		return Plan{Reason: "this host has no GPU"}
	}
	if weights == 0 {
		return Plan{Fits: true, Parallel: 1, GPUs: pick(gpus, gpus[0].Name, 1), Have: gpus[0].MemoryMiB << 20,
			Reason: "the size of the weights is not known"}
	}
	var last Plan
	for n := 1; n <= len(gpus); n *= 2 {
		if heads > 0 && heads%int64(n) != 0 {
			break
		}
		for _, name := range models(gpus) {
			group := named(gpus, name)
			if len(group) < n {
				continue
			}
			p := Plan{Parallel: n, GPUs: pick(gpus, name, n), Have: group[0].MemoryMiB << 20,
				Need: int64(math.Ceil(float64(weights)/float64(n)*1.03)) + engineBytes}
			if p.Fits = float64(p.Need) <= float64(p.Have)*usable; p.Fits {
				return p
			}
			last = p
		}
	}
	last.Reason = fmt.Sprintf("The weights are %.1f GiB, more than the %d × %.0f GiB this host can give them",
		float64(weights)/(1<<30), last.Parallel, float64(last.Have)/(1<<30))
	return last
}

func models(gpus []GPU) []string {
	var out []string
	seen := map[string]bool{}
	for _, g := range gpus {
		if !seen[g.Name] {
			out, seen[g.Name] = append(out, g.Name), true
		}
	}
	return out
}

func named(gpus []GPU, name string) []GPU {
	var out []GPU
	for _, g := range gpus {
		if g.Name == name {
			out = append(out, g)
		}
	}
	return out
}

// pick lists n GPUs of a model, the free ones first, "0,1".
func pick(gpus []GPU, name string, n int) string {
	var free, busy []string
	for _, g := range named(gpus, name) {
		if g.Busy {
			busy = append(busy, fmt.Sprint(g.Index))
		} else {
			free = append(free, fmt.Sprint(g.Index))
		}
	}
	list := append(free, busy...)
	return strings.Join(list[:min(n, len(list))], ",")
}
