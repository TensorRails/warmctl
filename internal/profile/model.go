package profile

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"gopkg.in/yaml.v3"
)

// FromModel is the profile of a model directory that has none: vLLM reads
// the context length and the dtype from the model and gives the KV cache the
// memory the weights leave, instead of the small fixed sizes profiles start
// from, and the engine takes 64 requests at once, as the catalog's do.
func FromModel(dir string) (Profile, error) {
	abs, err := filepath.Abs(dir)
	if err != nil {
		return Profile{}, err
	}
	if !IsModel(abs) {
		return Profile{}, fmt.Errorf("%s holds no model: no config.json or params.json in it", dir)
	}
	size, err := weights(abs)
	if err != nil {
		return Profile{}, err
	}
	id := idOf(filepath.Base(abs))
	return Profile{
		Schema:   Schema,
		ID:       id,
		Model:    Model{ID: filepath.Base(abs), ServedNames: []string{id}},
		Parallel: Parallel{TP: 1},
		VLLM: map[string]any{
			"dtype":                  "auto",
			"max-model-len":          nil,
			"kv-cache-memory-bytes":  nil,
			"max-num-batched-tokens": 8192,
			"enable-chunked-prefill": true,
		},
		Graphs: Graphs{DecodeBatches: []int{1, 2, 4, 8, 16, 24, 32, 48, 64}},
		// Short prompts at each batch replay its graph; the default grid would
		// put 512 tokens at each too. Longer ones may not fit the context.
		Warmup:    Warmup{DecodePromptTokens: 32, PrefillTokens: []Range{{512, 512, 1}}},
		Resources: Resources{Memory: fmt.Sprintf("%dGiB", 64+(size*3/2)>>30)},
	}, nil
}

// IsModel reports whether dir is a model's directory.
func IsModel(dir string) bool {
	for _, name := range []string{"config.json", "params.json"} {
		if info, err := os.Stat(filepath.Join(dir, name)); err == nil && !info.IsDir() {
			return true
		}
	}
	return false
}

// weights is the size of the safetensors files in dir, or of every file
// when it has none.
func weights(dir string) (int64, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return 0, err
	}
	var tensors, all int64
	for _, e := range entries {
		info, err := os.Stat(filepath.Join(dir, e.Name()))
		if errors.Is(err, fs.ErrNotExist) {
			return 0, fmt.Errorf("%s: a link to nothing", filepath.Join(dir, e.Name()))
		}
		if err != nil {
			return 0, err
		}
		if info.IsDir() {
			continue
		}
		all += info.Size()
		if strings.HasSuffix(e.Name(), ".safetensors") {
			tensors += info.Size()
		}
	}
	if tensors > 0 {
		return tensors, nil
	}
	return all, nil
}

var notID = regexp.MustCompile(`[^a-z0-9._-]+`)

// idOf turns a directory's name into a profile id, short enough for a run's.
func idOf(name string) string {
	id := strings.TrimLeft(notID.ReplaceAllString(strings.ToLower(name), "-"), "._-")
	id = strings.TrimRight(id[:min(len(id), 64)], "._-")
	if id == "" {
		return "model"
	}
	return id
}

// ownedFlags are the vllm serve flags a snapshot depends on or that would put
// a secret into it.
var ownedFlags = map[string]string{
	"model":                        "the model is the directory given to build",
	"host":                         "the address is chosen at restore: up --listen",
	"port":                         "the address is chosen at restore: up --listen",
	"uds":                          "the address is chosen at restore: up --listen",
	"api-key":                      "a snapshot must not hold a secret",
	"hf-token":                     "a snapshot must not hold a secret",
	"help":                         "it is a flag of `vllm serve` itself; `warmctl build --help` shows build's",
	"distributed-executor-backend": "a snapshot takes the processes of one host, which mp starts",
	"ssl-keyfile":                  "HTTPS is set at restore: up --tls-cert and --tls-key",
	"ssl-certfile":                 "HTTPS is set at restore: up --tls-cert and --tls-key",
	"enable-sleep-mode":            "a snapshot needs it as warmctl sets it",
	"enable-nccl-comm-suspend":     "a snapshot needs it as warmctl sets it",
	"worker-extension-cls":         "a snapshot needs it as warmctl sets it",
}

// SetFlags applies vllm serve flags as typed on its command line: `--x v`,
// `--x=v`, `--x` alone, `--no-x`, several values, JSON values. The layout and
// the served names go to the profile's own keys.
func (p *Profile) SetFlags(args []string) error {
	for len(args) > 0 {
		arg := args[0]
		if !strings.HasPrefix(arg, "--") || len(arg) == 2 {
			if strings.HasPrefix(arg, "-") {
				return fmt.Errorf("vLLM flag %q: write its long form", arg)
			}
			return fmt.Errorf("%q after --: want a vllm serve flag, such as --max-model-len 32768", arg)
		}
		name, value, joined := strings.Cut(arg[2:], "=")
		values := []string{value}
		args = args[1:]
		if !joined {
			n := 0
			for n < len(args) && isValue(args[n]) {
				n++
			}
			values, args = args[:n], args[n:]
		}
		if err := p.setFlag(strings.ReplaceAll(name, "_", "-"), values); err != nil {
			return err
		}
	}
	return nil
}

// isValue tells a flag's value from the next flag; -1 is a value.
func isValue(arg string) bool {
	if !strings.HasPrefix(arg, "-") {
		return true
	}
	_, err := strconv.ParseFloat(arg, 64)
	return err == nil
}

func (p *Profile) setFlag(name string, values []string) error {
	positive := strings.TrimPrefix(name, "no-")
	if why, ok := ownedFlags[positive]; ok {
		return fmt.Errorf("vLLM flag --%s: %s", name, why)
	}
	if base, _, dotted := strings.Cut(name, "."); dotted {
		return fmt.Errorf("vLLM flag --%s: write the whole --%s as JSON", name, base)
	}
	if !flagName(name) {
		return fmt.Errorf("vLLM flag --%s: not a flag's name", name)
	}
	if p.VLLM == nil {
		p.VLLM = map[string]any{}
	}
	if done, err := p.setKey(name, values); done || err != nil {
		return err
	}
	if len(values) == 0 {
		// --x and --no-x replace each other. The defaults hold only --x, so
		// --no-x has one to remove.
		delete(p.VLLM, "no-"+positive)
		if name != positive {
			p.VLLM[positive] = nil
		}
		p.VLLM[name] = true
		return nil
	}
	parsed := make([]any, len(values))
	for i, v := range values {
		var err error
		if parsed[i], err = flagValue(v); err != nil {
			return fmt.Errorf("vLLM flag --%s: %w", name, err)
		}
	}
	if p.VLLM[name] = parsed; len(parsed) == 1 {
		p.VLLM[name] = parsed[0]
	}
	return nil
}

// setKey sets the profile's own key for a flag that has one; done means the
// flag needs nothing in vllm.
func (p *Profile) setKey(name string, values []string) (done bool, err error) {
	n := 0
	if len(values) == 1 {
		n, _ = strconv.Atoi(values[0])
	}
	switch name {
	case "tensor-parallel-size", "data-parallel-size":
		if n < 1 {
			return false, fmt.Errorf("vLLM flag --%s: want a number of GPUs", name)
		}
		if name == "tensor-parallel-size" {
			p.Parallel.TP = n
		} else {
			p.Parallel.DP = n
		}
		return true, nil
	case "enable-expert-parallel", "no-enable-expert-parallel":
		if len(values) > 0 {
			return false, fmt.Errorf("vLLM flag --%s takes no value; its opposite is --no-enable-expert-parallel", name)
		}
		p.Parallel.EP = name == "enable-expert-parallel"
		return true, nil
	case "served-model-name":
		if len(values) == 0 {
			return false, errors.New("vLLM flag --served-model-name: want a name")
		}
		delete(p.VLLM, name)
		p.Model.ServedNames = slices.Clone(values)
		return true, nil
	case "max-num-seqs":
		if n > 0 {
			p.Graphs.DecodeBatches = batchesUpTo(p.Graphs.decodeBatches(), n)
		}
	}
	return false, nil
}

// flagValue types a value so that EncodeArgv writes it back as typed: numbers
// it would not change, JSON objects, else the string itself.
func flagValue(v string) (any, error) {
	if n, err := strconv.Atoi(v); err == nil && strconv.Itoa(n) == v {
		return n, nil
	}
	if f, err := strconv.ParseFloat(v, 64); err == nil && strconv.FormatFloat(f, 'g', -1, 64) == v {
		return f, nil
	}
	if strings.HasPrefix(v, "{") {
		var out map[string]any
		if err := yaml.Unmarshal([]byte(v), &out); err != nil {
			return nil, fmt.Errorf("not JSON: %w", err)
		}
		return out, nil
	}
	return v, nil
}

// batchesUpTo fits the batches captured as graphs, and warmed, to a limit on
// concurrent requests: those under it and the limit itself.
func batchesUpTo(batches []int, limit int) []int {
	var out []int
	for _, b := range batches {
		if b < limit {
			out = append(out, b)
		}
	}
	return append(out, limit)
}
