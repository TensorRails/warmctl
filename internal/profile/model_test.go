package profile

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/TensorRails/warmctl/v2"
)

func modelDir(t *testing.T, name string) string {
	t.Helper()
	dir := filepath.Join(t.TempDir(), name)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, f := range []string{"config.json", "model.safetensors"} {
		if err := os.WriteFile(filepath.Join(dir, f), []byte("{}"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// A model without a profile gets vLLM's own context length and KV cache, not
// the small ones profiles start from, and its layout from the vLLM flags.
func TestFromModel(t *testing.T) {
	p, err := FromModel(modelDir(t, "My Llama_70B"))
	if err != nil {
		t.Fatal(err)
	}
	if p.ID != "my-llama_70b" || p.Model.ID != "My Llama_70B" || p.Resources.Memory != "64GiB" {
		t.Errorf("%+v", p)
	}
	if err := p.SetFlags(strings.Fields("--tensor-parallel-size 4 --max_model_len 32768 --max-num-seqs=20")); err != nil {
		t.Fatal(err)
	}
	defaults, err := Loader{Assets: warmctl.Assets}.Defaults()
	if err != nil {
		t.Fatal(err)
	}
	l, err := Resolve(defaults, p)
	if err != nil {
		t.Fatal(err)
	}
	argv := " " + strings.Join(l.Argv, " ") + " "
	for _, want := range []string{" --tensor-parallel-size 4 ", " --max-model-len 32768 ", " --max-num-seqs 20 ", " --dtype=auto ",
		" --served-model-name my-llama_70b ", " --enable-sleep-mode ", " --gpu-memory-utilization 0.85 "} {
		if !strings.Contains(argv, want) {
			t.Errorf("no%sin%s", want, argv)
		}
	}
	if strings.Contains(argv, "kv-cache-memory-bytes") {
		t.Errorf("a fixed KV cache: %s", argv)
	}
	if want := []int{1, 2, 4, 8, 16, 20}; !reflect.DeepEqual(l.CaptureSizes, want) {
		t.Errorf("capture sizes %v, want %v", l.CaptureSizes, want)
	}
	// Every batch with a short prompt, one longer prompt alone.
	want := []WarmupCase{{512, 1, 32}, {32, 1, 32}, {32, 2, 32}, {32, 4, 32}, {32, 8, 32}, {32, 16, 32}, {32, 20, 32}}
	if got := l.WarmupCases(); !reflect.DeepEqual(got, want) {
		t.Errorf("warmup %v, want %v", got, want)
	}
	if _, err := FromModel(t.TempDir()); err == nil || !strings.Contains(err.Error(), "config.json") {
		t.Errorf("a directory without a model: %v", err)
	}
}

func TestIDOf(t *testing.T) {
	for name, want := range map[string]string{"Qwen3-8B": "qwen3-8b", "__x y__": "x-y", "...": "model", "модель": "model",
		strings.Repeat("a", 70): strings.Repeat("a", 64)} {
		if got := idOf(name); got != want || !idPattern.MatchString(got) {
			t.Errorf("idOf(%q) = %q, want %q", name, got, want)
		}
	}
}

func TestSetFlags(t *testing.T) {
	for _, c := range []struct {
		args string
		want string // the argv, without what every launch has
	}{
		{"--max-model-len 8192", "--max-model-len 8192"},
		{"--max-model-len=32k", "--max-model-len=32k"},
		{"--seed -1 --trust-remote-code", "--seed -1 --trust-remote-code"},
		{"--gpu-memory-utilization 0.90", "--gpu-memory-utilization=0.90"},
		{"--revision 0012", "--revision=0012"},
		{"--no-enable-prefix-caching", "--no-enable-prefix-caching"},
		{"--no-enable-prefix-caching --enable-prefix-caching", "--enable-prefix-caching"},
		{"--lora-modules a=/x b=/y", "--lora-modules a=/x b=/y"},
		{`--speculative-config {"method":"mtp","num_speculative_tokens":3}`,
			`--speculative-config {"method":"mtp","num_speculative_tokens":3}`},
	} {
		p := Profile{VLLM: map[string]any{"enable-prefix-caching": true}}
		if err := p.SetFlags(strings.Fields(c.args)); err != nil {
			t.Errorf("%s: %v", c.args, err)
			continue
		}
		options := mergeAny(nil, p.VLLM)
		if !strings.Contains(c.args, "prefix-caching") {
			delete(options, "enable-prefix-caching")
		}
		argv, err := EncodeArgv("/model", options, nil)
		if got := strings.Join(argv[min(3, len(argv)):], " "); err != nil || got != c.want {
			t.Errorf("%s: %q, %v; want %q", c.args, got, err, c.want)
		}
	}
	p := Profile{Parallel: Parallel{TP: 1}}
	if err := p.SetFlags(strings.Fields("--data-parallel-size 2 --enable-expert-parallel --served-model-name a b")); err != nil ||
		p.Parallel != (Parallel{TP: 1, DP: 2, EP: true}) || len(p.Model.ServedNames) != 2 {
		t.Errorf("%+v, %v", p, err)
	}
	for args, want := range map[string]string{
		"--port 1": "up --listen", "--api-key x": "secret", "--no-enable-sleep-mode": "a snapshot needs it",
		"--help": "warmctl build --help", "--distributed-executor-backend ray": "mp",
		"--enable-expert-parallel=false": "takes no value",
		"-tp 4":                          "long form", "x": "want a vllm serve flag", "--tensor-parallel-size x": "number of GPUs",
		"--compilation-config.mode 3": "as JSON", "--speculative-config {": "not JSON",
	} {
		if err := p.SetFlags(strings.Fields(args)); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v, want %q", args, err, want)
		}
	}
}
