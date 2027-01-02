package cli

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"slices"
	"strings"

	"github.com/TensorRails/warmctl/v2/internal/progress"
	"github.com/TensorRails/warmctl/v2/internal/restore"
)

// compatibility is the usage of a flag that does nothing any more; help
// leaves it out.
const compatibility = "accepted for compatibility"

// testFlag is for warmctl's own end-to-end tests; help leaves it out too.
const testFlag = "test-cpu"

// helpText is what `warmctl CMD --help` says above the flags.
type helpText struct {
	about    string
	usage    []string
	examples []string
	common   []string // the flags to show first, in this order
	hidden   []string // flags that are taken and do nothing for this command
}

var helpTexts = map[string]helpText{
	"build": {
		about: "Start vLLM, warm it up and snapshot it into a directory that `warmctl up` serves. Give it a\n" +
			"model's directory, a model of Hugging Face, or a profile with settings tuned for a model\n" +
			"and a GPU. Flags of `vllm serve` go after --.",
		usage: []string{"MODEL_DIR|hf://ORG/MODEL [flags] [-- VLLM_FLAGS]",
			"PROFILE_ID|FILE.yaml --model-dir DIR [flags] [-- VLLM_FLAGS]"},
		examples: []string{
			"warmctl build /models/my-llama",
			"warmctl build /models/my-llama-70b --output /snaps/llama -- --tensor-parallel-size 4 --max-model-len 32768",
			"warmctl build hf://Qwen/Qwen3-8B --push dir:/mnt/shared/qwen3-8b",
			"warmctl build qwen3-8b-h100-tp1 --model-dir /models/qwen3-8b",
			"warmctl build /models/my-llama --print-profile > my-llama.yaml    # to edit and keep in git",
		},
		common: []string{"model-dir", "output", "gpus", "in-place", "print-profile", "compress", "push", "progress"},
		hidden: []string{"cuda-execution", "backend"},
	},
	"up": {
		about: "Serve a snapshot, pulling it first when needed. It stays in the foreground until Ctrl-C\n" +
			"or `warmctl down ID`.",
		usage: []string{"NAME[:TAG]|DIR|oci://REGISTRY/REPO[:TAG] [flags]"},
		examples: []string{
			"warmctl up qwen3-8b --listen 0.0.0.0:8000",
			"warmctl up /snaps/qwen3-8b --gpus 3 --id qwen-a --listen 127.0.0.1:8001",
			"warmctl up qwen3-8b --web-ui :8080    # with a page of the start, a chat and a benchmark",
			"warmctl up qwen3-8b --in-place    # in a container without Docker",
		},
		common: []string{"listen", "web-ui", "gpus", "id", "in-place", "accept-license", "tls-cert", "tls-key", "progress"},
	},
	"ps": {
		about: "List the instances serving on this host through Docker.",
		usage: []string{"[flags]"},
	},
	"down": {
		about: "Stop an instance that `warmctl ps` lists.",
		usage: []string{"ID [flags]"},
	},
	"images": {
		about:    "List the snapshots on this host, or the tags of a model in a registry.",
		usage:    []string{"[NAME|oci://REGISTRY/REPO] [flags]"},
		examples: []string{"warmctl images", "warmctl images qwen3-8b"},
	},
	"catalog": {
		about:    "List the registry's models that this host can restore.",
		usage:    []string{"[REGISTRY/NAMESPACE] [flags]"},
		examples: []string{"warmctl catalog", "warmctl catalog --all"},
		common:   []string{"all", "json"},
	},
	"push": {
		about: "Upload a snapshot to an OCI registry or a directory.",
		usage: []string{"SNAPSHOT_DIR NAME|oci://REGISTRY/REPO[:TAG]|dir:PATH [flags]"},
		examples: []string{
			"warmctl push /snaps/qwen3-8b ghcr.io/you/qwen3-8b",
			"warmctl push /snaps/qwen3-8b dir:/mnt/shared/qwen3-8b",
		},
	},
	"pull": {
		about: "Download a snapshot, or a model of Hugging Face to build one from, and print its directory.\n" +
			"`warmctl up NAME` pulls by itself.",
		usage: []string{"NAME[:TAG]|oci://REGISTRY/REPO[:TAG]|dir:PATH|hf://ORG/MODEL[@REVISION] [flags]"},
		examples: []string{
			"warmctl pull qwen3-8b",
			"warmctl pull ghcr.io/you/qwen3-8b --output /snaps/qwen3-8b",
			"warmctl pull hf://Qwen/Qwen3-8B",
		},
		common: []string{"output", "in-place", "progress"},
	},
	"mirror": {
		about: "Copy models from the registry to another one or to a directory. DESTINATION is a registry\n" +
			"namespace (oci://harbor.acme/warmctl) or a directory (/mnt/shared/warmctl).",
		usage: []string{"NAME|oci://REPO[:TAG] DESTINATION [flags]", "--catalog DESTINATION [flags]"},
		examples: []string{
			"warmctl mirror qwen3-8b /mnt/shared/warmctl",
			"warmctl mirror --catalog --all-platforms oci://harbor.acme/warmctl",
		},
		common: []string{"catalog", "all-platforms"},
	},
	"verify": {
		about: "Check a snapshot directory against its manifest.",
		usage: []string{"SNAPSHOT_DIR [flags]"},
	},
	"compress": {
		about: "Copy a snapshot with its process images and weights stored as zstd frames, for network\nstorage.",
		usage: []string{"SNAPSHOT_DIR NEW_DIR"},
	},
	"gc": {
		about: "Remove the blobs no snapshot on this host uses.",
		usage: []string{"[flags]"},
	},
	"doctor": {
		about:    "Check that this host can build and restore snapshots. It changes nothing.",
		usage:    []string{"[flags]"},
		examples: []string{"warmctl doctor", "warmctl doctor --in-place    # in a container without Docker"},
		common:   []string{"in-place"},
	},
	"ui": {
		about: "Serve the web console of this host: check it, build a model of Hugging Face into a snapshot,\n" +
			"serve snapshots, try them and manage the disk. Its buttons run these same commands, and the\n" +
			"instances it starts outlive it.",
		usage:    []string{"[flags]"},
		examples: []string{"sudo warmctl ui", "sudo warmctl ui --listen 0.0.0.0:8088 --tls-cert cert.pem --tls-key key.pem"},
		common:   []string{"listen", "tls-cert", "tls-key"},
	},
	"hardware": {
		about: "List the GPU models snapshots support and mark this host's.",
		usage: []string{"[flags]"},
	},
	"profile": {
		about:    "Inspect the profiles `warmctl build` takes.",
		usage:    []string{"list|check [flags]", "show|argv ID|FILE [flags]"},
		examples: []string{"warmctl profile list", "warmctl profile show qwen3-8b-h100-tp1"},
	},
	"agent": {
		about: "The container side of build and up (internal).",
		usage: []string{"--config FILE"},
	},
}

// helpError asks Run for a command's help.
type helpError struct{ fs *flag.FlagSet }

func (helpError) Error() string { return flag.ErrHelp.Error() }

// usageError is a command line warmctl cannot take: Run points to the
// command's help and exits with 2.
type usageError struct{ error }

func usagef(format string, args ...any) error { return usageError{fmt.Errorf(format, args...)} }

// newFlags is the flag set of a command. It prints nothing itself: Run
// prints the help and the errors.
func newFlags(name string) *flag.FlagSet {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	return fs
}

// positionals parses args and returns the positional ones, which may stand
// before, after and between the flags: `up NAME --plain-http` or
// `up --in-place NAME`. After "--" all are positional.
func positionals(fs *flag.FlagSet, args []string) ([]string, error) {
	var out []string
	for len(args) > 0 {
		if !strings.HasPrefix(args[0], "-") || args[0] == "-" {
			out, args = append(out, args[0]), args[1:]
			continue
		}
		if err := fs.Parse(args); errors.Is(err, flag.ErrHelp) {
			return nil, helpError{fs}
		} else if err != nil {
			return nil, usageError{err}
		}
		rest := fs.Args()
		if end := len(args) - len(rest) - 1; args[end] == "--" {
			return append(out, rest...), nil
		}
		args = rest
	}
	return out, nil
}

// parse is positionals for a command that takes one at most.
func parse(fs *flag.FlagSet, args []string) (string, error) {
	pos, err := positionals(fs, args)
	switch {
	case err != nil:
		return "", err
	case len(pos) > 1:
		return "", unexpected(pos[1])
	case len(pos) == 1:
		return pos[0], nil
	}
	return "", nil
}

// flagsOnly is positionals for a command that takes none.
func flagsOnly(fs *flag.FlagSet, args []string) error {
	pos, err := positionals(fs, args)
	if err == nil && len(pos) > 0 {
		err = unexpected(pos[0])
	}
	return err
}

func unexpected(arg string) error { return usagef("unexpected argument %q", arg) }

// oneOf refuses a flag's value that is not among want. An empty one is the
// default, as an unset variable of a script.
func oneOf(name, value string, want ...string) error {
	if value == "" {
		return nil
	}
	for _, w := range want {
		if value == w {
			return nil
		}
	}
	last := len(want) - 1
	return usagef("--%s %q: want %s or %s", name, value, strings.Join(want[:last], ", "), want[last])
}

// progressFlag registers --progress and returns its check, once parsed.
func progressFlag(fs *flag.FlagSet, format *string) (check func() error) {
	fs.StringVar(format, "progress", progress.Auto, "progress format: auto (transfers drawn in place on a "+
		"terminal, plain elsewhere), plain (lines only) or jsonl")
	return func() error {
		if *format == progress.Feed { // for warmctl ui, not for help
			return nil
		}
		return oneOf("progress", *format, progress.Auto, progress.Plain, progress.JSONL)
	}
}

// modeFlags, for a command that does (say, "restore"), registers --mode and --in-place, its short form, and returns
// the mode they ask for once parsed.
func modeFlags(fs *flag.FlagSet, does, usage string) func() (string, error) {
	mode := fs.String("mode", restore.ModeAuto, usage)
	inPlace := fs.Bool("in-place", false, does+" in this container, without Docker: the same as --mode in-place")
	return func() (string, error) {
		if err := oneOf("mode", *mode, restore.ModeAuto, restore.ModeHost, restore.ModeInPlace); err != nil {
			return "", err
		}
		if !*inPlace {
			return *mode, nil
		}
		if *mode == restore.ModeHost {
			return "", usagef("--in-place and --mode host contradict each other")
		}
		return restore.ModeInPlace, nil
	}
}

// printHelp writes a command's help: what it does, how to call it, examples
// and the flags, those most runs need first.
func printHelp(w io.Writer, fs *flag.FlagSet) {
	name := canonical(fs.Name())
	h := helpTexts[name]
	fmt.Fprintf(w, "%s\n\nUsage:\n", h.about)
	for _, u := range h.usage {
		fmt.Fprintf(w, "  warmctl %s %s\n", name, u)
	}
	if len(h.examples) > 0 {
		fmt.Fprint(w, "\nExamples:\n")
		for _, e := range h.examples {
			fmt.Fprintf(w, "  %s\n", e)
		}
	}
	shown := map[string]bool{}
	var common, other []*flag.Flag
	for _, n := range h.common {
		if f := fs.Lookup(n); f != nil {
			common, shown[n] = append(common, f), true
		}
	}
	fs.VisitAll(func(f *flag.Flag) {
		if !shown[f.Name] && f.Usage != compatibility && f.Name != testFlag && !slices.Contains(h.hidden, f.Name) {
			other = append(other, f)
		}
	})
	if len(common) == 0 {
		common, other = other, nil
	}
	printFlags(w, "Flags", common)
	printFlags(w, "Other flags", other)
}

func printFlags(w io.Writer, title string, flags []*flag.Flag) {
	if len(flags) == 0 {
		return
	}
	fmt.Fprintf(w, "\n%s:\n", title)
	for _, f := range flags {
		kind, usage := flag.UnquoteUsage(f)
		if f.DefValue != "" && f.DefValue != "0" && f.DefValue != "0s" && f.DefValue != "false" {
			usage += fmt.Sprintf(" (default %s)", f.DefValue)
		}
		fmt.Fprintf(w, "  %s\n", strings.TrimSpace("--"+f.Name+" "+kind))
		for _, line := range wrap(usage, 80) {
			fmt.Fprintf(w, "        %s\n", line)
		}
	}
}

// wrap breaks s at spaces into lines of at most width characters.
func wrap(s string, width int) []string {
	var out []string
	line := ""
	for _, word := range strings.Fields(s) {
		if line != "" && len(line)+1+len(word) > width {
			out, line = append(out, line), ""
		}
		line = strings.TrimSpace(line + " " + word)
	}
	return append(out, line)
}

// nearest is the command name closest to a mistyped one, or "".
func nearest(typed string) string {
	best, at := "", 3
	for _, name := range commandNames() {
		if d := distance(typed, name); d < at && d < len(name) {
			best, at = name, d
		}
	}
	return best
}

// distance is the number of single-character edits between a and b, two
// swapped neighbours counting as one.
func distance(a, b string) int {
	d := make([][]int, len(a)+1)
	for i := range d {
		d[i] = make([]int, len(b)+1)
		d[i][0] = i
	}
	for j := range d[0] {
		d[0][j] = j
	}
	for i := 1; i <= len(a); i++ {
		for j := 1; j <= len(b); j++ {
			cost := 1
			if a[i-1] == b[j-1] {
				cost = 0
			}
			d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+cost)
			if i > 1 && j > 1 && a[i-1] == b[j-2] && a[i-2] == b[j-1] {
				d[i][j] = min(d[i][j], d[i-2][j-2]+1)
			}
		}
	}
	return d[len(a)][len(b)]
}
