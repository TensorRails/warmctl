package ui

import (
	"errors"
	"fmt"
	"net/http"
	"path/filepath"
	"slices"
	"strings"
	"unicode"

	"github.com/TensorRails/warmctl/v2/internal/hf"
)

// Request is what a form of the page asks to run.
type Request struct {
	// Kind is the warmctl command.
	Kind string `json:"kind"`
	// Source is a snapshot or a model: a directory, a NAME, a reference.
	Source string `json:"source"`
	// To is where push, mirror and compress write, and build's --push.
	To            string `json:"to"`
	ID            string `json:"id"`
	GPUs          string `json:"gpus"`
	Listen        string `json:"listen"`
	Output        string `json:"output"`
	VLLM          string `json:"vllm"`
	AcceptLicense bool   `json:"accept_license"`
	NoVerify      bool   `json:"no_verify"`
	Compress      bool   `json:"compress"`
	PlainHTTP     bool   `json:"plain_http"`
	AllPlatforms  bool   `json:"all_platforms"`
}

// argv collects a command line: values that could be read as flags are
// refused, for the commands take flags anywhere.
type argv struct {
	out  []string
	errs []error
}

func (a *argv) value(what, v string, required bool) string {
	v = strings.TrimSpace(v)
	switch {
	case v == "" && required:
		a.errs = append(a.errs, fmt.Errorf("%s is missing", what))
	case strings.HasPrefix(v, "-"), strings.ContainsFunc(v, unicode.IsControl):
		a.errs = append(a.errs, fmt.Errorf("%s: %q is not one", what, v))
	}
	return v
}

func (a *argv) arg(what, v string) { a.out = append(a.out, a.value(what, v, true)) }

func (a *argv) flag(name, v string) {
	if v = a.value("--"+name, v, false); v != "" {
		a.out = append(a.out, "--"+name, v)
	}
}

func (a *argv) set(name string, on bool) {
	if on {
		a.out = append(a.out, "--"+name)
	}
}

// Args is the warmctl command line of a request; state and docker are ""
// for the defaults.
func (r Request) Args(state, docker string) ([]string, error) {
	a := &argv{out: []string{r.Kind}}
	switch r.Kind {
	case "up":
		a.arg("the snapshot", r.Source)
		a.flag("id", r.ID)
		a.flag("gpus", r.GPUs)
		a.flag("listen", r.Listen)
		a.set("accept-license", r.AcceptLicense)
		a.set("no-verify", r.NoVerify)
	case "build":
		a.arg("the model", r.Source)
		a.flag("output", r.Output)
		a.flag("gpus", r.GPUs)
		a.set("compress", r.Compress)
		a.flag("push", r.To)
	case "pull":
		a.arg("what to pull", r.Source)
	case "push", "mirror", "compress":
		a.arg("the source", r.Source)
		a.arg("the destination", r.To)
		a.set("all-platforms", r.Kind == "mirror" && r.AllPlatforms)
	case "verify":
		a.arg("the snapshot", r.Source)
		a.set("deep", true)
	case "down":
		a.arg("the instance", r.ID)
	case "gc":
	default:
		return nil, fmt.Errorf("the console does not run %q", r.Kind)
	}
	a.set("plain-http", r.PlainHTTP && slices.Contains([]string{"up", "build", "pull", "push", "mirror"}, r.Kind))
	if slices.Contains([]string{"up", "build", "pull", "down", "gc", "compress"}, r.Kind) {
		a.flag("state-dir", state)
	}
	if slices.Contains([]string{"up", "build", "pull", "down"}, r.Kind) {
		a.flag("docker", docker)
	}
	if r.Kind == "build" {
		words, err := split(r.VLLM)
		if err != nil {
			return nil, err
		}
		if len(words) > 0 {
			a.out = append(append(a.out, "--"), words...)
		}
	}
	return a.out, errors.Join(a.errs...)
}

// split reads words as a shell does, quotes included and nothing expanded.
func split(s string) ([]string, error) {
	var out []string
	var word strings.Builder
	open, quote, escaped := false, rune(0), false
	for _, c := range s {
		switch {
		case escaped:
			word.WriteRune(c)
			escaped = false
		case c == '\\' && quote != '\'':
			escaped, open = true, true
		case quote != 0 && c == quote:
			quote = 0
		case quote != 0:
			word.WriteRune(c)
		case c == '\'' || c == '"':
			quote, open = c, true
		case unicode.IsSpace(c):
			if open {
				out = append(out, word.String())
				word.Reset()
				open = false
			}
		default:
			word.WriteRune(c)
			open = true
		}
	}
	if quote != 0 || escaped {
		return nil, fmt.Errorf("vLLM flags: %q ends inside a quote", s)
	}
	if open {
		out = append(out, word.String())
	}
	return out, nil
}

// Shell writes a command line for a shell.
func Shell(args []string) string {
	out := make([]string, len(args))
	for i, a := range args {
		if a == "" || strings.ContainsFunc(a, func(c rune) bool {
			return !unicode.IsLetter(c) && !unicode.IsDigit(c) && !strings.ContainsRune("-_./:@,=+%", c)
		}) {
			a = "'" + strings.ReplaceAll(a, "'", `'\''`) + "'"
		}
		out[i] = a
	}
	return strings.Join(out, " ")
}

// fill completes a request as the page shows it: a free port, an id no
// instance has, a directory for the output.
func (s *Server) fill(r *http.Request, in *Request) error {
	switch in.Kind {
	case "up":
		taken, err := s.taken(r.Context())
		if err != nil {
			return err
		}
		if in.ID = strings.TrimSpace(in.ID); in.ID == "" {
			in.ID = taken.freeID(nameOf(in.Source))
		}
		if in.Listen = strings.TrimSpace(in.Listen); in.Listen == "" {
			in.Listen = taken.freeListen()
		}
	case "build":
		name := strings.TrimSpace(in.Output)
		if name == "" {
			name = nameOf(in.Source)
		}
		if !strings.Contains(name, "/") {
			name = filepath.Join(s.o.State, "snapshots", name)
		}
		in.Output = name
		if strings.HasSuffix(in.To, "/") {
			in.To += filepath.Base(name)
		}
	case "push":
		if strings.HasSuffix(in.To, "/") {
			in.To += nameOf(in.ID)
		}
	}
	return nil
}

// nameOf is the last element of a path or a reference, without its tag.
func nameOf(source string) string {
	source = strings.TrimSpace(source)
	if hf.IsRef(source) {
		source, _, _ = strings.Cut(source, "@")
	}
	base := filepath.Base(source)
	if i := strings.IndexAny(base, ":@"); i > 0 {
		base = base[:i]
	}
	name := strings.Trim(strings.Map(func(c rune) rune {
		if c < 128 && (unicode.IsLetter(c) || unicode.IsDigit(c) || strings.ContainsRune("._-", c)) {
			return unicode.ToLower(c)
		}
		return '-'
	}, base), "._-")
	return name[:min(len(name), 48)]
}

// prepared reads a request and makes its command line.
func (s *Server) prepared(r *http.Request) (Request, []string, error) {
	var in Request
	if err := readJSON(r, &in); err != nil {
		return in, nil, err
	}
	if err := s.fill(r, &in); err != nil {
		return in, nil, err
	}
	state := s.o.State
	if state == defaultState {
		state = ""
	}
	args, err := in.Args(state, s.o.Docker)
	if err != nil {
		return in, nil, refuse(http.StatusBadRequest, "%v", err)
	}
	return in, args, nil
}

// defaultState is left out of the command lines; cli.DefaultState.
const defaultState = "/var/lib/warmctl"

// command is the command line a form would run, as the page shows it.
func (s *Server) command(w http.ResponseWriter, r *http.Request) error {
	_, args, err := s.prepared(r)
	if err != nil {
		return writeJSON(w, map[string]string{"error": err.Error()})
	}
	return writeJSON(w, map[string]string{"command": "warmctl " + Shell(args)})
}

func (s *Server) startJob(w http.ResponseWriter, r *http.Request) error {
	in, args, err := s.prepared(r)
	if err != nil {
		return err
	}
	if in.Kind == "down" {
		return refuse(http.StatusBadRequest, "instances are stopped with /api/instances/ID/stop")
	}
	if in.Kind == "gc" {
		// A pull in flight has put blobs in the store that no snapshot names yet.
		if busy := s.jobs.writing(); busy != "" {
			return refuse(http.StatusConflict, "%s is still writing to the store: run gc after it", busy)
		}
	}
	j, err := s.jobs.start(in, args, s.jobEnv())
	if err != nil {
		return err
	}
	return writeJSON(w, j.view())
}

// jobEnv adds the Hub's token typed into the console; it goes into no
// command line, file or log.
func (s *Server) jobEnv() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.hfFrom != "console" {
		return nil
	}
	return []string{"HF_TOKEN=" + s.hfToken}
}
