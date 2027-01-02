package cli

import (
	"bytes"
	"context"
	"flag"
	"io"
	"net"
	"regexp"
	"strings"
	"testing"

	"github.com/TensorRails/warmctl/v2/internal/config"
)

// The old command names still reach the commands that replaced them.
func TestAliases(t *testing.T) {
	for _, c := range []struct {
		names []string
		want  string
	}{
		{[]string{"build", "snapshot", "bake"}, "build needs a model directory, hf://ORG/MODEL or a profile"},
		{[]string{"up", "restore"}, "up needs a snapshot"},
		{[]string{"down", "stop"}, "down needs an instance id"},
	} {
		for _, name := range c.names {
			var stdout, stderr bytes.Buffer
			if code := Run(context.Background(), []string{name}, &stdout, &stderr, "test"); code != 2 ||
				!strings.Contains(stderr.String(), c.want) {
				t.Errorf("%s: exit %d, %q", name, code, stderr.String())
			}
		}
	}
}

func TestRepoName(t *testing.T) {
	for ref, want := range map[string]string{
		"oci://registry.warmctl.io/warmctl/glm53-flash:8xh100": "glm53-flash",
		"oci://localhost:5000/e2e/fake-tp2:v1":                 "fake-tp2",
		"oci://localhost:5000/fake-tp2":                        "fake-tp2",
		"oci://reg.io/a/b@sha256:0123":                         "b",
	} {
		if got := repoName(ref); got != want {
			t.Errorf("repoName(%q) = %q, want %q", ref, got, want)
		}
	}
}

func TestReference(t *testing.T) {
	cfg := config.Config{Registry: "reg.io/warmctl"}
	dir := t.TempDir()
	for arg, want := range map[string]string{
		"glm53-flash":            "oci://reg.io/warmctl/glm53-flash",
		"glm53-flash:8xh100":     "oci://reg.io/warmctl/glm53-flash:8xh100",
		"team/model":             "oci://reg.io/warmctl/team/model",
		"oci://other.io/x/y:v1":  "oci://other.io/x/y:v1",
		dir:                      "",
		"./snaps/glm":            "",
		"/var/lib/warmctl/x/glm": "",
		"ghcr.io/you/model:h100": "oci://ghcr.io/you/model:h100",
		"localhost:5000/e2e/x":   "oci://localhost:5000/e2e/x",
		"localhost/x":            "oci://localhost/x",
	} {
		if got := reference(arg, cfg); got != want {
			t.Errorf("reference(%q) = %q, want %q", arg, got, want)
		}
	}
}

func TestSources(t *testing.T) {
	cfg := config.Config{Registry: "reg.io/warmctl", Cache: "/mnt/shared/warmctl", Mirrors: []string{"oci://harbor.acme/warmctl/"}}
	got := sources("oci://reg.io/warmctl/glm53-flash:8xh100", cfg)
	want := []string{"dir:/mnt/shared/warmctl/glm53-flash:8xh100", "oci://harbor.acme/warmctl/glm53-flash:8xh100",
		"oci://reg.io/warmctl/glm53-flash:8xh100"}
	if strings.Join(got, " ") != strings.Join(want, " ") {
		t.Fatalf("sources %v", got)
	}
	if got := sources("oci://other.io/x/y", cfg); len(got) != 1 {
		t.Fatalf("a ref outside the registry has other sources: %v", got)
	}
	for arg, want := range map[string]string{"dir:/mnt/c/": "dir:/mnt/c", "/mnt/c": "dir:/mnt/c",
		"harbor.acme/warmctl": "oci://harbor.acme/warmctl", "oci://h.io/ns": "oci://h.io/ns"} {
		if got := namespace(arg); got != want {
			t.Errorf("namespace(%q) = %q, want %q", arg, got, want)
		}
	}
}

// In place the gateway opens before anything is pulled, and never on the
// restored engine's port.
func TestUpInPlaceListen(t *testing.T) {
	var stdout, stderr bytes.Buffer
	args := []string{"up", "--mode", "in-place", "--listen", "0.0.0.0:8000", "--run-dir", t.TempDir(), t.TempDir()}
	if code := Run(context.Background(), args, &stdout, &stderr, "test"); code != 1 ||
		!strings.Contains(stderr.String(), "port 8000 is the restored engine's") {
		t.Fatalf("exit %d, %q", code, stderr.String())
	}
}

// A certificate without its key, or one that does not load, stops `up`
// before the gateway opens.
func TestUpTLS(t *testing.T) {
	for args, want := range map[string]string{
		"--tls-cert /nonexistent/tls.crt":                            "--tls-cert and --tls-key go together",
		"--tls-cert /nonexistent/tls.crt --tls-key /nonexistent/key": "no such file",
	} {
		var stdout, stderr bytes.Buffer
		argv := append([]string{"up", "--mode", "in-place", "--run-dir", t.TempDir()}, strings.Fields(args)...)
		if code := Run(context.Background(), append(argv, t.TempDir()), &stdout, &stderr, "test"); code != 1 ||
			!strings.Contains(stderr.String(), want) {
			t.Errorf("%s: exit %d, %q", args, code, stderr.String())
		}
	}
}

// Flags count wherever they stand around the positional argument.
func TestParse(t *testing.T) {
	for _, args := range [][]string{
		{"name", "--plain-http", "--id", "x"},
		{"--plain-http", "name", "--id", "x"},
		{"--plain-http", "--id", "x", "name"},
	} {
		fs := flag.NewFlagSet("up", flag.ContinueOnError)
		plain := fs.Bool("plain-http", false, "")
		id := fs.String("id", "", "")
		got, err := parse(fs, args)
		if err != nil || got != "name" || !*plain || *id != "x" {
			t.Errorf("%v: %q %t %q %v", args, got, *plain, *id, err)
		}
	}
	fs := flag.NewFlagSet("up", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	if _, err := parse(fs, []string{"a", "b"}); err == nil {
		t.Error("two positional arguments accepted")
	}
}

// What warmctl cannot take is refused with exit code 2, before any work, and
// says what to do.
func TestRefusedArguments(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	dir := t.TempDir()
	for args, want := range map[string]string{
		"dcotor":                            `did you mean "doctor"?`,
		"frobnicate":                        "`warmctl help` lists the commands",
		"up x --lsten :80":                  "flag provided but not defined: -lsten",
		"up " + dir + " --canary bitwize":   `--canary "bitwize": want bitwise, tolerance, warn or off`,
		"up " + dir + " --progress yaml":    "want auto, plain or jsonl",
		"up " + dir + " --cuda-execution x": "want auto, serial, parallel or parallel-all",
		"up " + dir + " --cuda-backend x":   "want auto, driver or cli",
		"up " + dir + " --mode pod":         "want auto, host or in-place",
		"up a b":                            `unexpected argument "b"`,
		"up a --in-place --mode host":       "contradict",
		"build":                             "a model directory, hf://ORG/MODEL or a profile",
		"build a b":                         `unexpected argument "b"`,
		"build a --profile b":               "give one",
		"build qwen3-8b-h100-tp1":           "hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir /models/qwen3-8b",
		"build qwen3-8b-h100-tp1 --model-dir b -- --port 1": "up --listen",
		"build a --in-place --mode host":                    "contradict",
		"gc foo":                                            `unexpected argument "foo"`,
		"ps foo":                                            `unexpected argument "foo"`,
		"doctor extra":                                      `unexpected argument "extra"`,
		"images a b":                                        `unexpected argument "b"`,
		"images " + dir:                                     "is a directory",
		"catalog a b":                                       `unexpected argument "b"`,
		"profile":                                           "profile needs list",
		"profile list foo":                                  `unexpected argument "foo"`,
		"profile frob":                                      "unknown profile command",
		"pull":                                              "pull needs one NAME",
		"push " + dir:                                       "push needs",
		"mirror --all-platforms":                            "mirror needs",
		"compress a":                                        "compress needs",
		"build --profile a --model-dir b --output c --backend d": "want auto, criu or dmtcp",
	} {
		var stdout, stderr bytes.Buffer
		code := Run(context.Background(), strings.Fields(args), &stdout, &stderr, "test")
		if code != 2 || !strings.Contains(stderr.String(), want) || stdout.Len() > 0 {
			t.Errorf("%s: exit %d, stdout %q, stderr %q", args, code, stdout.String(), stderr.String())
		}
	}
}

func TestVersion(t *testing.T) {
	for _, arg := range []string{"version", "--version"} {
		var stdout, stderr bytes.Buffer
		if code := Run(context.Background(), []string{arg}, &stdout, &stderr, "v9"); code != 0 ||
			stdout.String() != "warmctl v9\n" {
			t.Errorf("%s: exit %d, %q", arg, code, stdout.String())
		}
	}
}

// A port in use and a missing directory stop up before Docker is needed or
// anything is pulled.
func TestUpChecksFirst(t *testing.T) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	busy := l.Addr().String()
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"--mode", "host", "--listen", busy, "some-model"}, "--listen " + busy + ": the address is in use"},
		{[]string{"--in-place", "--run-dir", t.TempDir(), "--listen", busy, t.TempDir()}, "the address is in use"},
		{[]string{"./nosuch"}, "./nosuch"},
	} {
		var stdout, stderr bytes.Buffer
		if code := Run(context.Background(), append([]string{"up"}, c.args...), &stdout, &stderr, "test"); code != 1 ||
			!strings.Contains(stderr.String(), c.want) {
			t.Errorf("up %v: exit %d, %q", c.args, code, stderr.String())
		}
	}
}

// The flag of profile works after its command too, and "--" ends the flags.
func TestPositionals(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if code := Run(context.Background(), []string{"profile", "list", "--dir", "/nosuch"}, &stdout, &stderr,
		"test"); code != 1 || !strings.Contains(stderr.String(), "--dir: stat /nosuch") {
		t.Errorf("exit %d, %q", code, stderr.String())
	}
	fs := newFlags("up")
	x := fs.Bool("x", false, "")
	got, err := positionals(fs, []string{"a", "--x", "b", "--", "--c"})
	if err != nil || !*x || strings.Join(got, " ") != "a b --c" {
		t.Errorf("%v %v %v", got, *x, err)
	}
}

func TestImagesEmpty(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := Run(context.Background(), []string{"images", "--state-dir", t.TempDir()}, &stdout, &stderr, "test")
	if code != 0 || stdout.Len() > 0 || !strings.Contains(stderr.String(), "warmctl catalog") {
		t.Errorf("exit %d, %q, %q", code, stdout.String(), stderr.String())
	}
}

// The page of --web-ui is there before anything that can fail, and tells of
// the failure; its address is checked like --listen's.
func TestWebUI(t *testing.T) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	up := func(web string) (string, string) {
		var stdout, stderr bytes.Buffer
		args := []string{"up", "--mode", "in-place", "--listen", "0.0.0.0:8000", "--run-dir", t.TempDir(), "--web-ui", web, t.TempDir()}
		if code := Run(context.Background(), args, &stdout, &stderr, "test"); code != 1 {
			t.Errorf("exit %d", code)
		}
		return stdout.String(), stderr.String()
	}
	if _, got := up(l.Addr().String()); !strings.Contains(got, "--web-ui "+l.Addr().String()+": the address is in use") {
		t.Errorf("a taken address: %s", got)
	}
	log, rest := up("127.0.0.1:0")
	if !strings.Contains(log, "web ui on http://127.0.0.1:") || strings.Contains(rest, "token") ||
		!strings.Contains(rest, "port 8000 is the restored engine's") {
		t.Errorf("on the loopback: %s%s", log, rest)
	}
	// The log never has the token.
	log, rest = up(":0")
	token := regexp.MustCompile(`(?m)^web ui: http://HOST:\d+/#token=(\w{26,})\ntoken:  (\w+)$`).FindStringSubmatch(rest)
	if token == nil || token[1] != token[2] || !strings.Contains(log, "web ui on http://HOST:") || strings.Contains(log, token[1]) {
		t.Errorf("on every address: %s%s", log, rest)
	}
	if _, again := up(":0"); token != nil && strings.Contains(again, token[1]) {
		t.Error("the next up has the same token")
	}
}
