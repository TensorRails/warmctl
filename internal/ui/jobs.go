package ui

import (
	"bufio"
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/progress"
)

const (
	keepJobs   = 50                     // finished ones, newest first
	pollEvery  = 250 * time.Millisecond // how often a log is looked at
	tailBytes  = 256 << 10              // of a log a page gets when it opens
	errorLines = 6                      // of a failed command's error
	staleTask  = 5 * time.Second        // a task that stopped reporting is over
)

// The states of a job.
const (
	running  = "running"
	done     = "done"
	failed   = "failed"
	canceled = "canceled"
)

// record is <id>.json: what of a job survives the console.
type record struct {
	ID      string    `json:"id"`
	Kind    string    `json:"kind"`
	Title   string    `json:"title"`
	Command string    `json:"command"`
	Request Request   `json:"request"`
	PID     int       `json:"pid"`
	Ticks   uint64    `json:"start_ticks"` // of PID: tells it from a later process
	Started time.Time `json:"started"`
	Ended   time.Time `json:"ended"`
	State   string    `json:"state"`
	Error   string    `json:"error,omitempty"`
	// Canceled is when the console was last asked to stop it.
	Canceled time.Time `json:"canceled"`
}

// Task is a transfer of a job.
type Task struct {
	Text  string `json:"text"`
	Done  int64  `json:"done"`
	Total int64  `json:"total"`
	at    time.Time
}

// View is a job as the page sees it.
type View struct {
	record
	Stages []string `json:"stages"`
	// Stage is the index in Stages; len(Stages) when the job did them all.
	Stage int `json:"stage"`
	// Begins are the seconds into the command at which its stages began, as
	// many as it got to.
	Begins []float64 `json:"begins"`
	Task   *Task     `json:"task"`
	// Serving is the address an up job answers on, "" until it does.
	Serving string  `json:"serving"`
	Seconds float64 `json:"seconds"`
	// Result is the directory that pull and build made.
	Result string `json:"result"`
}

// job is a warmctl command the console started, or found still running.
type job struct {
	mu sync.Mutex
	record
	stage   int
	begins  []float64 // of the stages after the first
	task    *Task
	serving string
	readyIn float64
	result  string
	last    string // the last line that is not JSON
	well    bool   // it wrote its lastWords

	log  string
	over chan struct{} // closed when it ended
}

// stages of the kinds that have them, and the words of a log line that begin
// each. The words are those of restore.Run and snapshot.Run.
var stages = map[string][]struct{ name, begins string }{
	"up": {
		{"Prepare", ""}, {"Processes", "receiver "}, {"CUDA", "trees installed"}, {"Weights", "CUDA restored"},
		{"Canary", "weights reloaded"}, {"Serve", "serving "},
	},
	"build": {
		{"Model", ""}, {"Launch vLLM", "profile "}, {"Warmup", "engine ready"}, {"Export weights", "canary recorded"},
		{"CUDA + CRIU", "weights exported"}, {"Publish", "trees archived"}, {"Push", "pushing to"},
	},
}

func stageNames(r Request) []string {
	var out []string
	for _, s := range stages[r.Kind] {
		if s.name != "Push" || r.To != "" {
			out = append(out, s.name)
		}
	}
	return out
}

func (j *job) view() View {
	j.mu.Lock()
	defer j.mu.Unlock()
	v := View{record: j.record, Stages: stageNames(j.Request), Stage: j.stage, Serving: j.serving, Result: j.result}
	v.Stages, v.Begins = orEmpty(v.Stages), append([]float64{0}, j.begins...)
	end := j.Ended
	if j.State == running {
		end = time.Now()
		if j.task != nil && time.Since(j.task.at) < staleTask {
			t := *j.task
			v.Task = &t
		}
	}
	if v.Seconds = end.Sub(j.Started).Seconds(); j.readyIn > 0 {
		v.Seconds = j.readyIn
	}
	if j.State == done {
		v.Stage = len(v.Stages)
	}
	return v
}

// read takes one line of the log and returns the text to show, "" for none.
func (j *job) read(line string) string {
	return j.take(parseLine(line))
}

// take is read for a line that is parsed.
func (j *job) take(text string, e progress.Event) string {
	j.mu.Lock()
	defer j.mu.Unlock()
	if e.Task {
		j.task = &Task{Text: e.Event, Done: e.Done, Total: e.Total, at: time.Now()}
		return ""
	}
	// The one line of a stage that is not an event, with its time in words.
	if s, ok := strings.CutPrefix(text, "serving started "); ok && j.Kind == "up" {
		_, _ = fmt.Sscanf(s, "%fs", &j.readyIn)
		e.Seconds = j.readyIn
	}
	for i, s := range stages[j.Kind] {
		if i > j.stage && strings.HasPrefix(text, s.begins) {
			for len(j.begins) < i { // one that was skipped took no time
				j.begins = append(j.begins, e.Seconds)
			}
			j.stage, j.task = i, nil
		}
	}
	if i := strings.LastIndex(text, " on "); i > 0 && j.Kind == "up" && strings.HasPrefix(text, "serving ") {
		j.serving = text[i+len(" on "):]
	}
	if e.Event == "" && strings.TrimSpace(text) != "" {
		j.last = text
	}
	j.well = j.well || strings.HasPrefix(text, lastWords[j.Kind])
	return text
}

// parseLine reads a line of the feed format, or any other as it is.
func parseLine(line string) (string, progress.Event) {
	var e progress.Event
	if strings.HasPrefix(line, "{") && json.Unmarshal([]byte(line), &e) == nil && e.Event != "" {
		return e.Event, e
	}
	return line, progress.Event{}
}

// jobs are the commands of this console and of those before it.
type jobs struct {
	dir     string
	program string
	mu      sync.Mutex
	list    []*job // newest first
}

func newJobs(dir, program string) *jobs { return &jobs{dir: dir, program: program} }

func (js *jobs) all() []*job {
	js.mu.Lock()
	defer js.mu.Unlock()
	return slices.Clone(js.list)
}

func (js *jobs) views() []View {
	out := []View{}
	for _, j := range js.all() {
		out = append(out, j.view())
	}
	return out
}

func (js *jobs) get(id string) (*job, error) {
	for _, j := range js.all() {
		if j.ID == id {
			return j, nil
		}
	}
	return nil, refuse(http.StatusNotFound, "no job %q", id)
}

// load picks up the jobs on disk: one whose process is still there goes on
// being followed.
func (js *jobs) load() error {
	files, err := filepath.Glob(filepath.Join(js.dir, "*.json"))
	if err != nil {
		return err
	}
	for _, name := range files {
		var r record
		raw, err := os.ReadFile(name)
		if err != nil || json.Unmarshal(raw, &r) != nil || r.ID+".json" != filepath.Base(name) {
			continue
		}
		j := js.open(r)
		js.list = append(js.list, j)
		if r.State == running {
			go js.follow(j, func() (bool, error) { return !alive(r.PID, r.Ticks), errNotOurs })
		} else {
			j.replay()
		}
	}
	slices.SortFunc(js.list, func(a, b *job) int { return b.Started.Compare(a.Started) })
	js.prune()
	return nil
}

func (js *jobs) open(r record) *job {
	j := &job{record: r, log: filepath.Join(js.dir, r.ID+".log"), over: make(chan struct{})}
	if r.State != running {
		close(j.over)
	}
	return j
}

// progressKinds are the commands that take --progress.
var progressKinds = []string{"up", "build", "pull", "push", "mirror", "verify"}

// start runs a command in a session of its own, its output in a file:
// neither the console's end nor its terminal's stops it.
func (js *jobs) start(in Request, args, env []string) (*job, error) {
	random := make([]byte, 3)
	if _, err := rand.Read(random); err != nil {
		return nil, err
	}
	now := time.Now()
	j := js.open(record{ID: now.UTC().Format("20060102-150405-") + hex.EncodeToString(random), Kind: in.Kind,
		Title: title(in), Command: "warmctl " + Shell(args), Request: in, Started: now, State: running})
	out, err := os.OpenFile(j.log, os.O_CREATE|os.O_EXCL|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	if slices.Contains(progressKinds, in.Kind) {
		args = append([]string{args[0], "--progress", progress.Feed}, args[1:]...)
	}
	cmd := exec.Command(js.program, args...)
	cmd.Stdout, cmd.Stderr, cmd.Env = out, out, append(os.Environ(), env...)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	if err := cmd.Start(); err != nil {
		_ = os.Remove(j.log)
		return nil, err
	}
	j.PID, j.Ticks = cmd.Process.Pid, startTicks(cmd.Process.Pid)
	if err := js.save(j); err != nil {
		_ = cmd.Process.Signal(syscall.SIGTERM)
		go func() { _ = cmd.Wait() }()
		return nil, err
	}
	js.mu.Lock()
	js.list = append([]*job{j}, js.list...)
	js.mu.Unlock()
	exit := make(chan error, 1)
	go func() { exit <- cmd.Wait() }()
	go js.follow(j, func() (bool, error) {
		select {
		case err := <-exit:
			return true, err
		default:
			return false, nil
		}
	})
	return j, nil
}

func title(in Request) string {
	switch in.Kind {
	case "up", "down":
		return in.ID
	case "build":
		return filepath.Base(in.Output)
	case "gc":
		return "blob store"
	}
	if filepath.IsAbs(in.Source) {
		return filepath.Base(in.Source)
	}
	return strings.TrimSpace(in.Source)
}

// follow reads the job's log until ended says that its process is gone, and
// records how it ended.
func (js *jobs) follow(j *job, ended func() (bool, error)) {
	t := tail{name: j.log}
	for {
		over, err := ended()
		for _, line := range t.lines(over) {
			j.read(line)
		}
		if over {
			js.end(j, err)
			return
		}
		time.Sleep(pollEvery)
	}
}

// replay reads the log of a job that is over.
func (j *job) replay() {
	t := tail{name: j.log}
	for _, line := range t.lines(true) {
		j.read(line)
	}
}

// errNotOurs stands for the exit code of a process an earlier console
// started: only its parent gets it.
var errNotOurs = errors.New("it ended without a word")

// lastWords is what the long commands write once their work is done; build
// pushes after them.
var lastWords = map[string]string{"up": "up completed", "build": "snapshot completed"}

// end records how a job ended: by its exit code, or for a process that was
// not this console's child by what it wrote last.
func (js *jobs) end(j *job, err error) {
	j.mu.Lock()
	bad := ""
	if err != nil {
		bad = j.failure()
	}
	if bad == "" && errors.Is(err, errNotOurs) && j.well {
		err = nil
	}
	if j.State = done; err != nil {
		if j.State, j.Error = failed, bad; bad == "" {
			j.Error = err.Error()
		}
	}
	if !j.Canceled.IsZero() {
		j.State, j.Error = canceled, ""
	}
	if j.Ended = time.Now(); j.State == done {
		j.result = j.made()
	}
	j.mu.Unlock()
	_ = js.save(j)
	close(j.over)
	js.mu.Lock()
	js.prune()
	js.mu.Unlock()
}

// failure is the error that report (internal/cli) ends a failed command
// with, cut after a few lines: a push names every blob it could not send.
func (j *job) failure() string {
	raw, err := readEnd(j.log, 1<<20)
	if err != nil {
		return ""
	}
	text := string(raw)
	i := strings.LastIndex("\n"+text, "\nerror: ")
	if i < 0 {
		return ""
	}
	lines := strings.Split(strings.TrimSpace(strings.TrimPrefix(text[i:], "error: ")), "\n")
	if more := len(lines) - errorLines; more > 1 {
		lines = append(lines[:errorLines], fmt.Sprintf("… %d more lines in the log", more))
	}
	return strings.Join(lines, "\n")
}

// made is the directory that a job left.
func (j *job) made() string {
	switch j.Kind {
	case "build":
		return j.Request.Output
	case "compress":
		return j.Request.To
	case "pull":
		if last := strings.TrimSpace(j.last); filepath.IsAbs(last) {
			return last
		}
	}
	return ""
}

func (js *jobs) save(j *job) error {
	j.mu.Lock()
	raw, err := json.MarshalIndent(j.record, "", "  ")
	j.mu.Unlock()
	if err != nil {
		return err
	}
	name := filepath.Join(js.dir, j.ID+".json")
	if err := os.WriteFile(name+".new", raw, 0o600); err != nil {
		return err
	}
	return os.Rename(name+".new", name)
}

// prune forgets the oldest finished jobs; js.mu is held.
func (js *jobs) prune() {
	finished := 0
	js.list = slices.DeleteFunc(js.list, func(j *job) bool {
		if j.active() {
			return false
		}
		if finished++; finished <= keepJobs {
			return false
		}
		js.remove(j)
		return true
	})
}

func (js *jobs) remove(j *job) {
	_ = os.Remove(filepath.Join(js.dir, j.ID+".json"))
	_ = os.Remove(j.log)
}

func (j *job) active() bool {
	j.mu.Lock()
	defer j.mu.Unlock()
	return j.State == running
}

// using names the running job that has dir, "" for none.
func (js *jobs) using(dir string) string {
	for _, j := range js.all() {
		if j.active() && dir != "" && slices.Contains([]string{j.Request.Source, j.Request.Output, j.Request.To}, dir) {
			return j.Kind + " " + j.Title
		}
	}
	return ""
}

// writing names a running job that may add blobs to the store, "" for none.
func (js *jobs) writing() string {
	for _, j := range js.all() {
		v := j.view()
		if v.State == running && (v.Kind == "pull" || v.Kind == "build" || v.Kind == "up" && v.Serving == "") {
			return v.Kind + " " + v.Title
		}
	}
	return ""
}

// cancel asks the command to stop, as Ctrl-C does: up drains its requests,
// a pull keeps its pieces, a build removes its container. Asked again, it
// is the second Ctrl-C.
func (j *job) cancel() error {
	j.mu.Lock()
	defer j.mu.Unlock()
	if j.State != running || !alive(j.PID, j.Ticks) {
		return refuse(http.StatusConflict, "%s %s is over", j.Kind, j.Title)
	}
	j.Canceled = time.Now()
	return syscall.Kill(j.PID, syscall.SIGTERM)
}

func (s *Server) cancelJob(w http.ResponseWriter, r *http.Request) error {
	j, err := s.jobs.get(r.PathValue("id"))
	if err == nil {
		err = j.cancel()
	}
	if err != nil {
		return err
	}
	_ = s.jobs.save(j)
	return writeJSON(w, j.view())
}

// dismissJob forgets a job that is over, its log too.
func (s *Server) dismissJob(w http.ResponseWriter, r *http.Request) error {
	j, err := s.jobs.get(r.PathValue("id"))
	if err != nil {
		return err
	}
	if j.active() {
		return refuse(http.StatusConflict, "%s %s is running", j.Kind, j.Title)
	}
	s.jobs.mu.Lock()
	defer s.jobs.mu.Unlock()
	s.jobs.list = slices.DeleteFunc(s.jobs.list, func(o *job) bool { return o == j })
	s.jobs.remove(j)
	return writeJSON(w, map[string]bool{"ok": true})
}

// jobEvents streams a job: its log lines, then how it ended.
func (s *Server) jobEvents(w http.ResponseWriter, r *http.Request) error {
	j, err := s.jobs.get(r.PathValue("id"))
	if err != nil {
		return err
	}
	send := events(w)
	t := tail{name: j.log, last: tailBytes}
	for {
		over := !j.active()
		var shown []string
		for _, line := range t.lines(over) {
			if text, e := parseLine(line); !e.Task {
				shown = append(shown, stamp(e)+text)
			}
		}
		if len(shown) > 0 {
			send("log", shown)
		}
		if over {
			send("end", j.view())
			return nil
		}
		select {
		case <-r.Context().Done():
			return nil
		case <-time.After(pollEvery):
		}
	}
}

func stamp(e progress.Event) string {
	if e.Event == "" {
		return ""
	}
	return fmt.Sprintf("[%7.1fs] ", e.Seconds)
}

// events starts a stream of server-sent events.
func events(w http.ResponseWriter) (send func(event string, v any)) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("X-Accel-Buffering", "no")
	flush := http.NewResponseController(w)
	_ = flush.Flush()
	return func(event string, v any) {
		raw, err := json.Marshal(v)
		if err != nil {
			return
		}
		fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event, raw)
		_ = flush.Flush()
	}
}

// tail reads the lines a file grows by.
type tail struct {
	name string
	last int64 // start that many bytes before the end; 0 is at the start
	at   int64
	rest []byte
}

// lines are those since the last call; a line without an end yet waits for
// it, unless all asks for it.
func (t *tail) lines(all bool) []string {
	f, err := os.Open(t.name)
	if err != nil {
		return nil
	}
	defer f.Close()
	if t.last > 0 {
		if info, err := f.Stat(); err == nil && info.Size() > t.last {
			t.at = info.Size() - t.last
			br := bufio.NewReader(io.NewSectionReader(f, t.at, t.last))
			cut, _ := br.ReadString('\n') // most likely half a line
			t.at += int64(len(cut))
		}
		t.last = 0
	}
	if _, err := f.Seek(t.at, io.SeekStart); err != nil {
		return nil
	}
	raw, _ := io.ReadAll(io.LimitReader(f, 64<<20))
	t.at += int64(len(raw))
	raw = append(t.rest, raw...)
	end := bytes.LastIndexByte(raw, '\n') + 1
	if all {
		end = len(raw)
	}
	t.rest = bytes.Clone(raw[end:])
	if end == 0 {
		return nil
	}
	return strings.Split(strings.TrimSuffix(string(raw[:end]), "\n"), "\n")
}

// readEnd reads at most the last n bytes of a file.
func readEnd(name string, n int64) ([]byte, error) {
	f, err := os.Open(name)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if info.IsDir() {
		return nil, fs.ErrInvalid
	}
	return io.ReadAll(io.NewSectionReader(f, max(0, info.Size()-n), n))
}

// alive is whether pid is still the process that had these start ticks.
func alive(pid int, ticks uint64) bool {
	return pid > 0 && syscall.Kill(pid, 0) == nil && startTicks(pid) == ticks
}

// startTicks is when a process started, in clock ticks since boot; 0 where
// /proc does not say. A zombie has ended.
func startTicks(pid int) uint64 {
	raw, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
	if err != nil {
		return 0
	}
	// The name, in parentheses, may hold anything.
	fields := strings.Fields(string(raw[bytes.LastIndexByte(raw, ')')+1:]))
	if len(fields) < 20 || fields[0] == "Z" {
		return 0
	}
	var n uint64
	_, _ = fmt.Sscan(fields[19], &n)
	return n
}
