package progress

import (
	"bytes"
	"encoding/json"
	"os"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// screen is as much of a terminal as Log draws on: text wraps at cols, the
// cursor moves up, and the screen is cleared from it.
type screen struct {
	mu       sync.Mutex
	cols     int
	rows     [][]rune
	row, col int
}

var escape = regexp.MustCompile(`^\x1b\[(\d*)([AJ])`)

func (s *screen) Write(b []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	for in := string(b); in != ""; {
		if m := escape.FindStringSubmatch(in); m != nil {
			if n, _ := strconv.Atoi(m[1]); m[2] == "A" {
				s.row = max(s.row-n, 0)
			} else {
				s.rows = s.rows[:min(s.row, len(s.rows))]
			}
			in = in[len(m[0]):]
			continue
		}
		r := []rune(in)[0]
		in = in[len(string(r)):]
		switch r {
		case '\r':
			s.col = 0
		case '\n':
			s.row, s.col = s.row+1, 0
		default:
			if s.col == s.cols {
				s.row, s.col = s.row+1, 0
			}
			for len(s.rows) <= s.row {
				s.rows = append(s.rows, nil)
			}
			s.rows[s.row] = append(s.rows[s.row][:s.col], r)
			s.col++
		}
	}
	return len(b), nil
}

func (s *screen) lines() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	var out []string
	for _, r := range s.rows {
		out = append(out, regexp.MustCompile(`^\[ *[\d.]+s\] `).ReplaceAllString(string(r), ""))
	}
	return out
}

func (s *screen) want(t *testing.T, lines ...string) {
	t.Helper()
	if got := s.lines(); strings.Join(got, "\n") != strings.Join(lines, "\n") {
		t.Fatalf("screen:\n%s\nwant:\n%s", strings.Join(got, "\n"), strings.Join(lines, "\n"))
	}
}

// onScreen is a log drawing on a screen, redrawn only by the calls made to it.
func onScreen(t *testing.T, cols, rows int) (*Log, *screen, *bool) {
	t.Helper()
	s, ours := &screen{cols: cols}, true
	p := New(s, Plain)
	p.poll = time.Hour
	p.term = &terminal{full: "#", empty: "-", size: func() (int, int) { return s.cols, rows },
		ours: func() bool { return ours }}
	return p, s, &ours
}

func text(s string) func() Status { return func() Status { return Status{Text: s} } }

// Events stay above the tasks, which are drawn over in place and leave
// nothing behind.
func TestDraw(t *testing.T) {
	p, s, _ := onScreen(t, 100, 24)
	done := int64(1)
	stopA := p.Track(func() Status { return Status{Text: "pulled", Done: done, Total: 4} })
	stopB := p.Track(text("unpacked"))
	p.Printf("first")
	s.want(t, "first", "#####---------------  25%  pulled", "unpacked")
	done = 4
	p.Marker("serving started")
	s.want(t, "first", "serving started", "#################### 100%  pulled", "unpacked")
	stopA()
	s.want(t, "first", "serving started", "unpacked")
	stopA()
	stopB()
	p.Printf("last")
	s.want(t, "first", "serving started", "last")
}

// A long line is cut, never wrapped, and a terminal made narrower has the
// wrapped rest cleared too.
func TestDrawNarrow(t *testing.T) {
	p, s, _ := onScreen(t, 60, 3)
	defer p.Track(text(strings.Repeat("x", 200)))()
	p.Printf("one")
	s.want(t, "one", strings.Repeat("x", 59-len("[    0.0s] ")))
	for range 3 {
		defer p.Track(text("more"))()
	}
	p.Printf("two")
	if n := len(s.lines()); n != 4 {
		t.Fatalf("%d lines on a terminal of 3 rows: %q", n, s.lines())
	}
	if got, want := eraser([]int{59, 10}, 30), "\r\x1b[3A\x1b[J"; got != want {
		t.Fatalf("eraser %q, want %q", got, want)
	}
}

// In the background of a shell, and once closed or told to keep to lines, a
// log draws nothing.
func TestDrawStops(t *testing.T) {
	p, s, ours := onScreen(t, 100, 24)
	defer p.Track(text("busy"))()
	*ours = false
	p.Printf("background")
	s.want(t, "background")
	*ours = true
	p.Printf("foreground")
	s.want(t, "background", "foreground", "busy")
	p.Close()
	s.want(t, "background", "foreground")
	p.Printf("error")
	s.want(t, "background", "foreground", "error")

	p, s, _ = onScreen(t, 100, 24)
	p.Lines()
	defer p.Track(text("busy"))()
	p.Printf("engine")
	s.want(t, "engine")
}

// Without a terminal a task gets a line when it is due and one as soon as
// its phase changes, and no escape codes.
func TestReport(t *testing.T) {
	var out bytes.Buffer
	p := New(&out, Auto)
	p.poll = time.Hour
	s := Status{Phase: "downloading", Text: "downloaded", Total: 2, Done: 1}
	defer p.Track(func() Status { return s })()
	start := p.tasks[0].started
	var at []int
	for sec := 1; sec <= 120; sec++ {
		if sec == 100 {
			s.Phase, s.Text = "unpacking", "unpacked"
		}
		before := out.Len()
		p.mu.Lock()
		p.report(start.Add(time.Duration(sec) * time.Second))
		p.mu.Unlock()
		if out.Len() > before {
			at = append(at, sec)
		}
	}
	want := []int{5, 10, 15, 20, 25, 30, 60, 90, 100}
	if len(at) != len(want) {
		t.Fatalf("lines at %v, want %v", at, want)
	}
	for i := range at {
		if at[i] != want[i] {
			t.Fatalf("lines at %v, want %v", at, want)
		}
	}
	if got := out.String(); strings.Contains(got, "\x1b") || !strings.HasSuffix(got, "s] unpacked\n") {
		t.Fatalf("output %q", got)
	}
}

func TestJSONL(t *testing.T) {
	var out bytes.Buffer
	p := New(&out, JSONL)
	p.Printf("a %d", 1)
	var v struct {
		Seconds *float64
		Event   string
	}
	if err := json.Unmarshal(out.Bytes(), &v); err != nil || v.Seconds == nil || v.Event != "a 1" {
		t.Fatalf("%s: %v", out.Bytes(), err)
	}
}

// Tasks come and go while events are logged (run with -race).
func TestConcurrent(t *testing.T) {
	s := &screen{cols: 80}
	p := New(s, Plain)
	p.poll = time.Millisecond
	p.term = &terminal{full: "#", empty: "-", size: func() (int, int) { return 80, 24 }, ours: func() bool { return true }}
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			for range 20 {
				stop := p.Track(text("task"))
				p.Printf("event")
				stop()
			}
		})
	}
	wg.Wait()
	if got := s.lines(); len(got) != 160 {
		t.Fatalf("%d lines, want 160 events: %q", len(got), got)
	}
}

func TestOpenTerminal(t *testing.T) {
	t.Setenv("TERM", "xterm")
	f, err := os.Create(t.TempDir() + "/log")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if openTerminal(f) != nil || openTerminal(&bytes.Buffer{}) != nil {
		t.Fatal("a file or a buffer was taken for a terminal")
	}
}

// A feed has a line for a task at once and each second after, marked as one.
func TestFeed(t *testing.T) {
	var mu sync.Mutex
	var out bytes.Buffer
	p := New(writer(func(b []byte) (int, error) { mu.Lock(); defer mu.Unlock(); return out.Write(b) }), Feed)
	stop := p.Track(func() Status { return Status{Phase: "download", Text: "1 of 2", Done: 1, Total: 2} })
	time.Sleep(3 * pollEvery)
	stop()
	p.Printf("over")
	mu.Lock()
	defer mu.Unlock()
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	var task, event Event
	if len(lines) != 2 || json.Unmarshal([]byte(lines[0]), &task) != nil || json.Unmarshal([]byte(lines[1]), &event) != nil {
		t.Fatalf("lines %q", lines)
	}
	if !task.Task || task.Done != 1 || task.Total != 2 || task.Event != "1 of 2" || event.Task || event.Event != "over" {
		t.Errorf("%+v, %+v", task, event)
	}
}

// A watcher gets the events and how far the tasks are, whatever the format,
// and a task's last state when it ends.
func TestWatch(t *testing.T) {
	p := New(&bytes.Buffer{}, Plain)
	var mu sync.Mutex
	var got []Event
	p.Watch(func(e Event) { mu.Lock(); defer mu.Unlock(); got = append(got, e) })
	var n atomic.Int64
	n.Store(1)
	stop := p.Track(func() Status { return Status{Text: "x", Done: n.Load(), Total: 2} })
	p.Printf("a %d", 1)
	p.Marker("b")
	time.Sleep(3 * pollEvery)
	n.Store(2)
	stop()
	mu.Lock()
	defer mu.Unlock()
	if len(got) != 4 || got[0].Event != "a 1" || got[1].Event != "b" || got[0].Task || !got[2].Task ||
		got[2].Done != 1 || got[3].Done != 2 || got[3].Total != 2 {
		t.Fatalf("%+v", got)
	}
}

type writer func([]byte) (int, error)

func (w writer) Write(b []byte) (int, error) { return w(b) }
