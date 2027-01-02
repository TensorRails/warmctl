// Package progress writes what a command is doing: one line per event and,
// for the long transfers, how far they are. On a terminal the transfers are
// lines at the bottom of the screen, redrawn in place; anywhere else (a
// file, a pipe, a pod's log) they are ordinary lines, written seldom.
package progress

import (
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"sync"
	"time"
)

// The formats of a Log. Auto is Live on a terminal and Plain elsewhere.
const (
	Auto  = "auto"
	Plain = "plain"
	JSONL = "jsonl"
	// Feed is JSONL for a program that draws the tasks itself, warmctl ui: a
	// line for every task each second, with how far it is.
	Feed = "feed"
)

// pollEvery is how often tasks are looked at, and drawn on a terminal.
// Without a terminal a task gets a line each firstEvery until it has run for
// settle, then each laterEvery: a short wait shows soon, and a long one does
// not fill a pod's log.
const (
	pollEvery  = 200 * time.Millisecond
	firstEvery = 5 * time.Second
	settle     = 30 * time.Second
	laterEvery = 30 * time.Second
	feedEvery  = time.Second
)

// Status is how far a task is.
type Status struct {
	// Phase names the stage the task is in; without a terminal, a new one
	// gets a line at once.
	Phase string
	// Text says it all in one line.
	Text string
	// Done of Total draws the bar; Total 0 draws none.
	Done, Total int64
}

// Log writes one line per event, with the seconds since the start.
type Log struct {
	mu     sync.Mutex
	w      io.Writer
	start  time.Time
	format string
	term   *terminal // nil: only ever lines
	tasks  []*task
	drawn  []int // widths of the task lines on the screen
	poll   time.Duration
	polled bool // run is on
	watch  func(Event)
}

type task struct {
	status  func() Status
	started time.Time
	next    time.Time
	told    time.Time // when watch last got it
	phase   string
}

// New starts the clock. In the Auto format, w decides: tasks are drawn in
// place when it is a terminal.
func New(w io.Writer, format string) *Log {
	p := &Log{w: w, start: time.Now(), format: format, poll: pollEvery}
	if format == Auto {
		p.term = openTerminal(w)
	}
	return p
}

// Watch hands fn each event from now on, and each second how far every task
// is, whatever the format. fn is called with the log locked: it must be quick
// and must not log.
func (p *Log) Watch(fn func(Event)) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.watch = fn
}

// tell hands watch a line that was logged.
func (p *Log) tell(text string) {
	if p.watch != nil {
		p.watch(Event{Seconds: p.Elapsed(), Event: text})
	}
}

// Elapsed is the seconds since the start.
func (p *Log) Elapsed() float64 { return time.Since(p.start).Seconds() }

// Printf logs an event.
func (p *Log) Printf(format string, args ...any) {
	p.mu.Lock()
	defer p.mu.Unlock()
	text := fmt.Sprintf(format, args...)
	p.event(text)
	p.tell(text)
}

// Marker writes a line as is, at the start of the line, for scripts that
// grep for it ("serving started 41.2s").
func (p *Log) Marker(format string, args ...any) {
	p.mu.Lock()
	defer p.mu.Unlock()
	text := fmt.Sprintf(format, args...)
	p.line(text)
	p.tell(text)
}

// Lines turns drawing in place off: other processes are about to write to
// the same terminal, and a line of theirs would tear the drawing.
func (p *Log) Lines() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.erase()
	p.term = nil
}

// Close drops the tasks still running, so that what the caller prints next
// is not drawn over. Events may still be logged.
func (p *Log) Close() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.erase()
	p.tasks = nil
}

// Track shows a task until the returned stop is called. status is polled
// with the log locked: it must be quick and must not log.
func (p *Log) Track(status func() Status) (stop func()) {
	now := time.Now()
	t := &task{status: status, started: now, next: now.Add(firstEvery), phase: status().Phase}
	if p.format == Feed {
		t.next = now
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.tasks = append(p.tasks, t)
	if !p.polled {
		p.polled = true
		go p.run()
	}
	return func() {
		p.mu.Lock()
		defer p.mu.Unlock()
		for i := range p.tasks {
			if p.tasks[i] == t {
				p.tasks = append(p.tasks[:i:i], p.tasks[i+1:]...)
				if p.watch != nil {
					p.watch(p.task(t.status())) // as it ended
				}
				p.redraw("")
				return
			}
		}
	}
}

// run polls the tasks until none is left.
func (p *Log) run() {
	tick := time.NewTicker(p.poll)
	defer tick.Stop()
	for now := range tick.C {
		p.mu.Lock()
		if len(p.tasks) == 0 {
			p.polled = false
			p.mu.Unlock()
			return
		}
		if p.live() {
			p.redraw("")
		} else {
			p.report(now)
		}
		p.tellTasks(now)
		p.mu.Unlock()
	}
}

// tellTasks hands watch the tasks it has not seen for a second.
func (p *Log) tellTasks(now time.Time) {
	for _, t := range p.tasks {
		if p.watch != nil && now.Sub(t.told) >= feedEvery {
			t.told = now
			p.watch(p.task(t.status()))
		}
	}
}

func (p *Log) task(s Status) Event {
	return Event{Seconds: p.Elapsed(), Event: s.Text, Task: true, Phase: s.Phase, Done: s.Done, Total: s.Total}
}

// report writes a line for each task that is due one.
func (p *Log) report(now time.Time) {
	for _, t := range p.tasks {
		s := t.status()
		if s.Phase == t.phase && now.Before(t.next) {
			continue
		}
		every := firstEvery
		if now.Sub(t.started) >= settle {
			every = laterEvery
		}
		if p.format == Feed {
			every = feedEvery
		}
		t.phase, t.next = s.Phase, now.Add(every)
		if p.format == Feed {
			p.json(p.task(s))
			continue
		}
		p.event(s.Text)
	}
}

// Event is a line of the JSONL and Feed formats. Task marks how far a task
// is, which only Feed writes so.
type Event struct {
	Seconds float64 `json:"seconds"`
	Event   string  `json:"event"`
	Task    bool    `json:"task,omitempty"`
	Phase   string  `json:"phase,omitempty"`
	Done    int64   `json:"done,omitempty"`
	Total   int64   `json:"total,omitempty"`
}

func (p *Log) event(msg string) {
	if p.format == JSONL || p.format == Feed {
		p.json(Event{Seconds: p.Elapsed(), Event: msg})
		return
	}
	p.line(p.stamp() + msg)
}

func (p *Log) json(e Event) {
	raw, _ := json.Marshal(e)
	p.line(string(raw))
}

func (p *Log) stamp() string { return fmt.Sprintf("[%7.1fs] ", p.Elapsed()) }

// line writes a line that stays, above the drawn tasks.
func (p *Log) line(s string) {
	if p.live() {
		p.redraw(s + "\n")
		return
	}
	fmt.Fprintln(p.w, s)
}

// live says whether tasks are drawn now. A command in the background of an
// interactive shell writes lines instead: the screen is not its own.
func (p *Log) live() bool {
	if p.term == nil {
		return false
	}
	if cols, rows := p.term.size(); cols == 0 || rows == 0 || !p.term.ours() {
		p.drawn = nil
		return false
	}
	return true
}

// redraw replaces the drawn tasks by above and the tasks as they are now,
// in one write, so that the terminal never shows half of it.
func (p *Log) redraw(above string) {
	if !p.live() {
		return
	}
	cols, rows := p.term.size()
	var b strings.Builder
	b.WriteString(eraser(p.drawn, cols))
	b.WriteString(above)
	p.drawn = nil
	for _, t := range p.tasks {
		if len(p.drawn) >= rows-1 {
			break
		}
		s := clip(p.stamp()+p.term.bar(t.status(), cols), cols-1)
		p.drawn = append(p.drawn, width(s))
		b.WriteString(s + "\n")
	}
	if b.Len() > 0 {
		_, _ = io.WriteString(p.w, b.String())
	}
}

func (p *Log) erase() {
	if p.live() && len(p.drawn) > 0 {
		cols, _ := p.term.size()
		_, _ = io.WriteString(p.w, eraser(p.drawn, cols))
	}
	p.drawn = nil
}

// eraser moves up over lines of the given widths and clears from there. A
// terminal made narrower since has wrapped them into more rows.
func eraser(drawn []int, cols int) string {
	if len(drawn) == 0 {
		return ""
	}
	up := 0
	for _, w := range drawn {
		up += max(1, (w+cols-1)/max(cols, 1))
	}
	return fmt.Sprintf("\r\x1b[%dA\x1b[J", up)
}

func width(s string) int { return len([]rune(s)) }

func clip(s string, cols int) string {
	if r := []rune(s); len(r) > cols {
		return string(r[:max(cols, 0)])
	}
	return s
}
