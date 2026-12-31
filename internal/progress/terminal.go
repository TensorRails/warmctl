package progress

import (
	"fmt"
	"io"
	"os"
	"strings"

	"golang.org/x/sys/unix"
)

// terminal is a screen tasks can be drawn on.
type terminal struct {
	size        func() (cols, rows int) // 0, 0: no terminal, or not any more
	ours        func() bool             // this process may draw
	full, empty string                  // the bar's cells
}

// openTerminal returns nil when w is not a terminal that can be drawn on: a
// file or a pipe, TERM=dumb, or a terminal without a size, which is what a
// container started with tty: true has while its output goes to a log.
func openTerminal(w io.Writer) *terminal {
	f, ok := w.(*os.File)
	if !ok || os.Getenv("TERM") == "" || os.Getenv("TERM") == "dumb" {
		return nil
	}
	fd := int(f.Fd())
	t := &terminal{full: "#", empty: "-",
		size: func() (int, int) { return size(fd) },
		ours: func() bool { return foreground(fd) }}
	if cols, rows := t.size(); cols == 0 || rows == 0 {
		return nil
	}
	if utf8Locale(os.Getenv) {
		t.full, t.empty = "█", "░"
	}
	return t
}

func size(fd int) (cols, rows int) {
	ws, err := unix.IoctlGetWinsize(fd, unix.TIOCGWINSZ)
	if err != nil {
		return 0, 0
	}
	return int(ws.Col), int(ws.Row)
}

// foreground says whether the terminal's foreground process group is this
// one. A terminal that is not the controlling one has no such group, and
// nobody else's shell either.
func foreground(fd int) bool {
	group, err := unix.IoctlGetInt(fd, unix.TIOCGPGRP)
	return err != nil || group == 0 || group == unix.Getpgrp()
}

const barCells = 20

// bar is a status with its bar in front, where there is room for one.
func (t *terminal) bar(s Status, cols int) string {
	if s.Total <= 0 || cols < 70 {
		return s.Text
	}
	part := min(max(float64(s.Done)/float64(s.Total), 0), 1)
	n := int(part * barCells)
	return fmt.Sprintf("%s%s %3d%%  %s", strings.Repeat(t.full, n), strings.Repeat(t.empty, barCells-n),
		int(part*100), s.Text)
}

func utf8Locale(getenv func(string) string) bool {
	for _, name := range []string{"LC_ALL", "LC_CTYPE", "LANG"} {
		if v := strings.ToLower(getenv(name)); v != "" {
			return strings.Contains(v, "utf-8") || strings.Contains(v, "utf8")
		}
	}
	return false
}
