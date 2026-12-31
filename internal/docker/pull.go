package docker

import (
	"fmt"
	"strings"
	"sync"

	"github.com/TensorRails/warmctl/v2/internal/progress"
)

// PullEvent is one message of the daemon about a pull.
type PullEvent struct {
	Status string     `json:"status"`
	ID     string     `json:"id"`
	Error  string     `json:"error"`
	Detail PullDetail `json:"progressDetail"`
}

// PullDetail is how far a layer's download or unpacking is.
type PullDetail struct {
	Current int64  `json:"current"`
	Total   int64  `json:"total"`
	Units   string `json:"units"`
}

// Pull adds up a pull's events. The daemon downloads a few layers at a time
// and unpacks them one after another, which on a slow disk takes longer
// than the download.
type Pull struct {
	mu      sync.Mutex
	layers  map[string]*pullLayer
	present int // layers the host already has
}

type pullLayer struct {
	size, got, unpacked int64
	downloaded, done    bool
}

// Observe takes the next event. Layers the host already has are counted
// apart: nothing of them is transferred, though a slow disk takes a second
// for each.
func (p *Pull) Observe(e PullEvent) {
	if e.ID == "" || strings.HasPrefix(e.Status, "Pulling from") {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if e.Status == "Already exists" {
		p.present++
		return
	}
	if p.layers == nil {
		p.layers = map[string]*pullLayer{}
	}
	l := p.layers[e.ID]
	if l == nil {
		l = &pullLayer{}
		p.layers[e.ID] = l
	}
	// The containerd image store counts unpacking in seconds, not bytes.
	bytes := e.Detail.Units == ""
	if bytes {
		l.size = max(l.size, e.Detail.Total)
	}
	switch e.Status {
	case "Downloading":
		l.got = e.Detail.Current
	case "Verifying Checksum", "Download complete":
		l.downloaded = true
	case "Extracting":
		l.downloaded = true
		if bytes {
			l.unpacked = e.Detail.Current
		}
	case "Pull complete":
		l.downloaded, l.done = true, true
	}
}

// Status is how far the pull is: downloading until the layers are here, then
// unpacking. The last percent does not count: the daemon's events stop short
// of a layer's size, and on a slow disk it calls a layer complete minutes
// after its last byte, while it unpacks others.
func (p *Pull) Status() progress.Status {
	p.mu.Lock()
	defer p.mu.Unlock()
	var size, got, unpacked int64
	var downloaded, done int
	sized := true // every layer's size is known: the daemon tells it as a download starts
	for _, l := range p.layers {
		size += l.size
		if l.downloaded {
			downloaded++
			got += l.size
		} else {
			got += l.got
			sized = sized && l.size > 0
		}
		if l.done {
			done++
			unpacked += l.size
		} else {
			unpacked += l.unpacked
		}
	}
	n := len(p.layers)
	fetching := downloaded < n && (!sized || size-got > size/100)
	switch {
	case n == 0 && p.present > 0:
		return progress.Status{Phase: "downloading",
			Text: fmt.Sprintf("engine image: %d layers are already on this host", p.present)}
	case n == 0:
		return progress.Status{Phase: "downloading", Text: "engine image: waiting for the registry"}
	case fetching && !sized:
		return progress.Status{Phase: "downloading",
			Text: fmt.Sprintf("engine image: downloaded %s, %d of %d layers", human(got), downloaded, n)}
	case fetching:
		return progress.Status{Phase: "downloading", Done: got, Total: size,
			Text: fmt.Sprintf("engine image: downloaded %s of %s, %d of %d layers", human(got), human(size), downloaded, n)}
	}
	return progress.Status{Phase: "unpacking", Done: unpacked, Total: size,
		Text: fmt.Sprintf("engine image: unpacked %s of %s, %d of %d layers", human(unpacked), human(size), done, n)}
}

// human is a size in the unit that shows it move: MiB below 1 GiB.
func human(n int64) string {
	if n < 1<<30 {
		return fmt.Sprintf("%d MiB", n>>20)
	}
	return fmt.Sprintf("%.1f GiB", float64(n)/(1<<30))
}
