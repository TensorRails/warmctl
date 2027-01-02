package cli

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"path/filepath"
	"syscall"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/manifest"
	"github.com/TensorRails/warmctl/v2/internal/restore"
	"github.com/TensorRails/warmctl/v2/internal/ui"
)

const webUIUsage = "serve a page of this run on this address: the start, then a chat, a benchmark and metrics; " +
	":8080 is every address, and asks for the token that up prints"

// runPage is the page of --web-ui; nil without the flag.
type runPage struct {
	*ui.Run
	server *http.Server
	ctx    context.Context
	stop   context.CancelFunc
}

// openPage serves the page of this up from its first moment, before the
// snapshot is read: whoever waits for the start sees all of it. The network
// needs a token, which goes to stderr: the log is for the page and for files
// that others read.
func openPage(ctx context.Context, listen string, args []string, o *restore.Options, b backend,
	stderr io.Writer) (*runPage, error) {
	if listen == "" {
		return nil, nil
	}
	l, err := net.Listen("tcp", listen)
	if errors.Is(err, syscall.EADDRINUSE) {
		return nil, fmt.Errorf("--web-ui %s: the address is in use; choose another one", listen)
	}
	if err != nil {
		return nil, fmt.Errorf("--web-ui %s: %w", listen, err)
	}
	addr := l.Addr().(*net.TCPAddr)
	where, token := o.TLS.URL(address(addr)), ""
	if !addr.IP.IsLoopback() {
		token = rand.Text()
	}
	p := &runPage{Run: ui.NewRun("warmctl "+ui.Shell(append([]string{"up"}, args...)), token, b)}
	p.ctx, p.stop = context.WithCancel(ctx)
	p.server = &http.Server{Handler: p.Run, ReadHeaderTimeout: 10 * time.Second}
	o.Progress.Watch(p.Event)
	o.Progress.Printf("web ui on %s", where)
	if token != "" {
		fmt.Fprintf(stderr, "\nweb ui: %s/#token=%s\ntoken:  %s\n\n", where, token, token)
	}
	go func() { _ = p.server.Serve(o.TLS.Listen(l)) }()
	go p.Watch(p.ctx)
	return p, nil
}

// hostPort is an address to print.
type hostPort string

func (hostPort) Network() string  { return "tcp" }
func (a hostPort) String() string { return string(a) }

// address is addr as another machine may reach it: HOST where it is every
// address of this one.
func address(addr *net.TCPAddr) net.Addr {
	if addr.IP.IsUnspecified() {
		return hostPort(fmt.Sprintf("HOST:%d", addr.Port))
	}
	return addr
}

// restores tells the page what up restores. A snapshot it cannot read is
// restore's to report.
func (p *runPage) restores(o restore.Options) {
	if p == nil {
		return
	}
	var m manifest.Manifest
	var err error
	if o.Arrival != nil {
		m = o.Arrival.Manifest()
	} else if m, err = manifest.Read(filepath.Join(o.Snapshot, "manifest.json")); err != nil {
		return
	}
	s := ui.RunSnapshot{ID: m.ID, Dir: o.Snapshot, Share: share(o.Snapshot), Model: m.Launch.Model, Bytes: m.Bytes(),
		GPUs: len(m.Hardware.GPUs), Driver: m.Hardware.Driver, CUDA: m.Hardware.CUDA, VLLM: m.Hardware.VLLM}
	if s.GPUs > 0 {
		s.GPU = m.Hardware.GPUs[0].Name
	}
	p.Snapshot(s)
}

// share is the name of the network file system dir is on, "" for a disk.
func share(dir string) string {
	switch kind, source := restore.Mount(dir); kind {
	case "virtiofs", "nfs", "nfs4", "lustre", "ceph", "cifs":
		return source
	}
	return ""
}

// end tells the page how up ended and closes it.
func (p *runPage) end(err error) {
	if p == nil {
		return
	}
	p.End(err, err != nil && p.ctx.Err() != nil)
	p.stop()
	_ = p.server.Close()
}
